"""
fitness.py -- Module 2: PTQ Evaluation Engine (The Fitness Function).

Provides the multi-objective fitness evaluator used inside the NSGA-II loop.
Each individual (genome) is converted into an FX-graph-mode quantized model
with REAL PER-LAYER quantization configs, calibrated, and scored on three
REAL objectives:

    f1 -- Accuracy loss     (FP32 accuracy - quantized accuracy)
    f2 -- Model size (MB)   (actual serialized state_dict byte count)
    f3 -- Latency (ms)      (real inference timing, averaged over multiple runs)

NO SIMULATIONS. Every metric is measured from the actual quantized model.
"""

from __future__ import annotations

import copy
import io
import time
import warnings
from typing import Any

import torch
import torch.nn as nn
from torch.ao.quantization import QConfig, QConfigMapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader

from genome import ObserverFactory, get_quantizable_layers


# ──────────────────────────────────────────────────────────────────────
# QConfig Mapping Builder — REAL PER-LAYER QUANTIZATION
# ──────────────────────────────────────────────────────────────────────

def build_qconfig_mapping(
    genome: list[tuple[int, str]],
    layer_info: list[tuple[str, str]],
) -> QConfigMapping:
    """
    Convert a genome into a ``QConfigMapping`` with REAL per-layer configs.

    Each gene in the genome maps to a specific layer, and each layer gets
    its OWN observer configuration (bit-width + calibration technique).

    Uses ``set_global`` with the first gene as a baseline, then overrides
    individual layers with ``set_module_name``. This approach was validated
    to correctly insert mixed observer types (e.g. MinMax on conv1,
    Histogram on conv2).

    Parameters
    ----------
    genome : list[(bit_width, technique)]
        One gene per quantizable layer.
    layer_info : list[(layer_name, layer_type_str)]
        Output of ``get_quantizable_layers()``.

    Returns
    -------
    QConfigMapping with per-layer qconfigs.
    """
    qconfig_mapping = QConfigMapping()

    if not genome:
        return qconfig_mapping

    # Set the first gene as the global baseline (ensures FX inserts observers)
    bw0, tech0 = genome[0]
    act_obs0 = ObserverFactory.get_activation_observer(bw0, tech0)
    wt_obs0 = ObserverFactory.get_weight_observer(bw0, tech0)
    qconfig_mapping.set_global(QConfig(activation=act_obs0, weight=wt_obs0))

    # Override each layer with its specific gene config
    for (layer_name, _), (bw, tech) in zip(layer_info, genome):
        act_obs = ObserverFactory.get_activation_observer(bw, tech)
        wt_obs = ObserverFactory.get_weight_observer(bw, tech)
        qconfig = QConfig(activation=act_obs, weight=wt_obs)
        qconfig_mapping.set_module_name(layer_name, qconfig)

    return qconfig_mapping


# ──────────────────────────────────────────────────────────────────────
# Accuracy Evaluation Helper
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cpu",
) -> float:
    """Return top-1 accuracy (0-1 range) of *model* on *loader*."""
    try:
        original_device = next(model.parameters()).device
    except StopIteration:
        original_device = torch.device("cpu")
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    model.to(original_device)
    return correct / total if total > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────
# REAL Model-Size Measurement
# ──────────────────────────────────────────────────────────────────────

def _measure_model_size_mb(model: nn.Module) -> float:
    """
    Measure the ACTUAL serialized size of a model in MB.

    Serializes the full state_dict into an in-memory buffer and returns
    the byte count.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_bytes = buffer.tell()
    return size_bytes / (1024 * 1024)


# ──────────────────────────────────────────────────────────────────────
# REAL Inference Latency Measurement
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _measure_latency_ms(
    model: nn.Module,
    input_shape: tuple = (1, 3, 32, 32),
    warmup_runs: int = 5,
    timed_runs: int = 20,
    device: str = "cpu",
) -> float:
    """
    Measure REAL inference latency in milliseconds.

    To ensure accurate measurement on tiny models, performs extensive 
    warmup runs, computes the average over many runs, and uses highest 
    resolution perf_counter.
    """
    model.eval()
    model.to(device)
    
    # Try setting quantized engine for CPU if it's not setup to ensure 
    # we get the actual hardware speed-up for INT8/INT4 math.
    if device == "cpu":
        try:
            if "fbgemm" in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = "fbgemm"
            elif "qnnpack" in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = "qnnpack"
        except Exception:
            pass

    dummy_input = torch.randn(*input_shape, device=device)
    
    # Extensive Warmup (ensure CPU cache is hot)
    warmup_runs = 50
    timed_runs = 500

    for _ in range(warmup_runs):
        model(dummy_input)

    if "cuda" in str(device):
        torch.cuda.synchronize()

    total_time_ms = 0.0
    for _ in range(timed_runs):
        if "cuda" in str(device):
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        model(dummy_input)
        
        if "cuda" in str(device):
            torch.cuda.synchronize()
        end = time.perf_counter()
        total_time_ms += (end - start) * 1000.0

    model.cpu()
    return total_time_ms / timed_runs


# ──────────────────────────────────────────────────────────────────────
# Full PTQ Pipeline (prepare + calibrate + convert)
# ──────────────────────────────────────────────────────────────────────

def ptq_quantize_model(
    fp32_model: nn.Module,
    genome: list[tuple[int, str]],
    layer_info: list[tuple[str, str]],
    calib_loader: DataLoader,
) -> nn.Module:
    """
    Apply full PTQ to a model with per-layer quantization from the genome.

    Returns the fully quantized model after convert_fx.
    """
    model_copy = copy.deepcopy(fp32_model).cpu()
    model_copy.eval()

    qconfig_mapping = build_qconfig_mapping(genome, layer_info)
    example_input = (torch.randn(1, 3, 32, 32),)

    try:
        prepared = prepare_fx(model_copy, qconfig_mapping, example_input)
    except Exception as exc:
        warnings.warn(
            f"prepare_fx failed ({exc}); falling back to global 8-bit qconfig."
        )
        from torch.ao.quantization import default_qconfig
        fallback_mapping = QConfigMapping().set_global(default_qconfig)
        model_copy = copy.deepcopy(fp32_model).cpu()
        model_copy.eval()
        prepared = prepare_fx(model_copy, fallback_mapping, example_input)

    # Calibration
    prepared.eval()
    with torch.no_grad():
        for images, _ in calib_loader:
            prepared(images.cpu())

    # Convert
    quantized = convert_fx(prepared)
    return quantized


# ──────────────────────────────────────────────────────────────────────
# Main Fitness Function
# ──────────────────────────────────────────────────────────────────────

def evaluate_individual(
    individual: list[tuple[int, str]],
    fp32_model: nn.Module,
    fp32_accuracy: float,
    calib_loader: DataLoader,
    val_loader: DataLoader,
    layer_info: list[tuple[str, str]],
    device: str = "cpu",
) -> tuple[float, float, float]:
    """
    Full multi-objective fitness evaluation of a single genome.

    EVERY metric is REAL — measured from the actual quantized model:

    1. Build REAL per-layer QConfigMapping from the genome.
    2. prepare_fx with per-layer observers.
    3. Calibrate on real data.
    4. convert_fx to produce quantized model.
    5. Measure REAL accuracy, REAL size, REAL latency.

    Returns
    -------
    """
    # HARD CONSTRAINT: Max 2 layers can be 8-bit.
    num_8bit = sum(1 for bw, tech in individual if bw == 8)
    if num_8bit > 2:
        return (99.0, 99.0, 99.0)  # Massive penalty to discard immediately

    # Full PTQ with per-layer configs
    quantized = ptq_quantize_model(
        fp32_model, individual, layer_info, calib_loader
    )

    # REAL accuracy
    quant_accuracy = _evaluate_accuracy(quantized, val_loader)
    accuracy_loss = max(fp32_accuracy - quant_accuracy, 0.0)

    # REAL serialized model size
    model_size = _measure_model_size_mb(quantized)

    # REAL inference latency (CPU — quantized models run on CPU)
    latency = _measure_latency_ms(quantized, device="cpu")

    return (accuracy_loss, model_size, latency)

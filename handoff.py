"""
handoff.py — Module 4: The Critical Handoff (State Extraction & QAT Seeding).

This is the most complex custom-engineering step in the pipeline.
It bridges the PTQ phase and the QAT phase:

    1. Extract calibrated scale / zero_point from the PTQ prepared model.
    2. Prepare a *fresh* FP32 model copy for QAT (``prepare_qat_fx``).
    3. Seed the QAT model's FakeQuantize nodes with the PTQ parameters
       so that QAT training starts from an already-good quantisation
       configuration instead of random / default values.

Why this matters
----------------
Post-Training Quantization (PTQ) computes scale and zero_point by
observing real activations during a calibration pass.  Those values
represent a *very good* starting configuration for quantisation.  If we
throw them away and start QAT from scratch, the FakeQuantize modules
begin with uninformed parameters, and the model needs many more epochs
to converge.  By *seeding* QAT with the PTQ values we jumpstart
convergence — often halving the required fine-tuning time.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import torch
import torch.nn as nn
from torch.ao.quantization import QConfig, QConfigMapping
from torch.ao.quantization.quantize_fx import prepare_fx, prepare_qat_fx
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import (
    MinMaxObserver,
    MovingAverageMinMaxObserver,
    HistogramObserver,
)

from genome import ObserverFactory, BIT_WIDTH_CHOICES


# ──────────────────────────────────────────────────────────────────────
# Step 1: Extract PTQ Parameters from the Prepared Model
# ──────────────────────────────────────────────────────────────────────

def extract_ptq_params(
    ptq_prepared_model: nn.Module,
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Iterate over the *prepared* (pre-convert) PTQ model and extract
    ``scale`` and ``zero_point`` from every observer module.

    Parameters
    ----------
    ptq_prepared_model : nn.Module
        The output of ``prepare_fx(...)`` **after** the calibration pass
        has been run (i.e. observers have computed their statistics).

    Returns
    -------
    dict mapping ``module_path -> {"scale": Tensor, "zero_point": Tensor}``.

    Notes
    -----
    Observers are identified by checking for the ``calculate_qparams``
    method, which is present on all PyTorch quantisation observer classes.
    We call ``calculate_qparams()`` to get the final scale/zp rather than
    reading internal buffers, because some observers (e.g. Histogram)
    only finalise values lazily.
    """
    ptq_params: dict[str, dict[str, torch.Tensor]] = {}

    for name, module in ptq_prepared_model.named_modules():
        # ── Check if this module is an observer ──
        # Observers all implement ``calculate_qparams()``.
        if hasattr(module, "calculate_qparams"):
            try:
                scale, zero_point = module.calculate_qparams()
                ptq_params[name] = {
                    "scale": scale.detach().clone(),
                    "zero_point": zero_point.detach().clone(),
                }
            except Exception as exc:
                # Some observers may not have seen data (e.g. if a layer was
                # never reached during calibration).  Skip gracefully.
                warnings.warn(
                    f"Could not extract qparams from observer '{name}': {exc}"
                )

    print(
        f"[Handoff] Extracted PTQ params from {len(ptq_params)} observers."
    )
    return ptq_params


# ──────────────────────────────────────────────────────────────────────
# Step 2: Prepare a Fresh FP32 Copy for QAT
# ──────────────────────────────────────────────────────────────────────

def _build_qat_qconfig(
    bit_width: int,
    technique: str,
) -> QConfig:
    """
    Build a QAT-compatible ``QConfig``.

    The key difference from a PTQ config is that the *activation* side
    must be a ``FakeQuantize`` wrapping the chosen observer, rather than
    a bare observer.  ``torch.ao.quantization`` provides default
    ``FakeQuantize`` factories that wrap observers automatically.

    For weights we also wrap with ``FakeQuantize`` so that gradients can
    flow through the STE during backward.

    Activation FakeQuantize uses unsigned quint8, weight uses signed
    qint8 with per_tensor_symmetric — matching FX expectations.
    """
    # Pick the base observer class
    observer_map = {
        "MinMax": MinMaxObserver,
        "MovingAverageMinMax": MovingAverageMinMaxObserver,
        "Histogram": HistogramObserver,
    }
    obs_cls = observer_map[technique]

    if bit_width == 8:
        act_fake_quant = FakeQuantize.with_args(
            observer=obs_cls,
            quant_min=0,
            quant_max=127,
        )
        wt_fake_quant = FakeQuantize.with_args(
            observer=obs_cls,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
        )
    else:
        # 4-bit simulation
        act_fake_quant = FakeQuantize.with_args(
            observer=obs_cls,
            quant_min=0,
            quant_max=15,
        )
        wt_fake_quant = FakeQuantize.with_args(
            observer=obs_cls,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
            quant_min=-8,
            quant_max=7,
        )

    return QConfig(activation=act_fake_quant, weight=wt_fake_quant)


def prepare_qat_from_genome(
    fp32_model: nn.Module,
    genome: list[tuple[int, str]],
    layer_info: list[tuple[str, str]],
) -> nn.Module:
    """
    Create a QAT-ready model from a fresh FP32 copy.

    This mirrors the PTQ preparation but uses ``prepare_qat_fx`` so that
    ``FakeQuantize`` modules (with STE support) are inserted instead of
    bare observers.
    """
    # ── Deep-copy so we don't mutate the original ──
    model = copy.deepcopy(fp32_model)
    model.train()  # QAT requires train mode

    # ── Build QAT qconfig mapping with per-layer configs ──
    # Uses set_global + set_module_name per layer (same approach as PTQ).
    qconfig_mapping = QConfigMapping()
    if genome:
        # Set first gene as global baseline
        bw0, tech0 = genome[0]
        qconfig_mapping.set_global(_build_qat_qconfig(bw0, tech0))

        # Override each layer with its specific gene config
        for (layer_name, _), (bw, tech) in zip(layer_info, genome):
            qconfig_mapping.set_module_name(
                layer_name, _build_qat_qconfig(bw, tech)
            )

    example_input = (torch.randn(1, 3, 32, 32),)

    # ── prepare_qat_fx inserts FakeQuantize nodes ──
    qat_model = prepare_qat_fx(model, qconfig_mapping, example_input)
    print("[Handoff] QAT model prepared with FakeQuantize nodes.")

    return qat_model


# ──────────────────────────────────────────────────────────────────────
# Step 3: Seed FakeQuantize Nodes with PTQ Parameters
# ──────────────────────────────────────────────────────────────────────

def seed_fakequant_params(
    qat_model: nn.Module,
    ptq_params: dict[str, dict[str, torch.Tensor]],
) -> None:
    """
    Walk the QAT model's ``FakeQuantize`` modules and inject the PTQ-
    calibrated ``scale`` and ``zero_point`` values.

    Matching strategy
    -----------------
    FakeQuantize modules in the QAT model are matched to PTQ observers
    by their module path.  Because FX-traced graphs may insert nodes
    with suffixes (e.g. ``activation_post_process_0``), we attempt
    both exact matches and partial (suffix-stripped) matches.

    Why seed rather than re-calibrate?
    -----------------------------------
    Re-calibrating from scratch during QAT would discard the information
    gathered during the (relatively expensive) PTQ calibration pass.
    Seeding transfers that knowledge, so the first QAT forward pass
    already uses near-optimal clipping ranges.  The FakeQuantize modules
    will continue to *update* these values during training if their
    internal observers perform online tracking (e.g. MovingAverage).

    Implementation detail
    ---------------------
    ``FakeQuantize`` exposes ``scale`` and ``zero_point`` as buffers.
    We use ``copy_()`` to overwrite them in-place.
    """
    seeded_count = 0

    for name, module in qat_model.named_modules():
        if not isinstance(module, FakeQuantize):
            continue

        # ── Try to find a matching PTQ param entry ──
        matched_key = None

        # 1. Exact match
        if name in ptq_params:
            matched_key = name

        # 2. Partial match: strip common FX suffixes and search
        if matched_key is None:
            for ptq_key in ptq_params:
                # e.g. "conv1.activation_post_process" matches
                # "conv1.activation_post_process_0" or vice-versa
                if ptq_key in name or name in ptq_key:
                    matched_key = ptq_key
                    break

        if matched_key is None:
            # No PTQ data for this node — leave defaults.
            continue

        ptq_data = ptq_params[matched_key]

        # ── Inject scale ──
        if hasattr(module, "scale") and "scale" in ptq_data:
            try:
                module.scale.data.copy_(ptq_data["scale"])
            except RuntimeError:
                # Shape mismatch (per-channel vs per-tensor) — skip
                warnings.warn(
                    f"Scale shape mismatch for '{name}'; skipping seed."
                )
                continue

        # ── Inject zero_point ──
        if hasattr(module, "zero_point") and "zero_point" in ptq_data:
            try:
                module.zero_point.data.copy_(
                    ptq_data["zero_point"].to(module.zero_point.dtype)
                )
            except RuntimeError:
                warnings.warn(
                    f"Zero-point shape mismatch for '{name}'; skipping seed."
                )
                continue

        seeded_count += 1

    print(
        f"[Handoff] Seeded {seeded_count} FakeQuantize node(s) with "
        f"PTQ-calibrated scale & zero_point."
    )


# ──────────────────────────────────────────────────────────────────────
# Convenience: Full Handoff Pipeline
# ──────────────────────────────────────────────────────────────────────

def perform_handoff(
    fp32_model: nn.Module,
    ptq_prepared_model: nn.Module,
    genome: list[tuple[int, str]],
    layer_info: list[tuple[str, str]],
) -> nn.Module:
    """
    One-call convenience function that performs the full PTQ -> QAT handoff:

        1. Extract scale/zp from the PTQ prepared model's observers.
        2. Build a fresh QAT model from the FP32 weights + genome config.
        3. Seed the QAT FakeQuantize nodes with the PTQ parameters.

    Returns
    -------
    The seeded QAT model, ready for fine-tuning.
    """
    print("\n" + "=" * 60)
    print("  MODULE 4: PTQ -> QAT HANDOFF")
    print("=" * 60)

    # Step 1 — extract
    ptq_params = extract_ptq_params(ptq_prepared_model)

    # Step 2 — prepare QAT model
    qat_model = prepare_qat_from_genome(fp32_model, genome, layer_info)

    # Step 3 — seed
    seed_fakequant_params(qat_model, ptq_params)

    return qat_model

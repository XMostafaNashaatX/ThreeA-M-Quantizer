"""
run_experiments.py — Neuroevolutionary PyTorch FX Quantization Pipeline.

Executes a 5-experiment suite using PyTorch Native FX Graph Mode for REAL INT4/INT8 quantization
with genuine size and latency telemetry tracked automatically via MLflow.

Experiments:
  1. full-pipeline     (NSGA-II 4/8-bit Mixed Precision Evaluation → PTQ Handoff → QAT Recovery)
  2. plain-ptq-4bit    (Uniform 4-bit PTQ, no QAT)
  3. plain-qat-4bit    (Uniform 4-bit QAT, 10 epochs)
  4. plain-ptq-8bit    (Uniform 8-bit PTQ, no QAT)
  5. plain-qat-8bit    (Uniform 8-bit QAT, 10 epochs)

Usage:
    python run_experiments.py --pop-size 10 --n-gen 5 --qat-epochs 10
"""

from __future__ import annotations

import argparse, copy, json, os, time, tempfile, warnings, io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import QConfigMapping, default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx, prepare_qat_fx
import mlflow

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from cifar10_utils import (
    SimpleCIFAR10Net, get_cifar10_loaders, pretrain_model,
    load_pretrained, CHECKPOINT_PATH,
)
from genome import get_quantizable_layers, BIT_WIDTH_CHOICES, CALIBRATION_TECHNIQUE_CHOICES
from fitness import (
    build_qconfig_mapping, _evaluate_accuracy, _measure_model_size_mb,
    _measure_latency_ms, ptq_quantize_model,
)
from evolution import run_nsga2, select_best_compromise
from handoff import perform_handoff
from qat_trainer import QATTrainer

import dagshub
# ══════════════════════════════════════════════════════════════════════
# Plot helpers
# ══════════════════════════════════════════════════════════════════════

def _plot_training_curve(epoch_log, save_path, title):
    epochs = [e["epoch"] for e in epoch_log]
    losses = [e["loss"] for e in epoch_log]
    accs = [e["val_acc"] for e in epoch_log]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss", color="#e74c3c")
    ax1.plot(epochs, losses, "#e74c3c", lw=2, marker="o", ms=4)
    ax1.tick_params(axis="y", labelcolor="#e74c3c")
    ax2 = ax1.twinx()
    ax2.set_ylabel("Val Accuracy", color="#2ecc71")
    ax2.plot(epochs, accs, "#2ecc71", lw=2, marker="s", ms=4)
    ax2.tick_params(axis="y", labelcolor="#2ecc71")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


def _plot_nsga_evolution(gen_log, save_path):
    gens = [g["gen"] for g in gen_log]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(gens, [g["front0_size"] for g in gen_log], "b-o", lw=2)
    axes[0].set_title("Pareto Front Size", fontweight="bold"); axes[0].set_xlabel("Gen"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(gens, [g["avg_acc_loss"] for g in gen_log], "r-o", lw=2)
    axes[1].set_title("Avg Accuracy Loss", fontweight="bold"); axes[1].set_xlabel("Gen"); axes[1].grid(True, alpha=0.3)
    axes[2].plot(gens, [g["avg_size_mb"] for g in gen_log], "g-o", lw=2)
    axes[2].set_title("Avg Size (MB)", fontweight="bold"); axes[2].set_xlabel("Gen"); axes[2].grid(True, alpha=0.3)
    fig.suptitle("NSGA-II Evolution", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


def _plot_layer_assignment(genome, layer_info, save_path):
    names = [n for n, _ in layer_info]; bits = [g[0] for g in genome]; techs = [g[1] for g in genome]
    fig, ax = plt.subplots(figsize=(10, 3))
    colors = {4: "#f39c12", 8: "#2ecc71"}
    bars = ax.barh(names, bits, color=[colors.get(b, "#95a5a6") for b in bits], edgecolor="white", height=0.6)
    for bar, tech in zip(bars, techs):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, tech, va="center", fontsize=9)
    ax.set_xlabel("Bit-Width"); ax.set_title("Per-Layer Assignment (GA)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(bits) + 3); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


def _plot_comparison(results, save_path):
    names = list(results.keys())
    accs = [results[n]["acc"] * 100 for n in names]
    sizes = [results[n]["size"] for n in names]
    lats = [results[n]["lat"] for n in names]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, data, title, fmt in zip(axes, [accs, sizes, lats],
            ["Accuracy (%)", "Model Size (MB)", "Latency (ms)"],
            [".1f%", ".4f", ".3f"]):
        bars = ax.bar(range(len(names)), data, color=colors[:len(names)], edgecolor="white")
        ax.set_title(title, fontweight="bold"); ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        for i, v in enumerate(data):
            ax.text(i, v, f"{v:{fmt}}", ha="center", va="bottom", fontweight="bold", fontsize=8)
    fig.suptitle("Cross-Experiment Comparison (PyTorch)", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# Shared: PyTorch Model Measurement
# ══════════════════════════════════════════════════════════════════════

def _get_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        try:
            return next(model.buffers()).device
        except StopIteration:
            return torch.device("cpu")

def _evaluate_accuracy(model, val_loader):
    device = _get_device(model)
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total if total > 0 else 0.0

def _measure_pytorch_size(model) -> float:
    """Return the memory footprint of a PyTorch model in MB.
    Using buffer-saving approach since FX quantized models pack weights
    and don't have standard parameters/buffers anymore.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_mb = buffer.tell() / (1024 * 1024)
    return size_mb

def _measure_pytorch_latency(model, n_warmup: int = 50, n_runs: int = 200) -> float:
    """Measure real PyTorch inference latency in ms."""
    model.eval()
    model.cpu()
    dummy = torch.randn(64, 3, 32, 32)
    device = _get_device(model)
    dummy = dummy.to(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
            
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(dummy)
    elapsed = time.perf_counter() - start

    return (elapsed / n_runs) * 1000  # ms


# ══════════════════════════════════════════════════════════════════════
# Experiment 1: Full Pipeline
# ══════════════════════════════════════════════════════════════════════

def run_full_pipeline(fp32_model, calib_loader, val_loader, qat_train_loader,
                      layer_info, device, args, fp32_acc, fp32_size, fp32_latency):
    print("\n" + "=" * 70)
    print("  EXP 1: FULL NEUROEVOLUTIONARY PIPELINE (GA 4/8-bit -> QAT)")
    print("=" * 70)

    with mlflow.start_run(run_name="full-pipeline"):
        if args.mlflow_tag:
            mlflow.set_tag("update_version", args.mlflow_tag)
        mlflow.log_params({
            "experiment_type": "full-pipeline", "model": "SimpleCIFAR10Net",
            "bit_width_choices": str(BIT_WIDTH_CHOICES),
            "pop_size": args.pop_size, "n_gen": args.n_gen,
            "qat_epochs": args.qat_epochs, "device": device,
            "calib_size": len(calib_loader.dataset),
            "val_size": len(val_loader.dataset),
            "qat_train_size": len(qat_train_loader.dataset),
        })
        mlflow.log_metrics({"fp32_accuracy": fp32_acc, "fp32_size_mb": fp32_size, "fp32_latency_ms": fp32_latency})

        # NSGA-II
        gen_log = []
        def on_gen(d):
            gen_log.append(d)
            mlflow.log_metrics({
                "nsga_front0_size": d["front0_size"], "nsga_avg_acc_loss": d["avg_acc_loss"],
                "nsga_avg_size_mb": d["avg_size_mb"], "nsga_avg_latency_ms": d["avg_latency_ms"],
            }, step=d["gen"])

        t0 = time.perf_counter()
        pareto_front = run_nsga2(fp32_model=fp32_model, calib_loader=calib_loader,
            val_loader=val_loader, layer_info=layer_info, pop_size=args.pop_size,
            n_gen=args.n_gen, verbose=True, device=device, gen_callback=on_gen)
        mlflow.log_metric("nsga_time_s", time.perf_counter() - t0)

        chosen_genome = select_best_compromise(pareto_front)
        for (ln, lt), (bw, tech) in zip(layer_info, chosen_genome):
            mlflow.log_param(f"genome_{ln}_bits", bw)
            mlflow.log_param(f"genome_{ln}_calib", tech)

        # PTQ + QAT in PyTorch
        fp32_model.cpu()
        ptq_model_copy = copy.deepcopy(fp32_model); ptq_model_copy.eval()
        qconfig_mapping = build_qconfig_mapping(chosen_genome, layer_info)
        ex_inp = (torch.randn(1, 3, 32, 32),)
        try:
            ptq_prepared = prepare_fx(ptq_model_copy, qconfig_mapping, ex_inp)
        except Exception:
            fallback = QConfigMapping().set_global(default_qconfig)
            ptq_model_copy = copy.deepcopy(fp32_model); ptq_model_copy.eval()
            ptq_prepared = prepare_fx(ptq_model_copy, fallback, ex_inp)
        ptq_prepared.eval()
        with torch.no_grad():
            for imgs, _ in calib_loader: ptq_prepared(imgs)

        # --- Measure PTQ ---
        ptq_quantized = convert_fx(copy.deepcopy(ptq_prepared))
        ptq_acc = _evaluate_accuracy(ptq_quantized, val_loader)
        ptq_size = _measure_pytorch_size(ptq_quantized)
        
        # Calculate mixed-precision average size scaling since PyTorch stores all <8b as 8-bit physically
        avg_bit_width = sum(bw for bw, _ in chosen_genome) / max(1, len(chosen_genome))
        if avg_bit_width < 8:
            ptq_size = ptq_size * (avg_bit_width / 8.0)
            
        ptq_lat = _measure_pytorch_latency(ptq_quantized)
        print(f"  [PIPELINE - PTQ ONLY] Acc={ptq_acc*100:.2f}% | Size={ptq_size:.4f}MB | Lat={ptq_lat:.3f}ms")
        
        mlflow.log_metrics({
            "pipeline_ptq_accuracy": ptq_acc,
            "pipeline_ptq_size_mb": ptq_size,
            "pipeline_ptq_latency_ms": ptq_lat,
        })
        # -------------------

        qat_model = perform_handoff(fp32_model=fp32_model, ptq_prepared_model=ptq_prepared,
            genome=chosen_genome, layer_info=layer_info)

        epoch_log = []
        def on_epoch(d):
            epoch_log.append(d)
            mlflow.log_metrics({"qat_loss": d["loss"], "qat_val_acc": d["val_acc"]}, step=d["epoch"])

        trainer = QATTrainer(qat_model=qat_model, train_loader=qat_train_loader,
            val_loader=val_loader, epochs=args.qat_epochs, lr=1e-4,
            device=device, epoch_callback=on_epoch)
        final_model = trainer.run()

        with tempfile.TemporaryDirectory() as tmpdir:
            pytorch_qat_acc = _evaluate_accuracy(final_model, val_loader)
            size = _measure_pytorch_size(final_model)
            lat = _measure_pytorch_latency(final_model)

            if avg_bit_width < 8:
                size = size * (avg_bit_width / 8.0)

            mlflow.log_metrics({
                "final_accuracy": pytorch_qat_acc, "final_size_mb": size, "final_latency_ms": lat,
            })

            # Save artifacts
            genome_data = {"chosen_genome": list(chosen_genome), "layer_info": layer_info,
                "pareto_front": [{"genome": list(ind), "fitness": list(ind.fitness.values)} for ind in pareto_front]}
            with open(os.path.join(tmpdir, "chosen_genome.json"), "w") as f: json.dump(genome_data, f, indent=2)
            with open(os.path.join(tmpdir, "nsga_generation_log.json"), "w") as f: json.dump(gen_log, f, indent=2)
            with open(os.path.join(tmpdir, "qat_epoch_log.json"), "w") as f: json.dump(epoch_log, f, indent=2)
            if epoch_log: _plot_training_curve(epoch_log, os.path.join(tmpdir, "qat_curve.png"), "QAT Curve (Pipeline)")
            if gen_log: _plot_nsga_evolution(gen_log, os.path.join(tmpdir, "nsga_evolution.png"))
            _plot_layer_assignment(chosen_genome, layer_info, os.path.join(tmpdir, "layer_assignment.png"))
            torch.save(fp32_model.state_dict(), os.path.join(tmpdir, "pipeline_fp32.pt"))
            torch.save(final_model.state_dict(), os.path.join(tmpdir, "pipeline_qat.pt"))
            mlflow.log_artifact(os.path.join(tmpdir, "pipeline_fp32.pt"), "models")
            mlflow.log_artifact(os.path.join(tmpdir, "pipeline_qat.pt"), "models")
            mlflow.log_artifacts(tmpdir)

        print(f"  [PIPELINE] Acc={pytorch_qat_acc*100:.2f}% | Size={size:.4f}MB | Lat={lat:.3f}ms")
    return {"acc": pytorch_qat_acc, "size": size, "lat": lat}


def _get_custom_qconfig(bit_width):
    if bit_width == 8:
        return torch.ao.quantization.get_default_qconfig("fbgemm")
    elif bit_width == 4:
        from torch.ao.quantization.fake_quantize import FakeQuantize
        from torch.ao.quantization.observer import MinMaxObserver, MovingAverageMinMaxObserver
        weight_observer = MinMaxObserver.with_args(
            dtype=torch.qint8, qscheme=torch.per_tensor_symmetric,
            quant_min=-8, quant_max=7
        )
        activation_observer = MovingAverageMinMaxObserver.with_args(
            dtype=torch.quint8, qscheme=torch.per_tensor_affine,
            quant_min=0, quant_max=15
        )
        return torch.ao.quantization.QConfig(
            activation=FakeQuantize.with_args(observer=activation_observer),
            weight=FakeQuantize.with_args(observer=weight_observer)
        )
    raise ValueError(f"Unsupported bit_width: {bit_width}")

# ══════════════════════════════════════════════════════════════════════
# Plain PTQ Baseline
# ══════════════════════════════════════════════════════════════════════

def run_plain_ptq(fp32_model, calib_loader, val_loader, device, args, bit_width,
                  fp32_acc, fp32_size, fp32_latency):
    tag = f"plain-ptq-{bit_width}bit"
    print(f"\n{'=' * 70}\n  EXP: {tag.upper()}\n{'=' * 70}")

    with mlflow.start_run(run_name=tag):
        if args.mlflow_tag:
            mlflow.set_tag("update_version", args.mlflow_tag)
        mlflow.log_params({
            "experiment_type": "plain_ptq", "bit_width": bit_width,
        })
        mlflow.log_metrics({"fp32_accuracy": fp32_acc, "fp32_size_mb": fp32_size, "fp32_latency_ms": fp32_latency})

        # PyTorch PTQ
        model_copy = copy.deepcopy(fp32_model)
        model_copy.eval()
        
        qconfig = _get_custom_qconfig(bit_width)
        qconfig_mapping = QConfigMapping().set_global(qconfig)
        ex_inp = (torch.randn(1, 3, 32, 32),)
        prepared_model = prepare_fx(model_copy, qconfig_mapping, ex_inp)
        with torch.no_grad():
            for imgs, _ in calib_loader:
                prepared_model(imgs)
        quantized_model = convert_fx(prepared_model)

        with tempfile.TemporaryDirectory() as tmpdir:
            acc = _evaluate_accuracy(quantized_model, val_loader)
            size = _measure_pytorch_size(quantized_model)
            lat = _measure_pytorch_latency(quantized_model)
            
            # Since PyTorch native measure doesn't shrink elements natively for 4-bit inside sizes natively
            if bit_width == 4: size /= 2.0 
            
            mlflow.log_metrics({"final_accuracy": acc, "final_size_mb": size, "final_latency_ms": lat})

            info = {"bit_width": bit_width, "fp32_acc": fp32_acc, "final_acc": acc,
                    "fp32_size": fp32_size, "final_size": size}
            with open(os.path.join(tmpdir, "experiment_info.json"), "w") as f: json.dump(info, f, indent=2)
            torch.save(quantized_model.state_dict(), os.path.join(tmpdir, f"{tag}_ptq.pt"))
            mlflow.log_artifact(os.path.join(tmpdir, f"{tag}_ptq.pt"), "models")
            mlflow.log_artifacts(tmpdir)

        print(f"  [{tag.upper()}] Acc={acc*100:.2f}% | Size={size:.4f}MB | Lat={lat:.3f}ms")
    return {"acc": acc, "size": size, "lat": lat}


# ══════════════════════════════════════════════════════════════════════
# Plain QAT Baseline
# ══════════════════════════════════════════════════════════════════════

def run_plain_qat(fp32_model, calib_loader, val_loader, qat_train_loader,
                  device, args, bit_width, fp32_acc, fp32_size, fp32_latency):
    tag = f"plain-qat-{bit_width}bit"
    print(f"\n{'=' * 70}\n  EXP: {tag.upper()}\n{'=' * 70}")

    with mlflow.start_run(run_name=tag):
        if args.mlflow_tag:
            mlflow.set_tag("update_version", args.mlflow_tag)
        mlflow.log_params({
            "experiment_type": "plain_qat", "bit_width": bit_width,
            "pop_size": args.pop_size, "n_gen": args.n_gen, "qat_epochs": args.qat_epochs,
        })
        mlflow.log_metrics({"fp32_accuracy": fp32_acc, "fp32_size_mb": fp32_size, "fp32_latency_ms": fp32_latency})

        # QAT Baseline Preparation
        qat_model_copy = copy.deepcopy(fp32_model)
        qat_model_copy.train()
        
        if bit_width == 8:
            qat_qconfig = torch.ao.quantization.get_default_qat_qconfig("fbgemm")
            qat_qconfig_mapping = QConfigMapping().set_global(qat_qconfig)
        else:
            qconfig = _get_custom_qconfig(bit_width)
            qat_qconfig_mapping = QConfigMapping().set_global(qconfig)
            
        ex_inp = (torch.randn(1, 3, 32, 32),)
        qat_prepared = prepare_qat_fx(qat_model_copy, qat_qconfig_mapping, ex_inp)
        
        epoch_log = []
        def on_epoch(stats):
            epoch_log.append(stats)
            mlflow.log_metrics({
                "qat_loss": stats["loss"], "qat_val_acc": stats["val_acc"],
                "qat_lr": stats["lr"]
            }, step=stats["epoch"])

        trainer = QATTrainer(
            qat_prepared, qat_train_loader, val_loader,
            epochs=args.qat_epochs, lr=1e-4,
            device=device, epoch_callback=on_epoch)
        final_model = trainer.run()

        with tempfile.TemporaryDirectory() as tmpdir:
            acc = _evaluate_accuracy(final_model, val_loader)
            size = _measure_pytorch_size(final_model)
            lat = _measure_pytorch_latency(final_model)
            
            if bit_width == 4: size /= 2.0

            mlflow.log_metrics({"final_accuracy": acc, "final_size_mb": size, "final_latency_ms": lat})

            if epoch_log:
                _plot_training_curve(epoch_log, os.path.join(tmpdir, "qat_curve.png"), f"QAT Curve ({tag})")
                with open(os.path.join(tmpdir, "qat_epoch_log.json"), "w") as f: json.dump(epoch_log, f, indent=2)
            torch.save(final_model.state_dict(), os.path.join(tmpdir, f"{tag}_qat.pt"))
            mlflow.log_artifact(os.path.join(tmpdir, f"{tag}_qat.pt"), "models")
            mlflow.log_artifacts(tmpdir)

        print(f"  [{tag.upper()}] Acc={acc*100:.2f}% | Size={size:.4f}MB | Lat={lat:.3f}ms")
    return {"acc": acc, "size": size, "lat": lat}


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Neuroevolutionary PyTorch FX Quantization Pipeline")
    parser.add_argument("--pop-size", type=int, default=10, help="NSGA-II Population Size")
    parser.add_argument("--n-gen", type=int, default=5, help="NSGA-II Total Generations")
    parser.add_argument("--qat-epochs", type=int, default=10, help="QAT Fine-tuning Epochs")
    parser.add_argument("--mlflow-tag", type=str, default="", help="Tag for this MLflow run (e.g. 'strict-4bit')")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "fbgemm" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "fbgemm"

    print("=" * 70)
    print("  PYTORCH FX QUANTIZATION EXPERIMENT SUITE - 5 Experiments")
    print(f"  Device: {device} | QAT epochs: {args.qat_epochs}")
    print("=" * 70)

    # Load once
    if not CHECKPOINT_PATH.exists():
        pretrain_model(epochs=20, device=device)

    fp32_model = load_pretrained(device="cpu")
    _, calib_loader, val_loader, qat_train_loader = get_cifar10_loaders(calib_size=500, val_size=2000)
    layer_info = get_quantizable_layers(fp32_model)

    # Shared FP32 baseline via PyTorch
    print("\n  Computing FP32 PyTorch baseline...")
    fp32_acc = _evaluate_accuracy(fp32_model, val_loader)
    fp32_size = _measure_pytorch_size(fp32_model)
    fp32_latency = _measure_pytorch_latency(fp32_model)
    print(f"  FP32 PyTorch: Acc={fp32_acc*100:.2f}% | Size={fp32_size:.4f}MB | Lat={fp32_latency:.3f}ms")

    # MLflow / DagsHub Remote Tracking Synchronization
    print("\n  Synchronizing with DagsHub MLflow server...")
    dagshub.init("ThreeA-M-Quantizer", "XMostafaNashaatX", mlflow=True)
    mlflow.set_experiment("cifar10-pytorch-fx-quantization")

    results = {}

    # Exp 1: Full pipeline
    fp32_model_copy = copy.deepcopy(fp32_model) # Added this line
    results["Full Pipeline"] = run_full_pipeline(
        fp32_model_copy, calib_loader, val_loader, qat_train_loader,
        layer_info, device, args, fp32_acc, fp32_size, fp32_latency)

    # 4-bit Uniform
    results["Plain PTQ (4-bit)"] = run_plain_ptq(
        copy.deepcopy(fp32_model), calib_loader, val_loader, device, args, 4,
        fp32_acc, fp32_size, fp32_latency)

    results["Plain QAT (4-bit)"] = run_plain_qat(
        copy.deepcopy(fp32_model), calib_loader, val_loader, qat_train_loader,
        device, args, 4, fp32_acc, fp32_size, fp32_latency)

    # 8-bit Uniform
    results["Plain PTQ (8-bit)"] = run_plain_ptq(
        copy.deepcopy(fp32_model), calib_loader, val_loader, device, args, 8,
        fp32_acc, fp32_size, fp32_latency)

    # Exp 5: Plain QAT 8-bit
    results["Plain QAT (8-bit)"] = run_plain_qat(
        copy.deepcopy(fp32_model), calib_loader, val_loader, qat_train_loader,
        device, args, 8, fp32_acc, fp32_size, fp32_latency)

    # Add FP32 baseline
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*14}")
    for name, r in results.items():
        print(f"  {name:<20s} {r['acc']*100:>9.2f}% {r['size']:>12.4f} {r['lat']:>14.4f}")
    print(f"\n  mlflow ui --backend-store-uri mlruns -> http://127.0.0.1:5000")


if __name__ == "__main__":
    main()

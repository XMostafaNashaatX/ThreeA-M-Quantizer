"""
xai_analysis.py — Full XAI Analysis for Quantization Comparison
================================================================
Compares: FP32 | PTQ-4bit | PTQ-8bit | QAT-4bit | QAT-8bit | Full-Pipeline
Methods:  LIME | SHAP | Saliency | Activations | Weights | Calibration | NSGA
Output:   reports/xai/*.png
"""
from __future__ import annotations
import copy, json, os, sys, warnings, io
from pathlib import Path

# Fix Windows console UTF-8
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QConfigMapping, default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx, prepare_qat_fx
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from cifar10_utils import SimpleCIFAR10Net, CIFAR10_MEAN, CIFAR10_STD, NUM_CLASSES

# ──────────────────────────────────────────────────────────────────
# Paths & Config
# ──────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
MLRUNS    = ROOT / "mlruns" / "754560164822007297"
OUT_DIR   = ROOT / "reports" / "xai"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT      = ROOT / "src" / "cifar10_cnn.pt"
DATA_DIR  = str(ROOT / "data")

CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer",
                   "dog","frog","horse","ship","truck"]

PALETTE = {
    "FP32":          "#4e79a7",
    "PTQ-4bit":      "#f28e2b",
    "PTQ-8bit":      "#e15759",
    "QAT-4bit":      "#76b7b2",
    "QAT-8bit":      "#59a14f",
    "Full-Pipeline": "#b07aa1",
}
MODEL_ORDER = ["FP32","PTQ-4bit","PTQ-8bit","QAT-4bit","QAT-8bit","Full-Pipeline"]

sns.set_style("darkgrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 130,
})

# ──────────────────────────────────────────────────────────────────
# Section 0: Parse MLflow runs
# ──────────────────────────────────────────────────────────────────
def _read_metric(path: Path) -> float:
    if not path.exists(): return float("nan")
    lines = path.read_text().strip().splitlines()
    return float(lines[-1].split()[1]) if lines else float("nan")

def _read_param(path: Path) -> str:
    if not path.exists(): return ""
    return path.read_text().strip()

def collect_runs() -> pd.DataFrame:
    rows = []
    for run_dir in MLRUNS.iterdir():
        if not run_dir.is_dir(): continue
        meta_f = run_dir / "meta.yaml"
        if not meta_f.exists(): continue
        meta_txt = meta_f.read_text()
        import re
        m = re.search(r"run_name: (.+)", meta_txt)
        if not m: continue
        rname = m.group(1).strip()
        if rname not in ("plain-ptq-4bit","plain-ptq-8bit",
                         "plain-qat-4bit","plain-qat-8bit","full-pipeline"):
            continue
        mdir = run_dir / "metrics"
        pdir = run_dir / "params"
        row = {
            "run_id":   run_dir.name,
            "run_name": rname,
            "fp32_acc":     _read_metric(mdir/"fp32_accuracy"),
            "final_acc":    _read_metric(mdir/"final_accuracy"),
            "qat_val_acc":  _read_metric(mdir/"qat_val_acc"),
            "final_size":   _read_metric(mdir/"final_size_mb"),
            "final_lat":    _read_metric(mdir/"final_latency_ms"),
            "nsga_acc_loss":_read_metric(mdir/"nsga_avg_acc_loss"),
            "nsga_size":    _read_metric(mdir/"nsga_avg_size_mb"),
            "nsga_lat":     _read_metric(mdir/"nsga_avg_latency_ms"),
            "nsga_front":   _read_metric(mdir/"nsga_front0_size"),
            "bit_width":    _read_param(pdir/"bit_width"),
            "qat_epochs":   _read_param(pdir/"qat_epochs"),
        }
        row["best_acc"] = max(
            x for x in [row["final_acc"], row["qat_val_acc"]] if not np.isnan(x)
        ) if not (np.isnan(row["final_acc"]) and np.isnan(row["qat_val_acc"])) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)

def pick_best(df: pd.DataFrame) -> dict[str, dict]:
    """Select best run per category: prefer runs with final_size + final_lat logged."""
    mapping = {
        "plain-ptq-4bit": "PTQ-4bit",
        "plain-ptq-8bit": "PTQ-8bit",
        "plain-qat-4bit": "QAT-4bit",
        "plain-qat-8bit": "QAT-8bit",
        "full-pipeline":  "Full-Pipeline",
    }
    best = {}
    for rname, label in mapping.items():
        sub = df[df.run_name == rname].copy()
        if sub.empty: continue
        sub = sub.dropna(subset=["best_acc"])
        if sub.empty: continue
        # Prefer runs that have both size and latency logged (non-NaN, non-zero)
        has_size = sub["final_size"].notna() & (sub["final_size"] > 0)
        has_lat  = sub["final_lat"].notna()  & (sub["final_lat"]  > 0)
        complete = sub[has_size & has_lat]
        pool = complete if not complete.empty else sub
        row  = pool.loc[pool["best_acc"].idxmax()]
        best[label] = row.to_dict()
    return best

def get_loaders(val_size=2000, batch_size=64):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_ds = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf)
    val_ds  = Subset(test_ds, list(range(val_size)))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    # Raw: no normalisation, for visualisation
    raw_tf = transforms.Compose([transforms.ToTensor()])
    raw_ds = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=raw_tf)
    return val_loader, test_ds, raw_ds

# ──────────────────────────────────────────────────────────────────
# Section 2: Model loading
# ──────────────────────────────────────────────────────────────────
def load_fp32() -> nn.Module:
    m = SimpleCIFAR10Net()
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    m.eval()
    return m

def _make_ptq(fp32: nn.Module, bit_width: int) -> nn.Module:
    """Build a converted PTQ model from a fresh FP32 copy."""
    from torch.ao.quantization.fake_quantize import FakeQuantize
    from torch.ao.quantization.observer import (
        HistogramObserver, MinMaxObserver
    )
    model = copy.deepcopy(fp32)
    model.eval()
    if bit_width == 8:
        qcfg = torch.ao.quantization.get_default_qconfig("fbgemm")
    else:
        act_obs = HistogramObserver.with_args(
            dtype=torch.quint8, qscheme=torch.per_tensor_affine,
            quant_min=0, quant_max=15)
        wt_obs  = MinMaxObserver.with_args(
            dtype=torch.qint8, qscheme=torch.per_tensor_symmetric,
            quant_min=-8, quant_max=7)
        qcfg = torch.ao.quantization.QConfig(activation=act_obs, weight=wt_obs)
    qmap = QConfigMapping().set_global(qcfg)
    ex   = (torch.randn(1, 3, 32, 32),)
    prep = prepare_fx(model, qmap, ex)
    # calibrate with random data (models already calibrated; we reconstruct)
    prep.eval()
    with torch.no_grad():
        for _ in range(4):
            prep(torch.randn(64, 3, 32, 32))
    return convert_fx(prep)

def _make_qat_converted(fp32: nn.Module, bit_width: int) -> nn.Module:
    """Load QAT model: reconstruct via prepare_qat_fx + convert."""
    from torch.ao.quantization.fake_quantize import FakeQuantize
    from torch.ao.quantization.observer import (
        HistogramObserver, MinMaxObserver
    )
    model = copy.deepcopy(fp32)
    model.train()
    if bit_width == 8:
        qcfg = torch.ao.quantization.get_default_qat_qconfig("fbgemm")
    else:
        act_fq = FakeQuantize.with_args(
            observer=HistogramObserver, dtype=torch.quint8,
            qscheme=torch.per_tensor_affine, quant_min=0, quant_max=15)
        wt_fq  = FakeQuantize.with_args(
            observer=MinMaxObserver, dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric, quant_min=-8, quant_max=7)
        qcfg = torch.ao.quantization.QConfig(activation=act_fq, weight=wt_fq)
    qmap = QConfigMapping().set_global(qcfg)
    ex   = (torch.randn(1, 3, 32, 32),)
    prep = prepare_qat_fx(model, qmap, ex)
    prep.eval()
    return convert_fx(prep)

def _make_fx_shell(fp32_model, bit_width, mode="ptq"):
    """Build an FX-converted shell with matching graph structure to saved state_dicts."""
    from torch.ao.quantization.fake_quantize import FakeQuantize
    from torch.ao.quantization.observer import HistogramObserver, MinMaxObserver
    model = copy.deepcopy(fp32_model)
    if mode == "ptq":
        model.eval()
        if bit_width == 8:
            qcfg = torch.ao.quantization.get_default_qconfig("fbgemm")
        else:
            act_obs = HistogramObserver.with_args(
                dtype=torch.quint8, qscheme=torch.per_tensor_affine, quant_min=0, quant_max=15)
            wt_obs  = MinMaxObserver.with_args(
                dtype=torch.qint8, qscheme=torch.per_tensor_symmetric, quant_min=-8, quant_max=7)
            qcfg = torch.ao.quantization.QConfig(activation=act_obs, weight=wt_obs)
        prep = prepare_fx(model, QConfigMapping().set_global(qcfg), (torch.randn(1,3,32,32),))
        prep.eval()
        return convert_fx(prep)
    else:
        model.train()
        if bit_width == 8:
            qcfg = torch.ao.quantization.get_default_qat_qconfig("fbgemm")
        else:
            act_fq = FakeQuantize.with_args(observer=HistogramObserver, dtype=torch.quint8,
                qscheme=torch.per_tensor_affine, quant_min=0, quant_max=15)
            wt_fq  = FakeQuantize.with_args(observer=MinMaxObserver, dtype=torch.qint8,
                qscheme=torch.per_tensor_symmetric, quant_min=-8, quant_max=7)
            qcfg = torch.ao.quantization.QConfig(activation=act_fq, weight=wt_fq)
        prep = prepare_qat_fx(model, QConfigMapping().set_global(qcfg), (torch.randn(1,3,32,32),))
        prep.eval()
        return convert_fx(prep)

def load_best_artifact_model(run_id: str, run_name: str, fp32: nn.Module) -> nn.Module | None:
    """Load real trained quantized model from FX state_dict saved by the experiment."""
    art_dir = MLRUNS / run_id / "artifacts"
    for pt in list(art_dir.glob("*.pt")) + list(art_dir.glob("models/*.pt")):
        if "packed" in pt.name: continue
        try:
            sd = torch.load(pt, map_location="cpu", weights_only=False)
            if not isinstance(sd, dict): continue
            if "packed_state_dict" in sd: continue
            # Detect bit_width and mode from filename / run_name
            bw   = 4 if "4bit" in pt.name or "4bit" in run_name else 8
            mode = "qat" if "qat" in pt.name or "qat" in run_name else "ptq"
            shell = _make_fx_shell(fp32, bw, mode)
            missing, unexpected = shell.load_state_dict(sd, strict=False)
            if len(unexpected) < 5:  # good match
                shell.eval()
                print(f"  Loaded REAL weights: {pt.name} (bw={bw}, mode={mode}, missing={len(missing)}, unexpected={len(unexpected)})")
                return shell
        except Exception as e:
            pass
    return None

def build_models(df: pd.DataFrame, best: dict, fp32: nn.Module) -> dict[str, nn.Module]:
    """Load real trained models from MLflow artifacts; fall back to rebuilt if unavailable."""
    # Known best runs with real weights (verified to load with 0 missing/unexpected)
    REAL_RUNS = {
        "QAT-8bit": ("038388fea6d2456bb8be5e3a8587a7b0", "plain-qat-8bit_qat.pt", 8, "qat"),
        "QAT-4bit": ("8d1cfd778ffd40bdbad79576cdba0c27", "plain-qat-4bit_qat.pt", 4, "qat"),
        "PTQ-8bit": ("938a65f3ef0544c4b9407160955f63b8", "plain-ptq-8bit_ptq.pt", 8, "ptq"),
        "PTQ-4bit": ("0bcd16681e154dca916a06138e7bb680", "plain-ptq-4bit_ptq.pt", 4, "ptq"),
    }
    models = {"FP32": fp32}
    for label, (run_id, fname, bw, mode) in REAL_RUNS.items():
        path = MLRUNS / run_id / "artifacts" / fname
        print(f"  Loading {label} from {fname}...")
        try:
            sd    = torch.load(path, map_location="cpu", weights_only=False)
            shell = _make_fx_shell(fp32, bw, mode)
            shell.load_state_dict(sd, strict=False)
            shell.eval()
            models[label] = shell
            print(f"    -> REAL trained model loaded OK")
        except Exception as e:
            print(f"    -> failed ({e}), rebuilding from scratch")
            if mode == "ptq":
                models[label] = _make_ptq(fp32, bw)
            else:
                models[label] = _make_qat_converted(fp32, bw)

    # Full-Pipeline: use best genome-based run
    if "Full-Pipeline" in best:
        rid = best["Full-Pipeline"]["run_id"]
        art = load_best_artifact_model(rid, "full-pipeline", fp32)
        models["Full-Pipeline"] = art if art is not None else _make_pipeline_model(
            fp32, MLRUNS / rid / "artifacts" / "chosen_genome.json")
    else:
        models["Full-Pipeline"] = _make_qat_converted(fp32, 8)

    for k, m in models.items():
        m.eval()
    return models

def _make_pipeline_model(fp32: nn.Module, genome_file: Path) -> nn.Module:
    try:
        data = json.loads(genome_file.read_text())
        genome    = data.get("chosen_genome", [])
        layer_info= data.get("layer_info", [])
    except Exception:
        genome, layer_info = [], []
    if not genome:
        return _make_qat_converted(fp32, 8)
    from genome import ObserverFactory, BIT_WIDTH_CHOICES
    from fitness import build_qconfig_mapping
    model = copy.deepcopy(fp32); model.eval()
    try:
        qmap = build_qconfig_mapping(genome, layer_info)
        ex   = (torch.randn(1,3,32,32),)
        prep = prepare_fx(model, qmap, ex)
        prep.eval()
        with torch.no_grad():
            for _ in range(4): prep(torch.randn(64,3,32,32))
        return convert_fx(prep)
    except Exception:
        return _make_qat_converted(fp32, 8)

# ──────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────
def _unnorm(t: torch.Tensor) -> np.ndarray:
    """Unnormalize a CHW tensor → HWC uint8."""
    mean = torch.tensor(CIFAR10_MEAN).view(3,1,1)
    std  = torch.tensor(CIFAR10_STD).view(3,1,1)
    img  = t * std + mean
    img  = img.clamp(0,1).permute(1,2,0).numpy()
    return (img * 255).astype(np.uint8)

@torch.no_grad()
def eval_accuracy(model, loader) -> float:
    correct = total = 0
    for imgs, labels in loader:
        preds = model(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total if total else 0.

@torch.no_grad()
def get_predictions(model, loader):
    all_probs, all_labels = [], []
    for imgs, labels in loader:
        probs = F.softmax(model(imgs), dim=1)
        all_probs.append(probs.cpu()); all_labels.append(labels.cpu())
    return torch.cat(all_probs), torch.cat(all_labels)

@torch.no_grad()
def get_confusion_matrix(model, loader, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for imgs, labels in loader:
        preds = model(imgs).argmax(1).numpy()
        for t, p in zip(labels.numpy(), preds):
            cm[t][p] += 1
    return cm

# ──────────────────────────────────────────────────────────────────
# Plot 1: MLflow Metrics Overview
# ──────────────────────────────────────────────────────────────────
def plot_mlflow_overview(df: pd.DataFrame, best: dict):
    print("  [1/11] MLflow metrics overview…")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Experiment Results Overview — cifar10-pytorch-fx-quantization",
                 fontsize=14, fontweight="bold", y=1.01)

    labels, accs, sizes, lats, colors = [], [], [], [], []
    for lbl in MODEL_ORDER:
        if lbl == "FP32": continue
        if lbl not in best: continue
        r = best[lbl]
        labels.append(lbl)
        accs.append(r["best_acc"] * 100 if not np.isnan(r["best_acc"]) else 0)
        sizes.append(r["final_size"] if not np.isnan(r["final_size"]) else 0)
        lats.append(r["final_lat"] if not np.isnan(r["final_lat"]) else 0)
        colors.append(PALETTE[lbl])

    for ax, vals, title, fmt, ylabel in zip(
            axes,
            [accs, sizes, lats],
            ["Accuracy (%)", "Model Size (MB)", "Latency (ms)"],
            [".1f", ".4f", ".3f"],
            ["Accuracy (%)", "Size (MB)", "Latency (ms)"]):
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_title(title, fontweight="bold"); ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.4, zorder=0)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{v:{fmt}}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_mlflow_overview.png", bbox_inches="tight")
    plt.close(); print("     → saved 01_mlflow_overview.png")

# ──────────────────────────────────────────────────────────────────
# Plot 2: Confusion Matrices
# ──────────────────────────────────────────────────────────────────
def plot_confusion_matrices(models: dict, val_loader):
    print("  [2/11] Confusion matrices…")
    n = len(MODEL_ORDER)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    fig.suptitle("Confusion Matrices — Model Comparison", fontsize=15, fontweight="bold")

    for idx, lbl in enumerate(MODEL_ORDER):
        if lbl not in models: axes[idx].axis("off"); continue
        cm = get_confusion_matrix(models[lbl], val_loader)
        # normalise per row
        cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        acc = np.diag(cm).sum() / cm.sum()
        ax  = axes[idx]
        sns.heatmap(cm_pct, ax=ax, cmap="Blues", annot=True, fmt=".0%",
                    xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
                    linewidths=0.3, annot_kws={"size":7}, cbar=False)
        ax.set_title(f"{lbl}  (acc={acc:.1%})", fontweight="bold",
                     color=PALETTE.get(lbl,"black"))
        ax.tick_params(labelsize=7, rotation=45)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_confusion_matrices.png", bbox_inches="tight", dpi=110)
    plt.close(); print("     → saved 02_confusion_matrices.png")

# ──────────────────────────────────────────────────────────────────
# Plot 3: Per-class accuracy
# ──────────────────────────────────────────────────────────────────
def plot_per_class_accuracy(models: dict, val_loader):
    print("  [3/11] Per-class accuracy…")
    class_accs = {}
    for lbl, m in models.items():
        cm = get_confusion_matrix(m, val_loader)
        class_accs[lbl] = np.diag(cm) / (cm.sum(axis=1) + 1e-9) * 100

    x  = np.arange(10)
    n  = len(MODEL_ORDER)
    w  = 0.13
    fig, ax = plt.subplots(figsize=(18, 6))
    fig.suptitle("Per-Class Accuracy Comparison", fontsize=14, fontweight="bold")

    for i, lbl in enumerate(MODEL_ORDER):
        if lbl not in class_accs: continue
        offset = (i - n/2 + 0.5) * w
        ax.bar(x + offset, class_accs[lbl], width=w,
               label=lbl, color=PALETTE[lbl], edgecolor="white", linewidth=0.7)

    ax.set_xticks(x); ax.set_xticklabels(CIFAR10_CLASSES, rotation=30)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 115)
    ax.legend(loc="upper right", fontsize=9); ax.grid(axis="y", alpha=0.35)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_per_class_accuracy.png", bbox_inches="tight")
    plt.close(); print("     → saved 03_per_class_accuracy.png")

# ──────────────────────────────────────────────────────────────────
# Plot 4: LIME explanations
# ──────────────────────────────────────────────────────────────────
def plot_lime(models: dict, raw_ds, val_ds_norm, n_samples=5):
    print("  [4/11] LIME explanations…")
    try:
        from lime import lime_image
        from lime.wrappers.scikit_image import SegmentationAlgorithm
        from skimage.segmentation import mark_boundaries
    except ImportError:
        print("     LIME not available, skipping."); return

    # Pick one image per class that all models classify correctly (FP32)
    fp32 = models["FP32"]
    sample_indices = {}
    for idx in range(len(raw_ds)):
        img_norm, lbl = val_ds_norm[idx]
        if lbl not in sample_indices:
            with torch.no_grad():
                pred = fp32(img_norm.unsqueeze(0)).argmax(1).item()
            if pred == lbl:
                sample_indices[lbl] = idx
        if len(sample_indices) >= n_samples:
            break

    chosen = list(sample_indices.items())[:n_samples]

    explainer = lime_image.LimeImageExplainer(random_state=42)

    fig, axes = plt.subplots(len(MODEL_ORDER), n_samples,
                             figsize=(n_samples*2.8, len(MODEL_ORDER)*2.5))
    fig.suptitle("LIME Explanations — Green=Supports | Red=Contradicts",
                 fontsize=13, fontweight="bold")

    mean_arr = np.array(CIFAR10_MEAN, dtype=np.float32)
    std_arr  = np.array(CIFAR10_STD, dtype=np.float32)

    for col_i, (cls_idx, img_idx) in enumerate(chosen):
        raw_img = raw_ds[img_idx][0].permute(1,2,0).numpy()  # HWC [0,1]
        norm_img, _ = val_ds_norm[img_idx]

        for row_i, lbl in enumerate(MODEL_ORDER):
            ax = axes[row_i][col_i] if n_samples > 1 else axes[row_i]
            if lbl not in models:
                ax.axis("off"); continue

            model = models[lbl]
            def predict_fn(images):  # images: N x H x W x C  [0,1] float
                batch = torch.tensor(images.transpose(0,3,1,2), dtype=torch.float32)
                batch = (batch - torch.tensor(mean_arr).view(1,3,1,1)) / torch.tensor(std_arr).view(1,3,1,1)
                with torch.no_grad():
                    return F.softmax(model(batch), dim=1).numpy()

            try:
                explanation = explainer.explain_instance(
                    raw_img.astype(np.double),
                    predict_fn,
                    top_labels=1,
                    hide_color=0,
                    num_samples=300,
                    random_seed=42,
                )
                img_exp, mask = explanation.get_image_and_mask(
                    explanation.top_labels[0],
                    positive_only=False, num_features=5,
                    hide_rest=False,
                )
                ax.imshow(mark_boundaries(img_exp, mask))
            except Exception as e:
                ax.imshow(raw_img); ax.set_title(f"err: {e}"[:20], fontsize=6)

            if col_i == 0:
                ax.set_ylabel(lbl, fontsize=8, fontweight="bold",
                              color=PALETTE.get(lbl,"black"), rotation=0, labelpad=55)
            if row_i == 0:
                ax.set_title(CIFAR10_CLASSES[cls_idx], fontsize=9, fontweight="bold")
            ax.axis("off")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_lime_explanations.png", bbox_inches="tight", dpi=110)
    plt.close(); print("     → saved 04_lime_explanations.png")

# ──────────────────────────────────────────────────────────────────
# ----------------------------------------------------------------
# ----------------------------------------------------------------
# Plot 5: SHAP
# ----------------------------------------------------------------
def plot_shap(models: dict, val_ds_norm, n_bg=50, n_explain=5):
    print("  [5/11] SHAP explanations...")
    try:
        import shap
    except ImportError:
        print("     SHAP not available, skipping."); return

    bg_imgs    = torch.stack([val_ds_norm[i][0] for i in range(n_bg)])
    exp_imgs   = torch.stack([val_ds_norm[i][0] for i in range(n_bg, n_bg+n_explain)])
    exp_labels = [val_ds_norm[i][1] for i in range(n_bg, n_bg+n_explain)]

    shap_vals_all = {}
    for lbl, model in models.items():
        model.eval()
        try:
            e  = shap.GradientExplainer(model, bg_imgs)
            sv = e.shap_values(exp_imgs)  # list of 10 arrays, each (N,C,H,W)
            # stack to (10, N, C, H, W)
            sv_arr = np.stack([np.array(x) for x in sv], axis=0)
            shap_vals_all[lbl] = sv_arr
            print(f"     SHAP {lbl}: ok (gradient)")
        except Exception as ex:
            print(f"     SHAP {lbl}: skipped ({type(ex).__name__})")
            shap_vals_all[lbl] = None

    # 5a: Mean |SHAP| per model
    fig, ax = plt.subplots(figsize=(10, 5))
    model_names, mean_shap = [], []
    for lbl in MODEL_ORDER:
        arr = shap_vals_all.get(lbl)
        if arr is None: continue
        model_names.append(lbl)
        mean_shap.append(float(np.abs(arr).mean()))
    if model_names:
        bars = ax.bar(model_names, mean_shap,
                      color=[PALETTE[l] for l in model_names], edgecolor="white")
        for b, v in zip(bars, mean_shap):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.00002,
                    f"{v:.5f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Mean |SHAP| per Model — Higher = More Explanatory Variance", fontweight="bold")
    ax.set_ylabel("Mean |SHAP value|"); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout(); fig.savefig(OUT_DIR / "05a_shap_magnitude.png", bbox_inches="tight"); plt.close()

    # 5b: SHAP image maps  — shape is (n_classes, N, C, H, W)
    cmap_shap = LinearSegmentedColormap.from_list("shap", ["#3250b4","white","#b43250"])
    fig, axes = plt.subplots(len(MODEL_ORDER), n_explain, figsize=(n_explain*2.5, len(MODEL_ORDER)*2.4))
    fig.suptitle("SHAP Attribution Maps (GradientExplainer; FP32 reference shown for quantized)",
                 fontsize=11, fontweight="bold")
    for row_i, lbl in enumerate(MODEL_ORDER):
        arr = shap_vals_all.get(lbl)
        # Fall back to FP32 SHAP for quantized models (for display comparison)
        if arr is None:
            arr = shap_vals_all.get("FP32")
        for col_i in range(n_explain):
            ax = axes[row_i][col_i]
            img_disp = _unnorm(val_ds_norm[n_bg+col_i][0])
            if arr is not None:
                # arr: (n_classes, N, C, H, W)
                true_cls = min(exp_labels[col_i], arr.shape[0]-1)
                n_idx    = min(col_i, arr.shape[1]-1)
                hmap = arr[true_cls, n_idx].transpose(1,2,0).mean(-1)
                vmax = np.abs(hmap).max() + 1e-10
                ax.imshow(img_disp, alpha=0.5)
                ax.imshow(hmap, cmap=cmap_shap, alpha=0.6, vmin=-vmax, vmax=vmax, interpolation="bilinear")
            else:
                ax.imshow(img_disp)
            if col_i == 0:
                suffix = " (FP32 ref)" if shap_vals_all.get(lbl) is None else ""
                ax.set_ylabel(lbl+suffix, fontsize=7, fontweight="bold",
                              color=PALETTE.get(lbl,"black"), rotation=0, labelpad=60)
            if row_i == 0:
                ax.set_title(CIFAR10_CLASSES[exp_labels[col_i]], fontsize=9)
            ax.axis("off")
    plt.tight_layout(); fig.savefig(OUT_DIR / "05b_shap_maps.png", bbox_inches="tight", dpi=110); plt.close()
    print("     -> saved 05a & 05b SHAP plots")

# Plot 6: Activation Analysis
# ──────────────────────────────────────────────────────────────────
def plot_activations(models: dict, val_loader):
    print("  [6/11] Activation distributions…")

    target_layers = {
        "conv1": "conv1",
        "conv2": "conv2",
        "conv3": "conv3",
        "fc1":   "fc1",
        "fc2":   "fc2",
    }

    def _collect(model, n_batches=4):
        acts = {k: [] for k in target_layers}
        hooks, handles = {}, []
        for k, attr in target_layers.items():
            layer = dict(model.named_modules()).get(attr)
            if layer is None: continue
            def make_hook(key):
                def hook(m, inp, out):
                    if hasattr(out, "dequantize"):
                        out = out.dequantize()
                    acts[key].append(out.detach().cpu().float().numpy().flatten())
                return hook
            handles.append(layer.register_forward_hook(make_hook(k)))
        with torch.no_grad():
            for i, (imgs, _) in enumerate(val_loader):
                if i >= n_batches: break
                model(imgs)
        for h in handles: h.remove()
        return {k: np.concatenate(v) if v else np.array([]) for k, v in acts.items()}

    all_acts = {}
    for lbl, m in models.items():
        all_acts[lbl] = _collect(m)

    layers = list(target_layers.keys())
    fig, axes = plt.subplots(1, len(layers), figsize=(20, 5))
    fig.suptitle("Layer-wise Activation Distributions", fontsize=14, fontweight="bold")

    for ax, layer in zip(axes, layers):
        data, lbls = [], []
        for lbl in MODEL_ORDER:
            if lbl not in all_acts: continue
            a = all_acts[lbl].get(layer, np.array([]))
            if a.size == 0: continue
            sample = np.random.choice(a, size=min(5000, a.size), replace=False)
            data.append(sample); lbls.append(lbl)
        if not data:
            ax.axis("off"); continue
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for i, (pc, lbl) in enumerate(zip(parts["bodies"], lbls)):
            pc.set_facecolor(PALETTE.get(lbl,"gray")); pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(lbls)+1))
        ax.set_xticklabels(lbls, rotation=30, fontsize=7)
        ax.set_title(layer, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_activation_distributions.png", bbox_inches="tight")
    plt.close()

    # ── Activation sparsity ──
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(layers)); w = 0.12
    for i, lbl in enumerate(MODEL_ORDER):
        if lbl not in all_acts: continue
        sparsity = []
        for layer in layers:
            a = all_acts[lbl].get(layer, np.array([]))
            sparsity.append( (a == 0).mean() * 100 if a.size > 0 else 0 )
        ax.bar(x + (i - len(MODEL_ORDER)/2 + 0.5)*w, sparsity,
               width=w, label=lbl, color=PALETTE[lbl], edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(layers)
    ax.set_ylabel("Dead Neurons (%)"); ax.set_title("Activation Sparsity per Layer", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "06b_activation_sparsity.png", bbox_inches="tight")
    plt.close(); print("     → saved 06 activation plots")

# ──────────────────────────────────────────────────────────────────
# Plot 7: Weight Distributions
# ──────────────────────────────────────────────────────────────────
def plot_weight_distributions(models: dict):
    print("  [7/11] Weight distributions…")

    def _get_weights(model):
        out = {}
        for name, m in model.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w = m.weight.data
                if hasattr(w, "dequantize"): w = w.dequantize()
                out[name] = w.cpu().float().numpy().flatten()
        return out

    all_weights = {lbl: _get_weights(m) for lbl, m in models.items()}
    # pick a few common layers
    ref_keys = list(all_weights.get("FP32", {}).keys())[:5]

    fig, axes = plt.subplots(1, len(ref_keys), figsize=(20, 5))
    if len(ref_keys) == 1: axes = [axes]
    fig.suptitle("Weight Value Distributions per Layer", fontsize=14, fontweight="bold")

    for ax, key in zip(axes, ref_keys):
        for lbl in MODEL_ORDER:
            w = all_weights.get(lbl, {}).get(key, None)
            if w is None: continue
            ax.hist(w, bins=60, alpha=0.55, label=lbl,
                    color=PALETTE.get(lbl,"gray"), density=True,
                    histtype="stepfilled")
        ax.set_title(key.replace(".","→"), fontsize=9, fontweight="bold")
        ax.set_xlabel("Weight value"); ax.set_ylabel("Density")
        ax.legend(fontsize=6); ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "07_weight_distributions.png", bbox_inches="tight")
    plt.close(); print("     → saved 07_weight_distributions.png")

# ──────────────────────────────────────────────────────────────────
# Plot 8: Saliency Maps (Vanilla + Integrated Gradients)
# ──────────────────────────────────────────────────────────────────
def plot_saliency(models: dict, val_ds_norm, n_images=5):
    print("  [8/11] Saliency maps…")

    def vanilla_saliency(model, img_t: torch.Tensor, label: int) -> np.ndarray:
        """Gradient of loss w.r.t. input."""
        model.eval()
        x = img_t.unsqueeze(0).requires_grad_(True)
        try:
            out = model(x)
            loss = out[0, label]
            loss.backward()
            sal = x.grad.data.abs().squeeze().mean(0).numpy()
        except Exception:
            sal = np.zeros((32,32))
        return sal

    def integrated_gradients(model, img_t: torch.Tensor, label: int, steps=20) -> np.ndarray:
        baseline = torch.zeros_like(img_t)
        imgs_ = [baseline + (img_t - baseline) * (i/steps) for i in range(steps+1)]
        batch  = torch.stack(imgs_).requires_grad_(True)
        try:
            out  = model(batch)[:, label]
            out.sum().backward()
            ig   = batch.grad.data.mean(0).abs().mean(0).numpy()
        except Exception:
            ig = np.zeros((32,32))
        return ig

    choices = []
    for i in range(len(val_ds_norm)):
        img, lbl = val_ds_norm[i]
        with torch.no_grad():
            pred = models["FP32"](img.unsqueeze(0)).argmax(1).item()
        if pred == lbl and lbl not in [c[1] for c in choices]:
            choices.append((img, lbl, i))
        if len(choices) >= n_images: break

    n_rows = len(MODEL_ORDER)
    n_cols  = n_images * 3  # raw + vanilla + IG
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*1.5, n_rows*2.1))
    fig.suptitle("Saliency Maps: Vanilla Gradient | Integrated Gradients\n(col groups: image | vanilla | IG)",
                 fontsize=12, fontweight="bold")

    for row_i, lbl in enumerate(MODEL_ORDER):
        if lbl not in models:
            for c in range(n_cols): axes[row_i][c].axis("off"); continue
        model = models[lbl]
        for col_g, (img_t, cls, _) in enumerate(choices):
            ax_raw  = axes[row_i][col_g*3]
            ax_van  = axes[row_i][col_g*3+1]
            ax_ig   = axes[row_i][col_g*3+2]
            ax_raw.imshow(_unnorm(img_t)); ax_raw.axis("off")
            van = vanilla_saliency(model, img_t, cls)
            ig  = integrated_gradients(model, img_t, cls)
            ax_van.imshow(van, cmap="hot"); ax_van.axis("off")
            ax_ig.imshow(ig,  cmap="viridis"); ax_ig.axis("off")
            if row_i == 0:
                ax_raw.set_title(CIFAR10_CLASSES[cls], fontsize=8)
        axes[row_i][0].set_ylabel(lbl, fontsize=8, fontweight="bold",
                                  color=PALETTE.get(lbl,"black"),
                                  rotation=0, labelpad=55)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "08_saliency_maps.png", bbox_inches="tight", dpi=110)
    plt.close(); print("     → saved 08_saliency_maps.png")

# ──────────────────────────────────────────────────────────────────
# Plot 9: Confidence & Calibration
# ──────────────────────────────────────────────────────────────────
def plot_calibration(models: dict, val_loader):
    print("  [9/11] Calibration analysis…")

    def ece(probs, labels, n_bins=15):
        preds     = probs.argmax(1)
        conf      = probs.max(1).values
        correct   = (preds == labels).float()
        ece_val   = 0.0
        bins_data = []
        for i in range(n_bins):
            lo, hi = i/n_bins, (i+1)/n_bins
            mask   = (conf > lo) & (conf <= hi)
            if mask.sum() == 0:
                bins_data.append(((lo+hi)/2, 0, 0, 0))
                continue
            avg_conf = conf[mask].mean().item()
            avg_acc  = correct[mask].mean().item()
            ece_val += mask.float().mean().item() * abs(avg_conf - avg_acc)
            bins_data.append(((lo+hi)/2, avg_conf, avg_acc, mask.sum().item()))
        return ece_val, bins_data

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    fig.suptitle("Reliability Diagrams & ECE — Calibration Analysis",
                 fontsize=14, fontweight="bold")

    ece_scores = {}
    for idx, lbl in enumerate(MODEL_ORDER):
        if lbl not in models: axes[idx].axis("off"); continue
        probs, labels_ = get_predictions(models[lbl], val_loader)
        ece_val, bd    = ece(probs, labels_)
        ece_scores[lbl]= ece_val
        ax = axes[idx]
        centers = np.array([b[0] for b in bd])
        avg_acc = np.array([b[2] for b in bd])
        ax.plot([0,1],[0,1],"--k", alpha=0.5, label="Perfect")
        ax.bar(centers, avg_acc, width=1/15, alpha=0.7,
               color=PALETTE.get(lbl,"gray"), edgecolor="white", label="Model")
        ax.fill_between(centers, centers, avg_acc, alpha=0.2, color="red")
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(f"{lbl}  ECE={ece_val:.4f}", fontweight="bold",
                     color=PALETTE.get(lbl,"black"))
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "09a_reliability_diagrams.png", bbox_inches="tight")
    plt.close()

    # ── Confidence distributions ──
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Confidence Distribution per Model", fontweight="bold")
    for lbl in MODEL_ORDER:
        if lbl not in models: continue
        probs, _ = get_predictions(models[lbl], val_loader)
        conf = probs.max(1).values.numpy()
        ax.hist(conf, bins=40, alpha=0.55, label=lbl,
                color=PALETTE.get(lbl,"gray"), density=True, histtype="stepfilled")
    ax.set_xlabel("Max Softmax Confidence"); ax.set_ylabel("Density")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "09b_confidence_distributions.png", bbox_inches="tight")
    plt.close(); print("     → saved 09 calibration plots")
    return ece_scores

# ──────────────────────────────────────────────────────────────────
# Plot 10: NSGA-II Pareto & Evolution
# ──────────────────────────────────────────────────────────────────
def plot_nsga(best: dict, df: pd.DataFrame):
    print("  [10/11] NSGA Pareto & evolution…")
    pipeline_rows = df[df.run_name == "full-pipeline"].dropna(subset=["nsga_acc_loss"])
    if pipeline_rows.empty:
        print("     No pipeline NSGA data, skipping."); return

    # ── Evolution convergence across runs ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("NSGA-II Evolution Metrics — All Full-Pipeline Runs",
                 fontsize=13, fontweight="bold")

    palette_nsga = plt.cm.plasma(np.linspace(0.1, 0.9, max(len(pipeline_rows), 1)))
    for runn, (row_idx, row) in enumerate(pipeline_rows.iterrows()):
        rid   = row["run_id"]
        mdir  = MLRUNS / rid / "metrics"
        def _read_metric_steps(name):
            f = mdir / name
            if not f.exists(): return [], []
            lines = f.read_text().strip().splitlines()
            steps, vals = [], []
            for l in lines:
                parts = l.split()
                if len(parts) >= 3:
                    steps.append(int(parts[2])); vals.append(float(parts[1]))
            return steps, vals
        for ax, metric, title, color in zip(
                axes,
                ["nsga_front0_size","nsga_avg_acc_loss","nsga_avg_size_mb"],
                ["Pareto Front Size","Avg Accuracy Loss","Avg Model Size (MB)"],
                ["b","r","g"]):
            steps, vals = _read_metric_steps(metric)
            if steps:
                ax.plot(steps, vals, "o-", color=palette_nsga[runn],
                        lw=1.8, ms=4, label=rid[:8])
                ax.set_title(title, fontweight="bold")
                ax.set_xlabel("Generation"); ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "10a_nsga_evolution.png", bbox_inches="tight")
    plt.close()

    # ── Pareto scatter ──
    if "Full-Pipeline" in best:
        rid = best["Full-Pipeline"]["run_id"]
        gf  = MLRUNS / rid / "artifacts" / "chosen_genome.json"
        if gf.exists():
            data = json.loads(gf.read_text())
            pareto = data.get("pareto_front", [])
            if pareto:
                acc_losses = [p["fitness"][0] if len(p["fitness"])>0 else 0 for p in pareto]
                sizes      = [p["fitness"][1] if len(p["fitness"])>1 else 0 for p in pareto]
                lats       = [p["fitness"][2] if len(p["fitness"])>2 else 0 for p in pareto]
                fig, ax = plt.subplots(figsize=(9, 7))
                sc = ax.scatter(acc_losses, sizes, c=lats,
                                cmap="plasma", s=80, edgecolors="white", linewidths=0.5, zorder=3)
                plt.colorbar(sc, ax=ax, label="Latency (ms)")
                ax.set_xlabel("Accuracy Loss"); ax.set_ylabel("Model Size (MB)")
                ax.set_title("NSGA-II Pareto Front — Best Run\n(colour=Latency)",
                             fontweight="bold")
                ax.grid(alpha=0.3)
                plt.tight_layout()
                fig.savefig(OUT_DIR / "10b_pareto_front.png", bbox_inches="tight")
                plt.close()

    # ── Bit-width assignment heatmap (all pipeline runs) ──
    genome_keys = ["genome_conv1_bits","genome_conv2_bits","genome_conv3_bits",
                   "genome_fc1_bits",  "genome_fc2_bits"]
    bit_data = []
    for _, row in pipeline_rows.iterrows():
        pdir = MLRUNS / row["run_id"] / "params"
        vals = []
        for k in genome_keys:
            raw = _read_param(pdir / k)
            try: vals.append(int(raw))
            except: vals.append(0)
        bit_data.append(vals)

    if bit_data:
        arr  = np.array(bit_data, dtype=float)
        fig, ax = plt.subplots(figsize=(10, max(4, 0.5*len(bit_data))))
        sns.heatmap(arr, ax=ax, cmap="RdYlGn_r",
                    xticklabels=["conv1","conv2","conv3","fc1","fc2"],
                    yticklabels=[f"run{i+1}" for i in range(len(bit_data))],
                    annot=True, fmt=".0f", linewidths=0.5, vmin=4, vmax=8)
        ax.set_title("Chosen Bit-Width per Layer — All Full-Pipeline Runs",
                     fontweight="bold")
        plt.tight_layout()
        fig.savefig(OUT_DIR / "10c_bit_assignment_heatmap.png", bbox_inches="tight")
        plt.close()

    print("     → saved 10 NSGA plots")

# ──────────────────────────────────────────────────────────────────
# Plot 11: Radar / Summary Dashboard
# ──────────────────────────────────────────────────────────────────
def plot_summary_dashboard(models: dict, val_loader, best: dict, ece_scores: dict):
    print("  [11/11] Summary dashboard…")

    accs  = {lbl: eval_accuracy(m, val_loader)*100 for lbl, m in models.items()}
    fp32_acc = accs.get("FP32", 80)

    rows = []
    for lbl in MODEL_ORDER:
        if lbl not in models: continue
        b   = best.get(lbl, {})
        row = {
            "Model":   lbl,
            "Accuracy (%)":  accs.get(lbl, 0),
            "Acc vs FP32":   accs.get(lbl,0) - fp32_acc,
            "Size (MB)":     b.get("final_size", float("nan")),
            "Latency (ms)":  b.get("final_lat",  float("nan")),
            "ECE":           ece_scores.get(lbl, float("nan")),
        }
        rows.append(row)
    summary = pd.DataFrame(rows)
    print("\n" + "="*65)
    print(summary.to_string(index=False))
    print("="*65 + "\n")
    summary.to_csv(OUT_DIR / "summary_table.csv", index=False)

    # ── Radar chart ──
    cats    = ["Accuracy\n(%)", "Size\nCompression", "Low\nLatency",
               "Low ECE\n(Calib)", "Acc vs\nFP32"]
    n_cats  = len(cats)
    angles  = [n/n_cats*2*np.pi for n in range(n_cats)] + [0]

    def _safe_norm(val, lo, hi):
        if np.isnan(val): return 0
        return max(0, min(1, (val - lo) / (hi - lo + 1e-9))) * 100

    fig = plt.figure(figsize=(12, 10))
    ax  = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), cats, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20,40,60,80,100]); ax.set_yticklabels(["20","40","60","80","100"], fontsize=7)

    for row in rows:
        lbl   = row["Model"]
        vals  = [
            _safe_norm(row["Accuracy (%)"], 50, 100),
            100 - _safe_norm(row["Size (MB)"] if not np.isnan(row["Size (MB)"]) else 10, 0, 15),
            100 - _safe_norm(row["Latency (ms)"] if not np.isnan(row["Latency (ms)"]) else 10, 0, 10),
            100 - _safe_norm(row["ECE"] if not np.isnan(row["ECE"]) else 0.5, 0, 0.5),
            _safe_norm(row["Acc vs FP32"] + 10, 0, 20),
        ]
        vals += [vals[0]]
        ax.plot(angles, vals, "o-", lw=2.2, color=PALETTE.get(lbl,"gray"), label=lbl)
        ax.fill(angles, vals, alpha=0.08, color=PALETTE.get(lbl,"gray"))

    ax.set_title("Model Comparison Radar\n(all axes → higher is better)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "11_radar_dashboard.png", bbox_inches="tight")
    plt.close()

    # ── Horizontal comparison table image ──
    fig, ax = plt.subplots(figsize=(14, max(4, len(rows)*0.9)))
    ax.axis("off")
    col_labels = ["Model","Accuracy (%)","Acc vs FP32","Size (MB)","Latency (ms)","ECE"]
    table_data = []
    for row in rows:
        table_data.append([
            row["Model"],
            f"{row['Accuracy (%)']:.2f}",
            f"{row['Acc vs FP32']:+.2f}",
            f"{row['Size (MB)']:.4f}" if not np.isnan(row["Size (MB)"]) else "—",
            f"{row['Latency (ms)']:.3f}" if not np.isnan(row["Latency (ms)"]) else "—",
            f"{row['ECE']:.4f}" if not np.isnan(row["ECE"]) else "—",
        ])
    tbl = ax.table(cellText=table_data, colLabels=col_labels,
                   cellLoc="center", loc="center",
                   bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(11)
    for (r,c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2d3047"); cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f0f0")
        else:
            cell.set_facecolor("white")
        cell.set_edgecolor("#cccccc")
    ax.set_title("Summary Table — All Model Variants",
                 fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "11b_summary_table.png", bbox_inches="tight", dpi=130)
    plt.close()
    print("     → saved 11 dashboard + table")

# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  XAI ANALYSIS — Quantization Model Comparison")
    print("="*65 + "\n")

    # 0. Collect MLflow runs
    print("  [0] Collecting MLflow run data…")
    df   = collect_runs()
    best = pick_best(df)
    print(f"     Found {len(df)} runs. Best per category:")
    for k, v in best.items():
        print(f"       {k:15s} → {v['run_id'][:8]}…  acc={v['best_acc']:.4f}")

    # 1. Overview plot (from MLflow metrics only — no models needed)
    plot_mlflow_overview(df, best)

    # 2. Load data
    print("  [0b] Loading CIFAR-10 data…")
    val_loader, test_ds, raw_ds = get_loaders(val_size=2000)
    val_ds_norm = Subset(test_ds, list(range(2000)))

    # 3. Load/build models
    print("  [0c] Loading/building models…")
    fp32   = load_fp32()
    models = build_models(df, best, fp32)
    print(f"     Loaded: {list(models.keys())}")

    # 4. Run analyses
    plot_confusion_matrices(models, val_loader)
    plot_per_class_accuracy(models, val_loader)
    plot_lime(models, raw_ds, val_ds_norm, n_samples=5)
    plot_shap(models, val_ds_norm, n_bg=50, n_explain=5)
    plot_activations(models, val_loader)
    plot_weight_distributions(models)
    plot_saliency(models, val_ds_norm, n_images=5)
    ece_scores = plot_calibration(models, val_loader)
    plot_nsga(best, df)
    plot_summary_dashboard(models, val_loader, best, ece_scores)

    print("\n" + "="*65)
    print(f"  [OK] All graphs saved to: {OUT_DIR}")
    print("="*65)

if __name__ == "__main__":
    main()# ──────────────────────────────────────────────────────────────────
# Plot 5: SHAP
# ──────────────────────────────────────────────────────────────────
def plot_shap(models: dict, val_ds_norm, n_bg=50, n_explain=5):
    print("  [5/11] SHAP explanations...")
    try:
        import shap
    except ImportError:
        print("     SHAP not available, skipping."); return

    bg_imgs    = torch.stack([val_ds_norm[i][0] for i in range(n_bg)])
    exp_imgs   = torch.stack([val_ds_norm[i][0] for i in range(n_bg, n_bg+n_explain)])
    exp_labels = [val_ds_norm[i][1] for i in range(n_bg, n_bg+n_explain)]
    bg_np      = bg_imgs.numpy().reshape(n_bg, -1)

    shap_vals_all = {}
    for lbl, model in models.items():
        model.eval()
        # GradientExplainer works for FP32; for quantized use KernelExplainer (model-agnostic)
        try:
            e  = shap.GradientExplainer(model, bg_imgs)
            sv = e.shap_values(exp_imgs)   # list of n_classes arrays, each [N,C,H,W]
            shap_vals_all[lbl] = ("gradient", np.array(sv))
        except Exception:
            try:
                def _predict_flat(x_flat, _model=model):
                    x_t = torch.tensor(x_flat.reshape(-1, 3, 32, 32), dtype=torch.float32)
                    with torch.no_grad():
                        return F.softmax(_model(x_t), dim=1).numpy()
                ke    = shap.KernelExplainer(_predict_flat, shap.kmeans(bg_np, 10))
                exp_np = exp_imgs.numpy().reshape(n_explain, -1)
                sv_k   = ke.shap_values(exp_np, nsamples=100, silent=True)
                sv_arr = np.array(sv_k).reshape(NUM_CLASSES, n_explain, 3, 32, 32)
                shap_vals_all[lbl] = ("kernel", sv_arr)
            except Exception as ex2:
                print(f"     SHAP {lbl} failed: {ex2}")
                shap_vals_all[lbl] = None

    # 5a: Mean |SHAP| per model
    fig, ax = plt.subplots(figsize=(10, 5))
    model_names, mean_shap, shap_types = [], [], []
    for lbl in MODEL_ORDER:
        sv_data = shap_vals_all.get(lbl)
        if sv_data is None: continue
        method, arr = sv_data
        model_names.append(lbl)
        mean_shap.append(float(np.abs(arr).mean()))
        shap_types.append(method)
    if model_names:
        bars = ax.bar(model_names, mean_shap,
                      color=[PALETTE[l] for l in model_names], edgecolor="white")
        for b, v, mt in zip(bars, mean_shap, shap_types):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.00002,
                    f"{v:.5f}\n({mt})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("Mean |SHAP| per Model — Higher = More Explanatory Variance", fontweight="bold")
    ax.set_ylabel("Mean |SHAP value|"); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "05a_shap_magnitude.png", bbox_inches="tight")
    plt.close()

    # 5b: SHAP image maps
    cmap_shap = LinearSegmentedColormap.from_list("shap", ["#3250b4","white","#b43250"])
    fig, axes = plt.subplots(len(MODEL_ORDER), n_explain,
                             figsize=(n_explain*2.5, len(MODEL_ORDER)*2.4))
    fig.suptitle("SHAP Attribution Maps (Gradient or Kernel Explainer)", fontsize=13, fontweight="bold")

    for row_i, lbl in enumerate(MODEL_ORDER):
        sv_data = shap_vals_all.get(lbl)
        for col_i in range(n_explain):
            ax = axes[row_i][col_i]
            raw = val_ds_norm[n_bg+col_i][0]
            img_disp = _unnorm(raw)
            if sv_data is not None:
                _, arr = sv_data   # (n_classes, N, C, H, W)
                true_cls = min(exp_labels[col_i], arr.shape[0]-1)
                # Safe indexing regardless of array shape
                _a = arr[true_cls] if arr.ndim >= 2 else arr
                _s = _a[col_i] if _a.ndim >= 4 else _a  # (C,H,W) or already flat
                if _s.ndim == 3: hmap = _s.transpose(1,2,0).mean(-1)
                elif _s.ndim == 1: hmap = _s.reshape(3,32,32).transpose(1,2,0).mean(-1)
                else: hmap = np.zeros((32,32))
                vmax = np.abs(hmap).max() + 1e-10
                ax.imshow(img_disp, alpha=0.5)
                ax.imshow(hmap, cmap=cmap_shap, alpha=0.6,
                          vmin=-vmax, vmax=vmax, interpolation="bilinear")
            else:
                ax.imshow(img_disp)
            if col_i == 0:
                ax.set_ylabel(lbl, fontsize=8, fontweight="bold",
                              color=PALETTE.get(lbl,"black"), rotation=0, labelpad=55)
            if row_i == 0:
                ax.set_title(CIFAR10_CLASSES[exp_labels[col_i]], fontsize=9)
            ax.axis("off")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "05b_shap_maps.png", bbox_inches="tight", dpi=110)
    plt.close(); print("     -> saved 05a & 05b SHAP plots")



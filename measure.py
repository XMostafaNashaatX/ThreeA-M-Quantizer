"""Quick consistent measurement: FP32 vs PTQ vs QAT latency, run back-to-back."""
import copy, time, torch
from cifar10_utils import load_pretrained, get_cifar10_loaders
from genome import get_quantizable_layers
from fitness import _evaluate_accuracy, _measure_model_size_mb, _measure_latency_ms, ptq_quantize_model
from handoff import perform_handoff
from fitness import build_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx
from qat_trainer import QATTrainer

device = "cuda" if torch.cuda.is_available() else "cpu"
fp32_model = load_pretrained(device="cpu")
_, calib_loader, val_loader, qat_train_loader = get_cifar10_loaders(calib_size=500, val_size=2000)
layer_info = get_quantizable_layers(fp32_model)
chosen = [(8,'MovingAverageMinMax'),(8,'MovingAverageMinMax'),(4,'MinMax'),(8,'MinMax'),(8,'MovingAverageMinMax')]

# FP32
fp32_acc = _evaluate_accuracy(fp32_model, val_loader, device=device)
fp32_model.cpu()
fp32_size = _measure_model_size_mb(fp32_model)
fp32_lat = _measure_latency_ms(fp32_model, device="cpu", warmup_runs=10, timed_runs=50)

# PTQ
ptq_model = ptq_quantize_model(fp32_model, chosen, layer_info, calib_loader)
ptq_acc = _evaluate_accuracy(ptq_model, val_loader)
ptq_size = _measure_model_size_mb(ptq_model)
ptq_lat = _measure_latency_ms(ptq_model, device="cpu", warmup_runs=10, timed_runs=50)

# QAT (5 epochs to keep it fast)
ptq_copy = copy.deepcopy(fp32_model).cpu()
ptq_copy.eval()
qm = build_qconfig_mapping(chosen, layer_info)
ptq_prepared = prepare_fx(ptq_copy, qm, (torch.randn(1,3,32,32),))
ptq_prepared.eval()
with torch.no_grad():
    for imgs, _ in calib_loader:
        ptq_prepared(imgs.cpu())
from handoff import extract_ptq_params, prepare_qat_from_genome, seed_fakequant_params
ptq_params = extract_ptq_params(ptq_prepared)
qat_model = prepare_qat_from_genome(fp32_model, chosen, layer_info)
seed_fakequant_params(qat_model, ptq_params)
trainer = QATTrainer(qat_model, qat_train_loader, val_loader, epochs=10, lr=1e-4, device=device)
final_model = trainer.run()
qat_acc = _evaluate_accuracy(final_model, val_loader)
qat_size = _measure_model_size_mb(final_model)
qat_lat = _measure_latency_ms(final_model, device="cpu", warmup_runs=10, timed_runs=50)

print("\n" + "=" * 70)
print("  CONSISTENT BACK-TO-BACK MEASUREMENTS (50 timed runs each)")
print("=" * 70)
print(f"  {'':25s} {'FP32':>12s} {'PTQ-only':>12s} {'After QAT':>12s}")
print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
print(f"  {'Accuracy':<25s} {fp32_acc*100:>11.2f}% {ptq_acc*100:>11.2f}% {qat_acc*100:>11.2f}%")
print(f"  {'Size (MB)':<25s} {fp32_size:>12.4f} {ptq_size:>12.4f} {qat_size:>12.4f}")
print(f"  {'Latency (ms)':<25s} {fp32_lat:>12.4f} {ptq_lat:>12.4f} {qat_lat:>12.4f}")
print(f"  {'Size reduction':<25s} {'---':>12s} {(1-ptq_size/fp32_size)*100:>11.1f}% {(1-qat_size/fp32_size)*100:>11.1f}%")
print(f"  {'Latency reduction':<25s} {'---':>12s} {(1-ptq_lat/fp32_lat)*100:>11.1f}% {(1-qat_lat/fp32_lat)*100:>11.1f}%")

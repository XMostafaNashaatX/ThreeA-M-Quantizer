# 🧠 Neuroevolutionary PyTorch FX Quantization Pipeline

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![License](https://img.shields.io/badge/License-MIT-green)

A production-ready pipeline that leverages **Neuroevolution (NSGA-II)** to selectively dynamically map Neural Network quantization precisions across complex layers utilizing **PyTorch Native FX Graph Mode**.

By orchestrating Post-Training Quantization (PTQ) scaling logic directly into Quantization-Aware Training (QAT) fine-tuning processes, this repository circumvents catastrophic information loss associated with rigid integer bounds (like strict 4-bit enforcement). 

---

## 🚀 Key Features

* **Real Quantization:** Directly tracks footprint sizes and execution speeds on CPU devices—no simulated LUT tables.
* **PyTorch FX Graph Backend:** Extracts full semantic control without invoking brittle ONNX traces or ShapeInference errors.
* **NSGA-II Exploration (DEAP):** Multi-objective genetic algorithm intelligently balances *Validation Accuracy* against *Model Memory Size* and *Latency*.
* **Selective Mixed-Precision:** Automatically penalizes massive accuracy cascades by assigning delicate layers to `[8-bit]` and resilient layers to true `[4-bit]`.
* **PTQ Knowledge Seeding:** Bypasses "cold-start" QAT failures by intelligently forcing QAT `FakeQuantize` nodes to inherit calibrated `scales` and `zero_points`.
* **Complete MLflow Integration:** Automatically tracks Population Pareto-fronts, epoch learning curves, sizes, and inference drops natively for total experiment visibility.

---

## 📊 Pipeline Architecture

1. **Evolutionary Trajectory:**
   * **Initialization**: The Genotype biases heavily towards `4-bit` arrays (80%).
   * **Mutation/Crossover**: Constrained bounds ensure no more than *two `8-bit` layers* exist in a valid solution.
   * **Evaluation**: Pymoo's non-dominated sorting selects the strongest structural front.
2. **The "Handoff" Process**:
   * Evaluates the absolute "Best Compromise" genome.
   * Modifies PyTorch `QConfigMapping` explicitly to PTQ evaluate the structure.
   * Harvests `weight`/`activation` Observer scales.
   * Reconstructs a brand-new pristine QAT model seeded with the inherited PTQ scales to bootstrap network momentum.
3. **Validation Suite**: Evaluates the Handoff against plain 4-bit and 8-bit QAT/PTQ methodologies.

---

## 🛠 Prerequisites

* **OS:** Windows / Linux / macOS
* **Python:** `>= 3.9`
* **Hardware:** Native CPU `fbgemm` or `qnnpack` backends supported natively. GPU (`cuda`) supported for the pure QAT/FP32 training segments to aggressively speed up execution.

---

## ⚙️ Installation

To set up the repository natively on your workstation:

```bash
git clone https://github.com/YourUsername/neuroevolutionary-fx-quantization.git
cd neuroevolutionary-fx-quantization
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```


Once the pipeline concludes, a deterministic file `diagnostic_data.json` is exported. This guarantees your plots perfectly match the measured terminal output. 
To construct the images, run:
```bash
python gen_plots.py
```

To compile your formal LaTeX `walkthrough` using `pdflatex`:
```bash
pdflatex walkthrough.tex
```

---

## 📊 MLflow Experiment Tracking

To strictly track and prove that every run was measured securely, this pipeline automatically streams its execution metrics into a local MLflow repository.

Each time you run the pipeline, the following points are officially registered:
1.  **Configuration Context:** (Generations, Population Size, Evolved QAT Epochs) 
2.  **Phase 1 FP32 Baseline Data.**
3.  **Phase 4a Degraded PTQ Data.**
4.  **Phase 5 Recovered QAT Data.**
5.  **Artifact Exports:** The precise `.json` data used for plot rendering is saved permanently against the specific experiment.

To view your telemetry comparisons across multiple runs, boot up the MLflow tracking UI:
```bash
mlflow ui --backend-store-uri mlruns
```
*   Then open a browser to `http://127.0.0.1:5000` to visualize the pipeline metric logs.

---

## 🧠 Pipeline Explanation (Phase by Phase)

### Phase 1: Model & Data Loading
Loads the CIFAR-10 `Subset` environments. PyTorch restricts QAT pipelines heavily—our split strictly ensures Calibration data (PTQ observer scaling limits), Validation Data (Fitness evaluation), and Training data (QAT fine-tuning) remain completely distinct.

### Phase 1.5: FP32 Baseline Measurements
The benchmark standard. We measure standard inference metrics against standard double floating-point formats, logging accuracy and genuine serialized disk size.

### Phase 2: NSGA-II Evolutionary Search
Rather than blanket-quantizing the entire network, we deploy the PyTorch `QConfigMapping` infrastructure. The Genetic Algorithm constructs multi-objective "genomes", mutating layers between `2-bit`, `4-bit`, and `8-bit` precisions alongside combinations of observer engines (`MinMax`, `Histogram`, `MovingAverageMinMax`). 
The GA calculates "fitness" recursively by pushing *every single genome candidate* into a pure PTQ generation, heavily punishing latency and excessive memory sizes via Pareto Optimization matching. 

### Phase 3: Selection
Following generational non-dominated scaling, a compromise "Front 0" candidate is automatically selected closest to the "Ideal" zero-distance point.

### Phase 4: Extreme PTQ \& QAT Handoff
To prove the worth of our QAT module, we force aggressive parameters. Standard PyTorch PTQ will catastrophically clip weights falling across deep sub-8-bit resolutions. We log this precision crash, then meticulously **extract the exact failing scale and zero-point parameter bounds** from the observers and inject them cleanly into `FakeQuantize` nodes via our advanced STE handoff loop. 

### Phase 5: Enhanced Quantization-Aware Training
Over many epochs, we enforce gradient descent (via Straight-Through Estimation) while rigidly maintaining the 2-bit/4-bit scaling bins, actively shifting parameter distributions away from catastrophic truncation failure bounds and successfully rescuing performance.

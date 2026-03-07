# ThreeA-M-Quantizer 🧠⚙️

**A Multi-Objective Neuroevolutionary PyTorch FX Quantization Pipeline**

This repository contains a state-of-the-art machine learning compression system. It leverages a Genetic Algorithm (NSGA-II) to intelligently assign mixed-precision (INT4 / INT8) bit-widths to individual convolutional layers of a PyTorch Convolutional Neural Network (CNN).

The pipeline automatically negotiates the Pareto optimal trade-off between **Accuracy**, **Model Size (MB)**, and **Inference Latency (ms)** in a fully simulated hardware-aware search space.

---

## 🏗️ Architecture

The codebase has been refactored into a rigorous, modular "Pre-Production" standard to allow for easy extensibility:

```text
ThreeA-M-Quantizer/
│
├── src/                      # Core Library Modules
│   ├── evolution.py          # NSGA-II Genetic Algorithm & Pareto Selection
│   ├── fitness.py            # PTQ Evaluator (REAL Accuracy, Size & Latency Measurement)
│   ├── genome.py             # Layer Encoding & Observer Factory Matrix
│   ├── handoff.py            # Post-Training Quantization (PTQ) to QAT Handoff Engine
│   ├── qat_trainer.py        # Quantization-Aware Training (QAT) Fine-Tuning Loop
│   └── cifar10_utils.py      # Datasets, Loaders & SimpleCIFAR10Net Model
│
├── scripts/                  # Executable Pipelines
│   ├── run_experiments.py    # Main 5-Experiment Suite Orchestrator
│   └── gen_plots.py          # Telemetry Visualization Generator
│
├── reports/                  # Generated Documentation & Metrics
│   ├── Implementation_and_Testing_Progress_Report_1.pdf  # Final Grading Report
│   ├── walkthrough.pdf                                   # Step-by-step pipeline execution
│   └── contextforai/                                     # Assorted LaTeX and context files
│
├── models/                   # Neural Network Weights
│   └── cifar10_cnn.pt        # Baseline FP32 Pre-Trained Weights
│
├── mlruns/                   # Local MLflow Database (Deprecated, moving to DagsHub)
├── requirements.txt          # Python Package Dependencies
└── README.md                 # You are here
```

---

## 🚀 The Pipeline Lifecycle

When executing the primary experiment suite, the architecture traverses **6 major phases**:

1. **FP32 Baseline Extraction**: Evaluates the native PyTorch model for uncompressed Accuracy, Size, and CPU Latency.
2. **Genome Encoding**: Parses the CNN graph and assigns a variable bit-width (4-bit or 8-bit) and calibration technique (MinMax or Histogram) to every quantizable convolution.
3. **NSGA-II Search (PTQ)**: Computes the true hardware metrics for 50+ unique model configurations, identifying the Pareto Front that maximizes compression while minimizing accuracy loss.
4. **The PTQ $\to$ QAT Handoff**: Extracts the empirical `scale` and `zero_point` integers from the winning PTQ configuration's observers and seeds them perfectly into the QAT FakeQuantize nodes.
5. **Generational QAT Recovery**: Actively retrains the CNN with the hard-locked integer constraints (using the Straight-Through Estimator) over 10 epochs.
6. **MLflow Synchronization**: Syncs all JSON telemetry, parameters, and generated models up to the cloud via DagsHub integration.

---

## 💻 Installation & Usage

### 1. Requirements

Ensure you have Python 3.9+ installed.

```bash
git clone https://github.com/XMostafaNashaatX/ThreeA-M-Quantizer.git
cd ThreeA-M-Quantizer
pip install -r requirements.txt
```

### 2. DagsHub Authentication

This project uses DagsHub for remote telemetry tracking. You will be prompted for your username and password the first time you execute the pipeline. 

Your runs will be visible here:
[https://dagshub.com/XMostafaNashaatX/ThreeA-M-Quantizer.mlflow](https://dagshub.com/XMostafaNashaatX/ThreeA-M-Quantizer.mlflow)

### 3. Executing the Complete Suite

To trigger the `run_experiments.py` orchestrator (which fires off the FP32 baseline, the GA pipeline, and the individual PTQ/QAT 4-bit and 8-bit baselines):

```bash
python scripts/run_experiments.py --pop-size 10 --n-gen 5 --qat-epochs 10
```

### 4. Visualizing Results Locally

If you wish to re-generate the matplotlib `.png` charts from a completed `diagnostic_data.json` cache without opening the MLflow UI:

```bash
python scripts/gen_plots.py
```

---

## 🔒 Constraints & Hardware Enforcement

The NSGA-II fitness evaluator intentionally limits the search space to simulate constrained embedded environments. 

*   **Hard Cap**: A penalty function immediately drops genomes that try to assign more than **two** 8-bit execution layers.
*   **Hardware Profiling**: The evaluation engine forces `torch.backends.quantized.engine = 'fbgemm'` to guarantee valid integer math timings on standard x86 CPU hardware.

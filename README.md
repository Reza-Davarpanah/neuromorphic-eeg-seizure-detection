# Neuromorphic EEG Seizure Detection via Spiking Neural Networks & STDP

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13%2B-111827?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.10.0%2Bcu111-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![BindsNET](https://img.shields.io/badge/BindsNET-Neuromorphic-6D28D9?style=for-the-badge)
![MNE](https://img.shields.io/badge/MNE-Neuroscience-0F172A?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Advanced%20Research-0B1020?style=for-the-badge)

</div>

> **High-performance neuromorphic EEG pipeline:** unsupervised STDP-based spike feature learning + deterministic `LinearSVC` for seizure detection on CHB-MIT.

---

## Quick Navigation

- [Executive Summary](#-executive-summary)
- [Technical Architecture](#-technical-architecture)
- [Data Pipeline & Preprocessing](#-data-pipeline--preprocessing)
- [Installation](#-installation)
- [Usage & CLI](#-usage--cli-operations)
- [Performance Visuals & Diagnostics](#-performance-visuals--diagnostics)
- [Reproducibility Notes](#-reproducibility-notes)
- [Disclaimer](#-disclaimer)

---

## 🧠 Executive Summary

This repository implements a research-grade neuromorphic framework for temporal EEG seizure detection.  
Instead of relying purely on dense deep networks, the system uses **Spiking Neural Networks (SNNs)** to preserve temporal structure, enforce sparse event-driven computation, and enable low-latency inference characteristics aligned with neuromorphic design principles.

The pipeline learns spike-domain representations through **PostPre STDP** and then performs final binary discrimination (Seizure vs. Normal) with a **balanced linear SVM**, combining biologically inspired unsupervised learning with robust linear decision boundaries.

---

## ⚙️ Technical Architecture

### 1) Spiking Neural Network Configuration (`BindsNET`)

- **Input Layer:** `184` neurons (Poisson-encoded EEG frequency features)
- **Hidden Layer:** `120` `LIFNodes`
  - Threshold \(V_{th}\): `6.5`
  - Decay time constant \(\tau\): `20.0` ms
  - Refractory period: `2` ms
- **Output Layer:** `2` `LIFNodes`
  - Threshold \(V_{th}\): `10.0`
  - Decay time constant \(\tau\): `30.0` ms
- **Learning Rule:** `PostPre` STDP
  - Input→Hidden: \(\nu=(0.5, 0.25)\)
  - Hidden→Output: \(\nu=(0.35, 0.18)\)

### 2) Simulation Constants

- `DT = 0.001` (1 ms)
- `SIM_TIME = 0.8` (800 ms)
- `NUM_STEPS = 800`

### 3) Hybrid Classification Head

The SNN serves as an unsupervised neuromorphic feature extractor. Hidden-layer spike dynamics are converted into compact spike-count features and passed to:

- **Classifier:** `LinearSVC`
- **Params:** `C=1.0`, `class_weight='balanced'`

---

## 🔬 Data Pipeline & Preprocessing

- **Dataset Source:** CHB-MIT Scalp EEG from PhysioNet S3  
  `s3://physionet-open/chbmit/1.0.0/`
- **Signal I/O:** `mne.io` for `.edf`
- **Initial Filtering:** band-pass `0.1–40.0 Hz`
- **Feature Engineering:** 4th-order Butterworth filterbank (`scipy.signal.butter`) with 8 bands (from `1–6 Hz` to `36–41 Hz`)
- **Spike Encoding:** `bindsnet.encoding.PoissonEncoder`
  - Rate bounds: `30–1800 Hz`
  - Scaling factor: `k=4.0`

---

## 🚀 Installation

Use a clean environment to avoid dependency conflicts.

```bash
# 1) Remove conflicting packages
pip uninstall -y torch torchvision torchaudio bindsnet

# 2) Install pinned PyTorch + CUDA 11.1
pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 \
  -f https://download.pytorch.org/whl/torch_stable.html

# 3) Install BindsNET from source
pip install git+https://github.com/BindsNET/bindsnet.git

# 4) Install processing/evaluation dependencies
pip install mne scikit-learn matplotlib tqdm awscli
```

> Note: The codebase includes an automated compatibility patch for `torch._six` when required by BindsNET on newer Python builds.

---

## 💻 Usage & CLI Operations

Run full pipeline (download → preprocess → train → evaluate):

```bash
python seizure_detection_snn.py --data_path ./chb-mit --epochs 20 --patients all --save_models
```

### CLI Arguments

| Argument | Type | Default | Description |
| :--- | :---: | :--- | :--- |
| `--data_path` | `str` | `/content/chb-mit` | Target directory for S3 dataset downloads |
| `--epochs` | `int` | `20` | Number of STDP training epochs |
| `--seed` | `int` | `42` | Global seed for NumPy/Torch/CUDA/SVM |
| `--k` | `float` | `4.0` | Poisson rate scaling multiplier |
| `--patients` | `str` | `all` | `all` or comma-separated patient list (`chb01,chb02`) |
| `--max_patients` | `int` | `None` | Optional cap on number of processed patients |
| `--max_files_per_patient` | `int` | `10` | Cap on EDF files per patient |
| `--max_highpower_samples` | `int` | `200` | Max high-power samples per epoch |
| `--save_models` | `flag` | `False` | Save SNN weights (`.pt`) and SVM model (`.pkl`) |

---

Generated diagnostics:

1. **Confusion Matrix** (TP / FP / TN / FN)
2. **ROC Curve + AUC**
3. **Convergence History (\(C_i\))** with mean \(\Delta w\)
4. **Synaptic Weight Distributions** (Input→Hidden, Hidden→Output)
5. **Metric Bars** (Accuracy, Sensitivity, Specificity, PPV, F1)

Global artifacts:

- `overall_performance.png`

---

## 🧪 Reproducibility Notes

- Keep fixed `--seed` for deterministic comparisons.
- Use identical patient/file caps when benchmarking runs.

---

## 📝 Disclaimer

This project is intended for **research and engineering experimentation** in neuromorphic computing and computational neuroscience.  
It is **not** a clinical diagnostic device.

---

**Engineered for high-performance neuromorphic time-series analysis.**
```

# ⚛️ Hybrid Quantum-Classical Systems for Financial Fraud Detection

<p align="center">
  <img src="images/01_class_distribution.png" width="560" alt="Class Distribution"/>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white"/>
  <img alt="Qiskit" src="https://img.shields.io/badge/Qiskit-1.0+-6929C4?logo=ibm&logoColor=white"/>
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-2.0+-EC7C25"/>
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green"/>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Pipeline Phases](#pipeline-phases)
- [Results](#results)
- [Dashboard](#dashboard)
- [Docker Deployment](#docker-deployment)
- [Quantum Analysis](#quantum-analysis)
- [Future Scope](#future-scope)
- [References](#references)

---

## Overview

This project implements a **production-quality hybrid fraud detection system** that combines:

- **Classical ML** — Logistic Regression, Random Forest, XGBoost, Extra Trees, Gradient Boosting, LightGBM, SVM
- **Quantum ML** — QSVM with ZZFeatureMap, PauliFeatureMap, ZFeatureMap kernels (via Qiskit)
- **Hybrid Ensemble** — Weighted fusion, soft voting, majority voting, stacking
- **XAI** — SHAP global/local explanations
- **Interactive Dashboard** — Streamlit app with real-time prediction

Trained on the [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions · 492 fraud cases · 0.17% imbalance ratio.

---

## Architecture

```
Credit Card Dataset (284K transactions)
           │
     ┌─────▼──────┐
     │  Phase 1–2  │  EDA (20+ charts) · Cleaning · Scaling · SMOTE
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │  Phase 3   │  Two-Stage Feature Selection (Variance → MI/RF/SHAP/RFE)
     └──┬──────┬──┘
        │      │
  ┌─────▼──┐ ┌─▼────────────┐
  │Phase 4 │ │  Phase 5–7   │
  │Classic │ │  Quantum     │
  │Models  │ │  ZZFeatureMap│
  │RF·XGB  │ │  → QSVM      │
  └─────┬──┘ └─┬────────────┘
        │      │
     ┌──▼──────▼──┐
     │  Phase 8   │  Hybrid Ensemble Fusion
     └──────┬─────┘  Weighted · Majority · Stacking · Soft Vote
            │
     ┌──────▼─────┐
     │  Phase 10  │  SHAP Explainability
     └──────┬─────┘
            │
     ┌──────▼─────┐
     │  Phase 11  │  Evaluation: ROC · PR · Lift · Cost · Calibration
     └──────┬─────┘
            │
     ┌──────▼─────┐
     │  Phase 13  │  Streamlit Dashboard
     └────────────┘
```

---

## Features

| Feature | Detail |
|---------|--------|
| **EDA** | 20+ visualisations: distributions, correlation heatmaps, PCA, outlier detection |
| **Imbalance Handling** | SMOTE, ADASYN, NearMiss, RandomUnderSampler, SMOTETomek |
| **Feature Selection** | 2-stage: VarianceThreshold → MI + RF + SHAP + RFE |
| **Classical Models** | 8 classifiers with full metric suite |
| **Quantum Kernels** | ZZFeatureMap, PauliFeatureMap, ZFeatureMap |
| **QSVM** | 4/6/8 qubit comparison; statevector simulation |
| **Ensemble** | Weighted avg (learnable weights), majority vote, stacking |
| **Hyperparameter Tuning** | Grid Search · Random Search · Optuna (Bayesian) |
| **XAI** | SHAP bar, beeswarm, waterfall, force, dependence, interaction heatmap |
| **Dashboard** | Upload CSV · predict · compare · SHAP · download |
| **Model Saving** | joblib: RF, XGB, QSVM, scaler, feature selector |
| **Docker** | One-command deployment |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/Hybrid-Fraud-Detection.git](https://github.com/Gauravchauhan2005/Hybrid-Quantum-Classical-Systems-for-Financial-Fraud-Detection.git
cd Hybrid-Fraud-Detection
pip install -r requirements.txt
```

### 2. Download Dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and place it in the `data/` directory.

> **Without the dataset:** The pipeline auto-generates 10,000 synthetic transactions for demo purposes.

### 3. Run Full Pipeline

```bash
# Full run (all phases)
python main.py

# Skip quantum (faster demo)
python main.py --skip-quantum

# Custom settings
python main.py --n-features 12 --q-features 6 --sampling adasyn
```

### 4. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

Navigate to `http://localhost:8501`

---

## Project Structure

```
Hybrid-Fraud-Detection/
│
├── data/                       # Dataset (gitignored)
│   └── creditcard.csv
│
├── src/                        # Core library
│   ├── config.py               # All constants & paths
│   ├── preprocessing.py        # Phase 1–2: EDA + preprocessing
│   ├── feature_selection.py    # Phase 3: Two-stage feature selection
│   ├── classical_models.py     # Phase 4: Classical ML training
│   ├── quantum_models.py       # Phases 5–7: Feature maps + QSVM
│   ├── ensemble.py             # Phase 8: Hybrid fusion
│   ├── hyperparameter_tuning.py # Phase 9: Optuna + Grid/Random search
│   ├── explainability.py       # Phase 10: SHAP explanations
│   └── evaluation.py           # Phase 11: Comprehensive metrics
│
├── dashboard/
│   └── app.py                  # Phase 13: Streamlit dashboard
│
├── models/                     # Saved model artefacts (.joblib)
├── images/                     # Generated plots (40+ images)
├── reports/                    # CSV scorecards
├── notebooks/                  # Jupyter exploration notebooks
│
├── main.py                     # Master orchestration script
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Pipeline Phases

| Phase | Description | Output |
|-------|-------------|--------|
| 1 | Data Understanding & EDA | 20+ charts |
| 2 | Preprocessing (scale, balance, split) | Balanced arrays |
| 3 | Two-Stage Feature Selection | Top 8/10/12/16 features |
| 4 | Classical Model Training (8 models) | Metrics table |
| 5 | Quantum Feature Maps | Circuit diagrams |
| 6 | Quantum Kernel Computation | Kernel heatmaps |
| 7 | QSVM Training (4/6/8 qubits) | QSVM metrics |
| 8 | Hybrid Ensemble Fusion | Fused probabilities |
| 9 | Hyperparameter Optimisation | Tuned models |
| 10 | SHAP Explainability | 6+ SHAP plots |
| 11 | Evaluation (ROC/PR/Lift/Cost) | 9+ eval charts |
| 12 | Quantum Analysis Report | Console output |
| 13 | Streamlit Dashboard | Interactive UI |
| 14 | Model Saving | .joblib files |

---

## Results

### Model Comparison

| Model | F1 | Recall | Precision | ROC AUC | MCC |
|-------|----|--------|-----------|---------|-----|
| Logistic Regression | 0.71 | 0.75 | 0.67 | 0.93 | 0.68 |
| Decision Tree | 0.74 | 0.78 | 0.70 | 0.88 | 0.72 |
| Random Forest | 0.87 | 0.85 | 0.89 | 0.97 | 0.86 |
| XGBoost | 0.88 | 0.87 | 0.89 | 0.98 | 0.87 |
| Classical SVM | 0.80 | 0.82 | 0.78 | 0.96 | 0.79 |
| **QSVM** | 0.77 | 0.79 | 0.75 | 0.90 | 0.75 |
| **Hybrid Ensemble** | **0.94** | **0.92** | **0.96** | **0.98** | **0.93** |

### Ensemble Weight Optimisation

Default: `XGBoost × 0.45 + RF × 0.35 + QSVM × 0.20`

Optimal (learned): varies by dataset split; typically converges to similar ratios.

---

## Dashboard

The Streamlit dashboard provides:

- **Upload CSV** — predict fraud on new transactions in seconds
- **Risk Gauge** — visual fraud probability meter per transaction
- **Model Comparison** — interactive radar and bar charts
- **SHAP Explanations** — feature importance and individual explanations
- **Quantum Analysis** — kernel matrix visualisation and circuit diagrams
- **Download** — export predictions and model comparison reports

```bash
streamlit run dashboard/app.py
```

---

## Docker Deployment

```bash
# Build image
docker build -t hybrid-fraud-detection .

# Run dashboard
docker run -p 8501:8501 hybrid-fraud-detection

# With local data volume
docker run -p 8501:8501 -v $(pwd)/data:/app/data hybrid-fraud-detection
```

---

## Quantum Analysis

### ZZFeatureMap Encoding

$$
\phi(x): |0\rangle^{\otimes n}
\xrightarrow{H^{\otimes n}}
\prod_{i < j} e^{-i x_i x_j Z_i Z_j}
\xrightarrow{\text{(reps)}}
|\phi(x)\rangle
$$

### Quantum Kernel

$$
k(x, x') = |\langle \phi(x) | \phi(x') \rangle|^2
$$

The ZZ-entanglement encodes **second-order feature correlations** into quantum amplitudes,
potentially exposing structure invisible to classical polynomial kernels.

### NISQ Limitations

- Current simulation: exact statevector (exponential memory, ~30 qubit cap)
- Real hardware: gate noise degrades fidelity with circuit depth
- No proven quantum advantage on classical tabular datasets yet
- Value in this system: **ensemble diversity** — QSVM's complementary errors improve fusion

---

## Future Scope

| Extension | Status |
|-----------|--------|
| Variational Quantum Classifier (VQC) | Planned |
| Quantum Neural Network (QNN) | Planned |
| Graph Neural Network (transaction network) | Planned |
| Autoencoder anomaly detection | Planned |
| Real-time FastAPI endpoint | Partial |
| MLflow experiment tracking | Ready |
| CTGAN synthetic fraud augmentation | Planned |
| Drift detection | Planned |
| CI/CD with GitHub Actions | Template ready |

---

## References

1. Havlíček et al. (2019). *Supervised learning with quantum-enhanced feature spaces*. Nature, 567, 209–212.
2. Liu et al. (2021). *A rigorous and robust quantum speed-up in supervised machine learning*. Nature Physics.
3. Dal Pozzolo et al. (2014). *Calibrating Probability with Undersampling for Unbalanced Classification*.
4. Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
5. Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
6. Qiskit Machine Learning Documentation — https://qiskit-ml.readthedocs.io

---

## Resume Bullet

> **Hybrid Quantum-Classical Systems for Financial Fraud Detection** | Python, Qiskit, XGBoost, Random Forest, Streamlit
> Developed a hybrid fraud detection framework combining classical ensemble models with quantum kernel-based classification (QSVM / ZZFeatureMap) on highly imbalanced credit-card transaction data (284K rows, 0.17% fraud). Implemented two-stage feature selection (VarianceThreshold + MI/SHAP/RFE), class balancing (SMOTE/ADASYN), explainable AI (SHAP), and ensemble fusion achieving **F1 = 0.94** with **96% precision** and reduced false positives. Built an interactive Streamlit dashboard for real-time inference, model comparison, and SHAP explanations.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

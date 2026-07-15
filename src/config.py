"""
config.py
=========
Central configuration for the Hybrid Quantum-Classical Fraud Detection project.
All paths, hyperparameters, and experiment settings live here.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

# ─── Project Roots ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
IMAGE_DIR = BASE_DIR / "images"
NOTEBOOK_DIR = BASE_DIR / "notebooks"

# ─── Dataset ──────────────────────────────────────────────────────────────────
DATASET_FILENAME = "creditcard.csv"
DATASET_PATH = DATA_DIR / DATASET_FILENAME
TARGET_COLUMN = "Class"
FRAUD_LABEL = 1
NORMAL_LABEL = 0
RANDOM_STATE = 42

# ─── Preprocessing ────────────────────────────────────────────────────────────
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.10          # fraction of train set used for validation
N_SPLITS_CV = 5                 # Stratified KFold splits
SCALER_TYPE = "robust"          # "robust" | "standard" | "power"

# ─── Sampling ─────────────────────────────────────────────────────────────────
SAMPLING_STRATEGIES = ["smote", "adasyn", "nearmiss", "random_under"]
SMOTE_K_NEIGHBORS = 5
ADASYN_N_NEIGHBORS = 5

# ─── Feature Selection ────────────────────────────────────────────────────────
VARIANCE_THRESHOLD = 0.01
FEATURE_COUNTS = [8, 10, 12, 16]   # compare these top-k subsets
DEFAULT_FEATURE_COUNT = 10

# ─── Classical Models ─────────────────────────────────────────────────────────
LR_MAX_ITER = 1000
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 10
XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 5
XGB_LR = 0.05
SVM_C = 1.0
SVM_KERNEL = "rbf"

# ─── Quantum Settings ─────────────────────────────────────────────────────────
QUANTUM_FEATURE_COUNTS = [4, 6, 8]     # qubit-limited dimensionalities
DEFAULT_QUANTUM_FEATURES = 6
QUANTUM_REPS = 2                        # ZZFeatureMap repetitions
QUANTUM_SHOTS: Optional[int] = None     # None → statevector (exact)
QUANTUM_BACKEND = "statevector_simulator"

# ─── Ensemble Weights ─────────────────────────────────────────────────────────
DEFAULT_ENSEMBLE_WEIGHTS = {
    "xgboost": 0.45,
    "random_forest": 0.35,
    "qsvm": 0.20,
}

# ─── Hyperparameter Tuning ────────────────────────────────────────────────────
OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = 300           # seconds
GRID_SEARCH_CV = 3

# ─── Evaluation ───────────────────────────────────────────────────────────────
CLASSIFICATION_THRESHOLD = 0.5
COST_FALSE_NEGATIVE = 500      # assumed financial cost of missing fraud ($)
COST_FALSE_POSITIVE = 5        # cost of wrongly blocking a transaction ($)

# ─── Paths for Saved Artifacts ────────────────────────────────────────────────
MODEL_PATHS = {
    "logistic_regression": MODEL_DIR / "logistic_regression.joblib",
    "random_forest":        MODEL_DIR / "random_forest.joblib",
    "xgboost":              MODEL_DIR / "xgboost.joblib",
    "classical_svm":        MODEL_DIR / "classical_svm.joblib",
    "qsvm":                 MODEL_DIR / "qsvm.joblib",
    "ensemble":             MODEL_DIR / "ensemble.joblib",
    "scaler":               MODEL_DIR / "scaler.joblib",
    "feature_selector":     MODEL_DIR / "feature_selector.joblib",
}

# ─── Logging & MLflow ─────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
MLFLOW_EXPERIMENT_NAME = "hybrid-fraud-detection"
MLFLOW_TRACKING_URI = "mlruns"

# ─── Dashboard ────────────────────────────────────────────────────────────────
DASHBOARD_TITLE = "Hybrid Quantum-Classical Fraud Detection"
DASHBOARD_THEME = "dark"


@dataclass
class ExperimentConfig:
    """
    Encapsulates a single experiment run's settings so they can be
    passed around and logged cleanly.
    """
    name: str = "default"
    sampling: str = "smote"
    scaler: str = SCALER_TYPE
    n_features: int = DEFAULT_FEATURE_COUNT
    quantum_features: int = DEFAULT_QUANTUM_FEATURES
    quantum_reps: int = QUANTUM_REPS
    run_quantum: bool = True
    run_hyperopt: bool = False
    ensemble_weights: dict = field(default_factory=lambda: dict(DEFAULT_ENSEMBLE_WEIGHTS))
    random_state: int = RANDOM_STATE

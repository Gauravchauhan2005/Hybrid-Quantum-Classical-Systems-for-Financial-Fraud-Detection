"""
classical_models.py
===================
Phase 4 — Classical Model Training & Evaluation

KEY FIX: When training on SMOTE-balanced data (50/50), do NOT use
class_weight='balanced' or scale_pos_weight — these are for imbalanced
data and will cause the model to be over-calibrated toward fraud,
destroying precision and F1.

Classical SVM is subsampled to max 20K rows to avoid hour-long runtimes.
"""

import time
import warnings
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, confusion_matrix,
    roc_curve, precision_recall_curve,
)
import xgboost as xgb

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RANDOM_STATE, LR_MAX_ITER,
    RF_N_ESTIMATORS, RF_MAX_DEPTH,
    XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LR,
    SVM_C, SVM_KERNEL,
    IMAGE_DIR, MODEL_DIR, CLASSIFICATION_THRESHOLD,
)

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PALETTE  = {
    "lr": "#7F77DD", "dt": "#AFA9EC", "rf": "#1D9E75",
    "et": "#5DCAA5", "gb": "#D85A30", "xgb": "#EF9F27",
    "lgb": "#E87BA4", "svm": "#888780",
}

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,
})

# Max rows for Classical SVM — anything above ~20K takes many minutes
_SVM_MAX_TRAIN = 20_000


class ClassicalModelSuite:
    """
    Factory + trainer for all classical models.

    IMPORTANT — class_weight / scale_pos_weight policy
    ---------------------------------------------------
    When X_train is already SMOTE-balanced (50/50), do NOT set
    class_weight='balanced' or scale_pos_weight. Those hyperparameters
    are designed for imbalanced raw data; applying them on top of SMOTE
    causes extreme over-prediction of fraud, collapsing precision.

    If you train on raw (imbalanced) data, pass balanced=True to
    build_models() and the weights will be re-enabled.
    """

    def __init__(
        self,
        random_state: int = RANDOM_STATE,
        threshold: float  = CLASSIFICATION_THRESHOLD,
        data_is_balanced: bool = True,   # True = SMOTE'd; False = raw imbalanced
    ) -> None:
        self.random_state      = random_state
        self.threshold         = threshold
        self.data_is_balanced  = data_is_balanced
        self.models:           Dict = self._build_models()
        self.trained_models:   Dict = {}
        self.results_:         Optional[pd.DataFrame] = None
        self._raw_results:     List[Dict] = []

    # ── Model factory ─────────────────────────────────────────────────────────
    def _build_models(self) -> Dict:
        # Only use class_weight / scale_pos_weight if data is NOT pre-balanced
        cw  = "balanced" if not self.data_is_balanced else None
        spw = 57         if not self.data_is_balanced else 1

        models: Dict = {
            "Logistic Regression": LogisticRegression(
                max_iter=LR_MAX_ITER,
                class_weight=cw,
                C=0.1,                     # stronger regularisation helps on fraud
                solver="saga",
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=10,
                class_weight=cw,
                random_state=self.random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=RF_N_ESTIMATORS,
                max_depth=RF_MAX_DEPTH,
                min_samples_leaf=2,
                class_weight=cw,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=RF_N_ESTIMATORS,
                max_depth=RF_MAX_DEPTH,
                min_samples_leaf=2,
                class_weight=cw,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                random_state=self.random_state,
            ),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=XGB_N_ESTIMATORS,
                max_depth=XGB_MAX_DEPTH,
                learning_rate=XGB_LR,
                subsample=0.8,
                colsample_bytree=0.8,
                # scale_pos_weight only when NOT pre-balanced
                scale_pos_weight=spw,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0,
            ),
            # SVM: subsampled in train_all() — do not use class_weight here
            # when balanced, otherwise it still over-fires.
            "Classical SVM": SVC(
                C=SVM_C,
                kernel=SVM_KERNEL,
                probability=True,
                class_weight=cw,
                random_state=self.random_state,
                cache_size=500,
            ),
        }

        if HAS_LGB:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                class_weight=cw,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1,
            )
        return models

    # ── Single-model evaluation ───────────────────────────────────────────────
    def _evaluate(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        predict_time: float,
    ) -> Dict:
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= self.threshold).astype(int)

        fpr,  tpr,  _  = roc_curve(y_test, y_prob)
        prec, rec,  _  = precision_recall_curve(y_test, y_prob)

        return {
            "Accuracy":         round(accuracy_score(y_test, y_pred), 4),
            "Precision":        round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":           round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1":               round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC AUC":          round(roc_auc_score(y_test, y_prob), 4),
            "PR AUC":           round(average_precision_score(y_test, y_prob), 4),
            "MCC":              round(matthews_corrcoef(y_test, y_pred), 4),
            "Confusion Matrix": confusion_matrix(y_test, y_pred),
            "Predict Time (s)": round(predict_time, 3),
            "_fpr": fpr, "_tpr": tpr,
            "_prec": prec, "_rec": rec,
            "_y_prob": y_prob,
        }

    # ── Train all ─────────────────────────────────────────────────────────────
    def train_all(
        self,
        X_train:  np.ndarray,
        y_train:  np.ndarray,
        X_test:   np.ndarray,
        y_test:   np.ndarray,
        skip:     Optional[List[str]] = None,
    ) -> pd.DataFrame:
        skip = skip or []
        rows = []

        for name, model in self.models.items():
            if name in skip:
                continue
            print(f"\n[ClassicalModels] Training: {name} …")

            # ── SVM subsample ───────────────────────────────────────────────
            if name == "Classical SVM" and len(X_train) > _SVM_MAX_TRAIN:
                rng  = np.random.RandomState(self.random_state)
                # Stratified subsample so fraud is represented
                idx0 = np.where(y_train == 0)[0]
                idx1 = np.where(y_train == 1)[0]
                n1   = min(len(idx1), _SVM_MAX_TRAIN // 2)
                n0   = min(len(idx0), _SVM_MAX_TRAIN - n1)
                idx  = np.concatenate([
                    rng.choice(idx0, n0, replace=False),
                    rng.choice(idx1, n1, replace=False),
                ])
                rng.shuffle(idx)
                X_fit, y_fit = X_train[idx], y_train[idx]
                print(f"  (SVM subsampled to {len(idx):,} rows — "
                      f"fraud: {y_fit.sum():,})")
            else:
                X_fit, y_fit = X_train, y_train

            t0 = time.time()
            try:
                model.fit(X_fit, y_fit)
                train_time = time.time() - t0

                t1      = time.time()
                metrics = self._evaluate(model, X_test, y_test, time.time() - t1)
                metrics["Train Time (s)"] = round(train_time, 3)
                metrics["Model"]          = name

                self.trained_models[name] = model
                rows.append(metrics)

                print(f"  ✓ F1={metrics['F1']:.4f}  "
                      f"Precision={metrics['Precision']:.4f}  "
                      f"Recall={metrics['Recall']:.4f}  "
                      f"ROC-AUC={metrics['ROC AUC']:.4f}  "
                      f"Train={train_time:.1f}s")

            except Exception as exc:
                print(f"  [Warning] {name} failed: {exc}")

        cols = ["Model", "Accuracy", "Precision", "Recall", "F1",
                "ROC AUC", "PR AUC", "MCC", "Train Time (s)", "Predict Time (s)"]
        display_rows = [{k: r[k] for k in cols if k in r} for r in rows]
        self.results_     = pd.DataFrame(display_rows)
        self._raw_results = rows
        return self.results_

    # ── Plots ─────────────────────────────────────────────────────────────────
    def plot_comparison(self, save: bool = True) -> None:
        assert self.results_ is not None, "Call train_all() first."
        df      = self.results_.sort_values("F1", ascending=False)
        metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "MCC"]
        colors  = list(PALETTE.values())

        fig, axes = plt.subplots(2, 4, figsize=(20, 9))
        axes = axes.ravel()
        for i, metric in enumerate(metrics):
            ax = axes[i]
            ax.barh(df["Model"], df[metric],
                    color=colors[:len(df)], edgecolor="#111", alpha=0.85)
            ax.set_xlabel(metric)
            ax.set_title(metric, fontsize=11)
            ax.set_xlim(0, 1)
            ax.grid(axis="x")
        axes[-1].set_visible(False)
        plt.suptitle("Classical Model Comparison", fontsize=15, y=1.02)
        plt.tight_layout()
        self._save(fig, "models_01_comparison.png", save)

    def plot_roc_curves(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 7))
        colors  = list(PALETTE.values())
        for i, r in enumerate(self._raw_results):
            ax.plot(r["_fpr"], r["_tpr"], lw=2, color=colors[i % len(colors)],
                    label=f"{r['Model']} (AUC={r['ROC AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "w--", lw=0.8, label="Random")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — All Classical Models", fontsize=13)
        ax.legend(fontsize=9, loc="lower right"); ax.grid(True)
        self._save(fig, "models_02_roc_curves.png", save)

    def plot_pr_curves(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 7))
        colors  = list(PALETTE.values())
        for i, r in enumerate(self._raw_results):
            ax.plot(r["_rec"], r["_prec"], lw=2, color=colors[i % len(colors)],
                    label=f"{r['Model']} (PR-AUC={r['PR AUC']:.3f})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves", fontsize=13)
        ax.legend(fontsize=9); ax.grid(True)
        self._save(fig, "models_03_pr_curves.png", save)

    def plot_confusion_matrices(self, save: bool = True) -> None:
        n     = len(self._raw_results)
        ncols = 4
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
        axes = axes.ravel()
        for i, r in enumerate(self._raw_results):
            sns.heatmap(r["Confusion Matrix"], annot=True, fmt="d", ax=axes[i],
                        cmap="magma", cbar=False,
                        xticklabels=["Normal", "Fraud"],
                        yticklabels=["Normal", "Fraud"])
            axes[i].set_title(r["Model"], fontsize=10)
            axes[i].set_xlabel("Predicted"); axes[i].set_ylabel("Actual")
        for j in range(n, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle("Confusion Matrices", fontsize=14, y=1.01)
        plt.tight_layout()
        self._save(fig, "models_04_confusion_matrices.png", save)

    def plot_timing(self, save: bool = True) -> None:
        df = self.results_.sort_values("Train Time (s)", ascending=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, col, color in [(axes[0], "Train Time (s)", "#7F77DD"),
                                (axes[1], "Predict Time (s)", "#1D9E75")]:
            ax.barh(df["Model"], df[col], color=color, edgecolor="#111", alpha=0.85)
            ax.set_xlabel(col); ax.set_title(col, fontsize=12); ax.grid(axis="x")
        plt.suptitle("Model Training & Prediction Times", fontsize=13)
        plt.tight_layout()
        self._save(fig, "models_05_timing.png", save)

    # ── Persistence ───────────────────────────────────────────────────────────
    def save_model(self, name: str, path: Optional[Path] = None) -> Path:
        safe = name.lower().replace(" ", "_")
        path = path or (MODEL_DIR / f"{safe}.joblib")
        joblib.dump(self.trained_models[name], path)
        print(f"[ClassicalModels] Saved {name} → {path}")
        return path

    def save_all(self) -> Dict[str, Path]:
        return {n: self.save_model(n) for n in self.trained_models}

    def get_best_model(self, metric: str = "F1"):
        assert self.results_ is not None
        best = self.results_.sort_values(metric, ascending=False).iloc[0]["Model"]
        return best, self.trained_models[best]

    def get_probabilities(self, name: str, X: np.ndarray) -> np.ndarray:
        return self.trained_models[name].predict_proba(X)[:, 1]

    @staticmethod
    def _save(fig: plt.Figure, filename: str, save: bool) -> None:
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

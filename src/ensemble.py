"""
ensemble.py
===========
Phase 8 — Hybrid Ensemble Fusion

Combines predictions from:
  • Random Forest
  • XGBoost
  • Quantum SVM

Fusion strategies:
  • Weighted Average (soft vote with learned weights)
  • Majority Voting (hard vote)
  • Stacking (meta-learner)
  • Soft Voting (sklearn VotingClassifier-style)

Usage
-----
    from src.ensemble import HybridEnsemble
    ens = HybridEnsemble()
    ens.set_probabilities(rf_probs, xgb_probs, qsvm_probs)
    y_pred, y_prob = ens.predict(strategy="weighted", threshold=0.5)
    ens.optimise_weights(y_test)
"""

import warnings
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import joblib
from scipy.optimize import minimize

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, roc_auc_score, recall_score, precision_score,
    accuracy_score, matthews_corrcoef, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score,
)

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import DEFAULT_ENSEMBLE_WEIGHTS, IMAGE_DIR, MODEL_DIR, RANDOM_STATE

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PALETTE = {"rf": "#1D9E75", "xgb": "#EF9F27", "qsvm": "#7F77DD",
           "hybrid": "#D85A30", "stacking": "#E87BA4"}

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444", "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA", "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA", "grid.color": "#333", "grid.alpha": 0.4,
})


class HybridEnsemble:
    """
    Flexible hybrid ensemble that fuses classical and quantum probability outputs.

    Attributes
    ----------
    weights_ : dict
        Current mixing weights for weighted-average fusion.
    optimal_weights_ : dict
        Weights found by weight optimisation.
    meta_learner_ : LogisticRegression
        Stacking meta-learner (fitted during train_stacking()).
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.weights_ = weights or dict(DEFAULT_ENSEMBLE_WEIGHTS)
        self.random_state = random_state

        self._rf_probs: Optional[np.ndarray] = None
        self._xgb_probs: Optional[np.ndarray] = None
        self._qsvm_probs: Optional[np.ndarray] = None

        self.optimal_weights_: Optional[Dict[str, float]] = None
        self.meta_learner_: Optional[LogisticRegression] = None
        self.results_: Dict = {}

    # ── Probability injection ────────────────────────────────────────────────
    def set_probabilities(
        self,
        rf_probs: np.ndarray,
        xgb_probs: np.ndarray,
        qsvm_probs: np.ndarray,
    ) -> None:
        """
        Set per-model probability vectors (shape: [n_samples]).
        All arrays must have the same length.
        """
        assert len(rf_probs) == len(xgb_probs) == len(qsvm_probs), \
            "Probability vectors must have equal length."
        self._rf_probs   = np.asarray(rf_probs, dtype=float)
        self._xgb_probs  = np.asarray(xgb_probs, dtype=float)
        self._qsvm_probs = np.asarray(qsvm_probs, dtype=float)

    def _check_probs(self) -> None:
        assert self._rf_probs is not None, "Call set_probabilities() first."

    @property
    def _stack(self) -> np.ndarray:
        return np.column_stack([self._rf_probs, self._xgb_probs, self._qsvm_probs])

    # ── Fusion strategies ────────────────────────────────────────────────────
    def weighted_average(
        self, weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Hybrid Score = w_xgb * P_xgb + w_rf * P_rf + w_qsvm * P_qsvm
        Default: 0.45 / 0.35 / 0.20
        """
        self._check_probs()
        w = weights or self.weights_
        assert abs(sum(w.values()) - 1.0) < 1e-6, "Weights must sum to 1."
        probs = (
            w["xgboost"]      * self._xgb_probs
            + w["random_forest"] * self._rf_probs
            + w["qsvm"]          * self._qsvm_probs
        )
        return probs

    def majority_vote(self, threshold: float = 0.5) -> np.ndarray:
        """Hard majority vote across three models."""
        self._check_probs()
        votes = np.column_stack([
            (self._rf_probs   >= threshold).astype(int),
            (self._xgb_probs  >= threshold).astype(int),
            (self._qsvm_probs >= threshold).astype(int),
        ])
        return (votes.sum(axis=1) >= 2).astype(int)

    def soft_vote(self, weights: Optional[List[float]] = None) -> np.ndarray:
        """Soft vote (equal or specified per-model weights)."""
        self._check_probs()
        if weights is None:
            weights = [1 / 3, 1 / 3, 1 / 3]
        return (
            weights[0] * self._rf_probs
            + weights[1] * self._xgb_probs
            + weights[2] * self._qsvm_probs
        )

    def stacking_predict(self, X_meta: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Use trained meta-learner to produce stacking predictions.
        X_meta defaults to the stacked probability matrix.
        """
        assert self.meta_learner_ is not None, "Call train_stacking() first."
        self._check_probs()
        X = X_meta if X_meta is not None else self._stack
        return self.meta_learner_.predict_proba(X)[:, 1]

    # ── Training helpers ────────────────────────────────────────────────────
    def train_stacking(
        self,
        y_train: np.ndarray,
        rf_train: np.ndarray,
        xgb_train: np.ndarray,
        qsvm_train: np.ndarray,
    ) -> None:
        """
        Fit the stacking meta-learner (Logistic Regression) on out-of-fold
        or training probability vectors.
        """
        X_meta = np.column_stack([rf_train, xgb_train, qsvm_train])
        meta = LogisticRegression(class_weight="balanced", max_iter=500,
                                  random_state=self.random_state)
        meta.fit(X_meta, y_train)
        self.meta_learner_ = meta
        print("[Ensemble] Stacking meta-learner trained.")

    def optimise_weights(
        self,
        y_true: np.ndarray,
        metric: str = "f1",
        n_grid: int = 11,
    ) -> Dict[str, float]:
        """
        Grid-search over weight combinations to maximise the chosen metric.

        Parameters
        ----------
        metric : str
            'f1' | 'recall' | 'roc_auc' | 'pr_auc'
        n_grid : int
            Number of steps per weight axis (coarse grid).
        """
        self._check_probs()
        steps = np.linspace(0, 1, n_grid)
        best_score = -1
        best_w = self.weights_.copy()

        metric_fn = {
            "f1":      lambda y, p: f1_score(y, (p >= 0.5).astype(int), zero_division=0),
            "recall":  lambda y, p: recall_score(y, (p >= 0.5).astype(int), zero_division=0),
            "roc_auc": lambda y, p: roc_auc_score(y, p) if y.sum() > 0 else 0.0,
            "pr_auc":  lambda y, p: average_precision_score(y, p) if y.sum() > 0 else 0.0,
        }[metric]

        print(f"[Ensemble] Optimising weights (grid n={n_grid}, metric={metric}) …")
        for w_xgb in steps:
            for w_rf in steps:
                w_qsvm = 1 - w_xgb - w_rf
                if w_qsvm < 0:
                    continue
                w = {"xgboost": w_xgb, "random_forest": w_rf, "qsvm": w_qsvm}
                probs = self.weighted_average(weights=w)
                score = metric_fn(y_true, probs)
                if score > best_score:
                    best_score = score
                    best_w = w.copy()

        self.optimal_weights_ = best_w
        self.weights_ = best_w
        print(f"  Best weights: XGB={best_w['xgboost']:.2f}, "
              f"RF={best_w['random_forest']:.2f}, "
              f"QSVM={best_w['qsvm']:.2f}  →  {metric}={best_score:.4f}")
        return best_w

    # ── Full evaluation ──────────────────────────────────────────────────────
    def evaluate_all_strategies(
        self,
        y_true: np.ndarray,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Evaluate all fusion strategies and return a comparison DataFrame.
        """
        self._check_probs()

        strategies = {
            "Weighted Avg (default)": self.weighted_average(),
            "Soft Vote (equal)":      self.soft_vote(),
            "RF only":                self._rf_probs,
            "XGBoost only":           self._xgb_probs,
            "QSVM only":              self._qsvm_probs,
        }
        if self.optimal_weights_ is not None:
            strategies["Weighted Avg (optimised)"] = self.weighted_average(self.optimal_weights_)
        if self.meta_learner_ is not None:
            strategies["Stacking"] = self.stacking_predict()

        rows = []
        for name, probs in strategies.items():
            if probs.dtype == int or len(np.unique(probs)) == 2:
                y_pred = probs
                y_p = probs.astype(float)
            else:
                y_p = probs
                y_pred = (y_p >= threshold).astype(int)

            row = {
                "Strategy": name,
                "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
                "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
                "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
                "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
                "ROC AUC":   round(roc_auc_score(y_true, y_p) if y_true.sum() > 0 else 0.0, 4),
                "PR AUC":    round(average_precision_score(y_true, y_p) if y_true.sum() > 0 else 0.0, 4),
                "MCC":       round(matthews_corrcoef(y_true, y_pred), 4),
            }
            rows.append(row)
            self.results_[name] = {**row, "_probs": y_p, "_pred": y_pred}

        df = pd.DataFrame(rows).sort_values("F1", ascending=False)
        print("\n[Ensemble] Strategy Comparison:\n")
        print(df.to_string(index=False))
        return df

    # ── Plotting ─────────────────────────────────────────────────────────────
    def plot_roc_comparison(self, y_true: np.ndarray, save: bool = True) -> None:
        """Overlay ROC curves for all strategies."""
        self._check_probs()
        fig, ax = plt.subplots(figsize=(9, 7))
        colors = list(PALETTE.values()) + ["#FF6B6B", "#4ECDC4"]

        for i, (name, r) in enumerate(self.results_.items()):
            if "_probs" not in r:
                continue
            try:
                fpr, tpr, _ = roc_curve(y_true, r["_probs"])
                auc = r["ROC AUC"]
                ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                        label=f"{name} (AUC={auc:.3f})")
            except Exception:
                pass

        ax.plot([0, 1], [0, 1], "w--", lw=0.8, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — Ensemble Strategies", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True)
        self._save(fig, "ens_01_roc_curves.png", save)

    def plot_strategy_comparison(self, save: bool = True) -> None:
        """Bar chart comparing all ensemble strategies."""
        if not self.results_:
            return
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("_probs", "_pred")}
                           for r in self.results_.values()])
        metrics = ["F1", "Recall", "Precision", "ROC AUC", "MCC"]
        n = len(df)
        fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5))
        colors = [PALETTE["hybrid"]] + ["#888"] * (n - 1)

        for ax, m in zip(axes, metrics):
            df_s = df.sort_values(m, ascending=False)
            ax.barh(df_s["Strategy"], df_s[m], color=colors[:len(df_s)],
                    edgecolor="#111", alpha=0.85)
            ax.set_xlabel(m)
            ax.set_title(m, fontsize=11)
            ax.set_xlim(0, 1)
            ax.grid(axis="x")

        plt.suptitle("Ensemble Strategy Comparison", fontsize=14)
        plt.tight_layout()
        self._save(fig, "ens_02_strategy_comparison.png", save)

    def plot_weight_sensitivity(self, y_true: np.ndarray, save: bool = True) -> None:
        """Heatmap of F1 as a function of XGBoost and RF weights."""
        self._check_probs()
        steps = np.linspace(0, 1, 21)
        grid = np.zeros((len(steps), len(steps)))

        for i, w_xgb in enumerate(steps):
            for j, w_rf in enumerate(steps):
                w_qsvm = 1 - w_xgb - w_rf
                if w_qsvm < 0:
                    grid[i, j] = np.nan
                    continue
                probs = w_xgb * self._xgb_probs + w_rf * self._rf_probs + w_qsvm * self._qsvm_probs
                y_pred = (probs >= 0.5).astype(int)
                grid[i, j] = f1_score(y_true, y_pred, zero_division=0)

        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(grid, cmap="magma", aspect="auto", origin="lower",
                       extent=[0, 1, 0, 1], vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label="F1 Score (Fraud)")
        ax.set_xlabel("Random Forest Weight")
        ax.set_ylabel("XGBoost Weight")
        ax.set_title("F1 Score Sensitivity to Ensemble Weights", fontsize=13)

        if self.optimal_weights_:
            ax.scatter(self.optimal_weights_["random_forest"],
                       self.optimal_weights_["xgboost"],
                       color="cyan", s=100, marker="*", zorder=5,
                       label="Optimal")
            ax.legend()

        self._save(fig, "ens_03_weight_sensitivity.png", save)

    def plot_probability_distributions(self, y_true: np.ndarray, save: bool = True) -> None:
        """Histogram of predicted probabilities by class for each model."""
        self._check_probs()
        probs_dict = {
            "Random Forest": self._rf_probs,
            "XGBoost": self._xgb_probs,
            "QSVM": self._qsvm_probs,
            "Hybrid": self.weighted_average(),
        }
        colors = [PALETTE["rf"], PALETTE["xgb"], PALETTE["qsvm"], PALETTE["hybrid"]]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, (name, probs), color in zip(axes, probs_dict.items(), colors):
            ax.hist(probs[y_true == 0], bins=50, alpha=0.6, color="#888", label="Normal", density=True)
            ax.hist(probs[y_true == 1], bins=50, alpha=0.8, color=color, label="Fraud", density=True)
            ax.set_title(name, fontsize=11)
            ax.set_xlabel("Predicted Probability")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)
            ax.grid(True)
        plt.suptitle("Predicted Probability Distributions by Class", fontsize=13)
        plt.tight_layout()
        self._save(fig, "ens_04_probability_distributions.png", save)

    # ── Model persistence ────────────────────────────────────────────────────
    def save(self, path: Optional[Path] = None) -> Path:
        path = path or (MODEL_DIR / "ensemble.joblib")
        joblib.dump(self, path)
        print(f"[Ensemble] Saved → {path}")
        return path

    # ── Helper ───────────────────────────────────────────────────────────────
    @staticmethod
    def _save(fig: plt.Figure, filename: str, save: bool) -> None:
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

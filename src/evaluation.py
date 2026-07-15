"""
evaluation.py
=============
Phase 11 — Comprehensive Performance Evaluation

Generates:
  • ROC Curves          • Precision-Recall Curves
  • Confusion Matrices  • Calibration Curves
  • Lift / Gain Charts  • Cost Matrix Analysis
  • FP / FN Analysis    • Model Scorecard

Usage
-----
    from src.evaluation import Evaluator
    ev = Evaluator()
    ev.add_model("XGBoost", y_test, xgb_probs)
    ev.add_model("Hybrid",  y_test, hybrid_probs)
    ev.plot_all()
    ev.generate_scorecard()
"""

import warnings
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, confusion_matrix,
    roc_curve, precision_recall_curve,
    brier_score_loss,
)

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    IMAGE_DIR, REPORT_DIR,
    COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE,
    CLASSIFICATION_THRESHOLD,
)

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR  = "#0F1117"
COLORS    = ["#7F77DD", "#1D9E75", "#D85A30", "#EF9F27", "#E87BA4", "#5DCAA5", "#AFA9EC", "#888780"]

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,
})


class Evaluator:
    """
    Central evaluator that accumulates model predictions and
    generates publication-quality comparison plots.
    """

    def __init__(
        self,
        threshold: float = CLASSIFICATION_THRESHOLD,
        cost_fn: float   = COST_FALSE_NEGATIVE,
        cost_fp: float   = COST_FALSE_POSITIVE,
    ) -> None:
        self.threshold = threshold
        self.cost_fn   = cost_fn
        self.cost_fp   = cost_fp
        self._models: Dict[str, Dict] = {}   # name → {y_true, y_prob, y_pred, metrics}

    # ── Registration ────────────────────────────────────────────────────────
    def add_model(
        self,
        name: str,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold: Optional[float] = None,
    ) -> None:
        """Register a model's predictions for evaluation."""
        thr = threshold if threshold is not None else self.threshold
        y_pred = (y_prob >= thr).astype(int)
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)

        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        prec, rec, pr_thresholds = precision_recall_curve(y_true, y_prob)
        cm = confusion_matrix(y_true, y_pred)

        tn, fp, fn, tp = cm.ravel()
        cost = fn * self.cost_fn + fp * self.cost_fp

        self._models[name] = {
            "y_true": y_true, "y_prob": y_prob, "y_pred": y_pred,
            "fpr": fpr, "tpr": tpr, "roc_thresholds": roc_thresholds,
            "prec": prec, "rec": rec, "pr_thresholds": pr_thresholds,
            "cm": cm, "tn": tn, "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "metrics": {
                "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
                "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
                "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
                "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
                "ROC AUC":   round(roc_auc_score(y_true, y_prob), 4),
                "PR AUC":    round(average_precision_score(y_true, y_prob), 4),
                "MCC":       round(matthews_corrcoef(y_true, y_pred), 4),
                "Brier":     round(brier_score_loss(y_true, y_prob), 4),
                "Cost ($)":  round(cost, 0),
                "FP":        int(fp), "FN": int(fn), "TP": int(tp), "TN": int(tn),
            },
        }
        print(f"[Evaluator] Registered '{name}'  "
              f"F1={self._models[name]['metrics']['F1']:.4f}  "
              f"ROC={self._models[name]['metrics']['ROC AUC']:.4f}")

    # ── Master plot caller ───────────────────────────────────────────────────
    def plot_all(self, save: bool = True) -> None:
        """Generate every evaluation chart."""
        self.plot_roc(save)
        self.plot_pr(save)
        self.plot_confusion_matrices(save)
        self.plot_calibration(save)
        self.plot_lift(save)
        self.plot_gain(save)
        self.plot_cost_analysis(save)
        self.plot_fp_fn_analysis(save)
        self.plot_threshold_sweep(save)
        print(f"[Evaluator] ✓ All evaluation plots saved to {IMAGE_DIR}")

    # ── ROC ─────────────────────────────────────────────────────────────────
    def plot_roc(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 7))
        for i, (name, m) in enumerate(self._models.items()):
            auc = m["metrics"]["ROC AUC"]
            ax.plot(m["fpr"], m["tpr"], lw=2, color=COLORS[i % len(COLORS)],
                    label=f"{name}  (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "w--", lw=0.8, label="Chance")
        ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves", fontsize=14)
        ax.legend(fontsize=10, loc="lower right")
        ax.grid(True)
        self._save(fig, "eval_01_roc_curves.png", save)

    # ── PR Curve ────────────────────────────────────────────────────────────
    def plot_pr(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 7))
        for i, (name, m) in enumerate(self._models.items()):
            pr_auc = m["metrics"]["PR AUC"]
            ax.plot(m["rec"], m["prec"], lw=2, color=COLORS[i % len(COLORS)],
                    label=f"{name}  (PR-AUC={pr_auc:.3f})")
        baseline = sum(m["y_true"].sum() for m in self._models.values()) / \
                   sum(len(m["y_true"]) for m in self._models.values())
        ax.axhline(baseline, color="white", ls="--", lw=0.8, label=f"Baseline ({baseline:.3f})")
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curves", fontsize=14)
        ax.legend(fontsize=10, loc="upper right")
        ax.grid(True)
        self._save(fig, "eval_02_pr_curves.png", save)

    # ── Confusion Matrices ───────────────────────────────────────────────────
    def plot_confusion_matrices(self, save: bool = True) -> None:
        n = len(self._models)
        ncols = min(n, 4)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 4))
        axes = np.array(axes).ravel()

        for i, (name, m) in enumerate(self._models.items()):
            cm_pct = m["cm"].astype(float) / m["cm"].sum() * 100
            annot = np.array([[f"{v:.1f}%\n({c})" for v, c in zip(rp, rc)]
                              for rp, rc in zip(cm_pct, m["cm"])])
            sns.heatmap(m["cm"], annot=annot, fmt="", ax=axes[i],
                        cmap="magma", cbar=True,
                        xticklabels=["Normal", "Fraud"],
                        yticklabels=["Normal", "Fraud"],
                        linewidths=1, linecolor="#222")
            axes[i].set_title(name, fontsize=11)
            axes[i].set_xlabel("Predicted")
            axes[i].set_ylabel("Actual")

        for j in range(n, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Confusion Matrices", fontsize=14, y=1.01)
        plt.tight_layout()
        self._save(fig, "eval_03_confusion_matrices.png", save)

    # ── Calibration ─────────────────────────────────────────────────────────
    def plot_calibration(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot([0, 1], [0, 1], "w--", lw=1.5, label="Perfect Calibration")
        for i, (name, m) in enumerate(self._models.items()):
            try:
                frac_pos, mean_pred = calibration_curve(m["y_true"], m["y_prob"],
                                                         n_bins=10, strategy="quantile")
                brier = m["metrics"]["Brier"]
                ax.plot(mean_pred, frac_pos, lw=2, marker="o", ms=6,
                        color=COLORS[i % len(COLORS)],
                        label=f"{name}  (Brier={brier:.4f})")
            except Exception:
                pass
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Calibration Curves", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True)
        self._save(fig, "eval_04_calibration.png", save)

    # ── Lift ────────────────────────────────────────────────────────────────
    def plot_lift(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 6))
        for i, (name, m) in enumerate(self._models.items()):
            lift = self._compute_lift(m["y_true"], m["y_prob"])
            ax.plot(lift["pct"], lift["lift"], lw=2, color=COLORS[i % len(COLORS)], label=name)
        ax.axhline(1.0, color="white", ls="--", lw=0.8, label="Baseline")
        ax.set_xlabel("Population Targeted (%)")
        ax.set_ylabel("Lift")
        ax.set_title("Lift Curves", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True)
        self._save(fig, "eval_05_lift_curves.png", save)

    # ── Gain ────────────────────────────────────────────────────────────────
    def plot_gain(self, save: bool = True) -> None:
        fig, ax = plt.subplots(figsize=(9, 6))
        for i, (name, m) in enumerate(self._models.items()):
            gain = self._compute_gain(m["y_true"], m["y_prob"])
            ax.plot(gain["pct"], gain["gain"], lw=2, color=COLORS[i % len(COLORS)], label=name)
        ax.plot([0, 100], [0, 100], "w--", lw=0.8, label="Baseline")
        ax.set_xlabel("Population Targeted (%)")
        ax.set_ylabel("% Fraud Captured")
        ax.set_title("Cumulative Gain (Capture Rate) Curves", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True)
        self._save(fig, "eval_06_gain_curves.png", save)

    # ── Cost Analysis ────────────────────────────────────────────────────────
    def plot_cost_analysis(self, save: bool = True) -> None:
        """Financial cost comparison across models and thresholds."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Bar: total cost per model
        names = list(self._models.keys())
        costs = [m["metrics"]["Cost ($)"] for m in self._models.values()]
        axes[0].bar(names, costs, color=COLORS[:len(names)], edgecolor="#111", alpha=0.85)
        axes[0].set_ylabel("Total Estimated Cost ($)")
        axes[0].set_title(f"Financial Cost\n(FN=${self.cost_fn}, FP=${self.cost_fp})", fontsize=11)
        axes[0].grid(axis="y")
        axes[0].tick_params(axis="x", rotation=30)

        # Line: cost vs threshold for best model
        best_name = min(self._models.keys(), key=lambda n: self._models[n]["metrics"]["Cost ($)"])
        m = self._models[best_name]
        thresholds = np.linspace(0.01, 0.99, 99)
        total_costs = []
        for thr in thresholds:
            y_pred_t = (m["y_prob"] >= thr).astype(int)
            cm_t = confusion_matrix(m["y_true"], y_pred_t)
            tn, fp, fn, tp = cm_t.ravel()
            total_costs.append(fn * self.cost_fn + fp * self.cost_fp)

        axes[1].plot(thresholds, total_costs, color="#7F77DD", lw=2)
        axes[1].axvline(self.threshold, color="#D85A30", ls="--", lw=1.5, label=f"Default ({self.threshold})")
        best_thr = thresholds[np.argmin(total_costs)]
        axes[1].axvline(best_thr, color="#1D9E75", ls="--", lw=1.5,
                        label=f"Optimal ({best_thr:.2f})")
        axes[1].set_xlabel("Decision Threshold")
        axes[1].set_ylabel("Total Cost ($)")
        axes[1].set_title(f"Cost vs Threshold — {best_name}", fontsize=11)
        axes[1].legend(fontsize=9)
        axes[1].grid(True)

        plt.suptitle("Cost-Sensitive Evaluation", fontsize=13)
        plt.tight_layout()
        self._save(fig, "eval_07_cost_analysis.png", save)

    # ── FP / FN Analysis ────────────────────────────────────────────────────
    def plot_fp_fn_analysis(self, save: bool = True) -> None:
        """Scatter: FP vs FN counts per model."""
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        names = list(self._models.keys())
        fps = [m["metrics"]["FP"] for m in self._models.values()]
        fns = [m["metrics"]["FN"] for m in self._models.values()]

        axes[0].scatter(fps, fns, s=120, c=COLORS[:len(names)], zorder=5, edgecolors="white")
        for nm, xv, yv in zip(names, fps, fns):
            axes[0].annotate(nm, (xv, yv), textcoords="offset points",
                             xytext=(6, 4), fontsize=8)
        axes[0].set_xlabel("False Positives (blocked legitimate)")
        axes[0].set_ylabel("False Negatives (missed fraud)")
        axes[0].set_title("FP vs FN Trade-off", fontsize=12)
        axes[0].grid(True)

        # Stacked bar: TP / FP / FN breakdown
        x = np.arange(len(names))
        tps = [m["metrics"]["TP"] for m in self._models.values()]
        w = 0.4
        axes[1].bar(x, tps, width=w, label="True Positives", color="#1D9E75", alpha=0.85)
        axes[1].bar(x, fps, width=w, bottom=tps, label="False Positives", color="#EF9F27", alpha=0.85)
        axes[1].bar(x, fns, width=w, bottom=[t + f for t, f in zip(tps, fps)],
                    label="False Negatives", color="#D85A30", alpha=0.85)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names, rotation=30, ha="right")
        axes[1].set_title("TP / FP / FN Breakdown", fontsize=12)
        axes[1].legend(fontsize=9)
        axes[1].grid(axis="y")

        plt.suptitle("False Positive & Negative Analysis", fontsize=13)
        plt.tight_layout()
        self._save(fig, "eval_08_fp_fn_analysis.png", save)

    # ── Threshold Sweep ─────────────────────────────────────────────────────
    def plot_threshold_sweep(self, save: bool = True) -> None:
        """Plot Precision, Recall, F1 as threshold varies — for every model."""
        n = len(self._models)
        fig, axes = plt.subplots(1, n, figsize=(n * 5, 4))
        if n == 1:
            axes = [axes]

        thresholds = np.linspace(0.01, 0.99, 99)
        for ax, (name, m) in zip(axes, self._models.items()):
            precs, recs, f1s = [], [], []
            for thr in thresholds:
                yp = (m["y_prob"] >= thr).astype(int)
                precs.append(precision_score(m["y_true"], yp, zero_division=0))
                recs.append(recall_score(m["y_true"], yp, zero_division=0))
                f1s.append(f1_score(m["y_true"], yp, zero_division=0))
            ax.plot(thresholds, precs, color="#7F77DD", lw=2, label="Precision")
            ax.plot(thresholds, recs,  color="#1D9E75", lw=2, label="Recall")
            ax.plot(thresholds, f1s,   color="#D85A30", lw=2, label="F1")
            best_thr = thresholds[np.argmax(f1s)]
            ax.axvline(best_thr, color="#EF9F27", ls="--", lw=1.5,
                       label=f"Best F1 @ {best_thr:.2f}")
            ax.set_xlabel("Threshold")
            ax.set_title(name, fontsize=11)
            ax.legend(fontsize=8)
            ax.grid(True)

        plt.suptitle("Metrics vs Decision Threshold", fontsize=13)
        plt.tight_layout()
        self._save(fig, "eval_09_threshold_sweep.png", save)

    # ── Scorecard ────────────────────────────────────────────────────────────
    def generate_scorecard(self) -> pd.DataFrame:
        """Return and print a tidy scorecard DataFrame."""
        rows = []
        for name, m in self._models.items():
            row = {"Model": name}
            row.update(m["metrics"])
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("F1", ascending=False)

        # Save CSV
        path = REPORT_DIR / "model_scorecard.csv"
        df.to_csv(path, index=False)
        print(f"\n[Evaluator] Scorecard saved → {path}")
        print(df.to_string(index=False))
        return df

    # ── Lift / Gain helpers ──────────────────────────────────────────────────
    @staticmethod
    def _compute_lift(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame({"prob": y_prob, "label": y_true})
        df.sort_values("prob", ascending=False, inplace=True)
        n = len(df)
        total_fraud = y_true.sum()
        rows = []
        for pct in range(1, 101):
            k = max(1, int(n * pct / 100))
            captured = df.iloc[:k]["label"].sum()
            expected = total_fraud * (k / n)
            lift = (captured / expected) if expected > 0 else 1.0
            rows.append({"pct": pct, "lift": lift})
        return pd.DataFrame(rows)

    @staticmethod
    def _compute_gain(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame({"prob": y_prob, "label": y_true})
        df.sort_values("prob", ascending=False, inplace=True)
        n = len(df)
        total_fraud = max(1, y_true.sum())
        rows = []
        for pct in range(0, 101):
            k = int(n * pct / 100)
            captured = df.iloc[:k]["label"].sum() / total_fraud * 100
            rows.append({"pct": pct, "gain": captured})
        return pd.DataFrame(rows)

    @staticmethod
    def _save(fig: plt.Figure, filename: str, save: bool) -> None:
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

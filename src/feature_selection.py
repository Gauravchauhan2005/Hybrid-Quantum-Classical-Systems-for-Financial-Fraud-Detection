"""
feature_selection.py
====================
Phase 3 — Two-Stage Feature Selection

Stage 1 : VarianceThreshold  → removes near-constant features
Stage 2 : Multiple selectors compared:
            • Mutual Information
            • Recursive Feature Elimination (RF base)
            • Random Forest Feature Importance
            • SHAP Importance

Usage
-----
    from src.feature_selection import FeatureSelector
    fs = FeatureSelector(feature_names=feature_names)
    fs.fit(X_train, y_train)
    X_selected = fs.transform(X_train, n_features=10)
    fs.plot_importance()
"""

import time
import warnings
from typing import List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    RFE,
)
from sklearn.ensemble import RandomForestClassifier

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    VARIANCE_THRESHOLD, FEATURE_COUNTS, DEFAULT_FEATURE_COUNT,
    RANDOM_STATE, IMAGE_DIR,
)

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PALETTE  = {"purple": "#7F77DD", "teal": "#1D9E75", "coral": "#D85A30", "amber": "#EF9F27"}

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,
})

# ── Subsample cap: MI and RFE are slow on 450K rows ──────────────────────────
_MI_MAX_SAMPLES  = 50_000
_RFE_MAX_SAMPLES = 30_000
_RF_MAX_SAMPLES  = 80_000
_SHAP_MAX_SAMPLES = 500


class FeatureSelector:
    """
    Two-stage feature selector combining variance filtering with
    multiple importance methods, exposing a unified API.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        variance_threshold: float = VARIANCE_THRESHOLD,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.feature_names      = feature_names or []
        self.variance_threshold = variance_threshold
        self.random_state       = random_state

        self._var_selector       = VarianceThreshold(threshold=variance_threshold)
        self._mi_scores:         Optional[np.ndarray] = None
        self._rf_importances:    Optional[np.ndarray] = None
        self._shap_importances:  Optional[np.ndarray] = None
        self._rfe_ranking:       Optional[np.ndarray] = None

        self._stage1_mask:  Optional[np.ndarray] = None
        self._stage1_names: List[str] = []
        self._combined_ranking: Optional[np.ndarray] = None
        self._rf_model = None
        self.is_fitted = False

    # ── Private: subsample helper ────────────────────────────────────────────
    def _subsample(self, X: np.ndarray, y: np.ndarray, max_n: int):
        if len(X) <= max_n:
            return X, y
        rng = np.random.RandomState(self.random_state)
        # stratified subsample
        idx0 = np.where(y == 0)[0]
        idx1 = np.where(y == 1)[0]
        n1   = min(len(idx1), max_n // 2)
        n0   = min(len(idx0), max_n - n1)
        chosen = np.concatenate([
            rng.choice(idx0, n0, replace=False),
            rng.choice(idx1, n1, replace=False),
        ])
        rng.shuffle(chosen)
        print(f"    (sub-sampled {len(chosen):,} rows for speed)")
        return X[chosen], y[chosen]

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeatureSelector":
        print("\n[FeatureSelector] ─── Stage 1: Variance Threshold ─────────────")
        self._var_selector.fit(X)
        self._stage1_mask = self._var_selector.get_support()
        X_s1 = self._var_selector.transform(X)

        if self.feature_names:
            self._stage1_names = [n for n, keep in zip(self.feature_names, self._stage1_mask) if keep]
        else:
            self._stage1_names = [f"feat_{i}" for i in range(X_s1.shape[1])]

        removed = int(X.shape[1] - X_s1.shape[1])
        print(f"  Original features : {X.shape[1]}")
        print(f"  Removed (low var) : {removed}")
        print(f"  Remaining         : {X_s1.shape[1]}")

        print("\n[FeatureSelector] ─── Stage 2: Importance Methods ─────────────")
        self._compute_mi(X_s1, y)
        self._compute_rf_importance(X_s1, y)
        self._compute_shap(X_s1, y)
        self._compute_rfe(X_s1, y)
        self._combine_rankings()

        self.is_fitted = True
        return self

    # ── Importance computers ─────────────────────────────────────────────────
    def _compute_mi(self, X: np.ndarray, y: np.ndarray) -> None:
        t0 = time.time()
        Xs, ys = self._subsample(X, y, _MI_MAX_SAMPLES)
        self._mi_scores = mutual_info_classif(Xs, ys, random_state=self.random_state)
        print(f"  Mutual Information computed [{time.time()-t0:.1f}s]")

    def _compute_rf_importance(self, X: np.ndarray, y: np.ndarray) -> None:
        t0 = time.time()
        Xs, ys = self._subsample(X, y, _RF_MAX_SAMPLES)
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=8,
            random_state=self.random_state, n_jobs=-1,
        )
        rf.fit(Xs, ys)
        self._rf_importances = rf.feature_importances_
        self._rf_model = rf
        print(f"  Random Forest Importance computed [{time.time()-t0:.1f}s]")

    def _compute_shap(self, X: np.ndarray, y: np.ndarray) -> None:
        t0 = time.time()
        Xs, ys = self._subsample(X, y, _SHAP_MAX_SAMPLES)
        explainer  = shap.TreeExplainer(self._rf_model)
        shap_raw   = explainer.shap_values(Xs)

        # ── FIX: handle all shapes Qiskit ML may return ───────────────────
        # shap_raw can be:
        #   (a) ndarray of shape (n, features)          — regression / single output
        #   (b) ndarray of shape (n, features, 2)       — new TreeExplainer binary
        #   (c) list [array_class0, array_class1]       — old API
        if isinstance(shap_raw, list):
            # Old API: list of two arrays (one per class)
            sv = np.array(shap_raw[1])          # fraud class
        elif isinstance(shap_raw, np.ndarray):
            if shap_raw.ndim == 3:
                # New API shape (n_samples, n_features, n_classes)
                sv = shap_raw[:, :, 1]          # fraud class
            elif shap_raw.ndim == 2:
                sv = shap_raw                   # already (n_samples, n_features)
            else:
                sv = shap_raw
        else:
            sv = np.array(shap_raw)

        self._shap_importances = np.abs(sv).mean(axis=0)

        # Safety: must match number of stage-1 features
        n_feats = len(self._stage1_names)
        if len(self._shap_importances) != n_feats:
            print(f"  [Warning] SHAP shape mismatch "
                  f"({len(self._shap_importances)} vs {n_feats}). "
                  "Falling back to RF importances for SHAP.")
            self._shap_importances = self._rf_importances.copy()

        print(f"  SHAP Importance computed [{time.time()-t0:.1f}s]")

    def _compute_rfe(self, X: np.ndarray, y: np.ndarray, n_features: int = 10) -> None:
        t0 = time.time()
        Xs, ys = self._subsample(X, y, _RFE_MAX_SAMPLES)
        rf_rfe = RandomForestClassifier(
            n_estimators=50, max_depth=6,
            random_state=self.random_state, n_jobs=-1,
        )
        rfe = RFE(
            estimator=rf_rfe,
            n_features_to_select=min(n_features, X.shape[1]),
            step=2,           # remove 2 at a time — faster
        )
        rfe.fit(Xs, ys)
        self._rfe_ranking = rfe.ranking_
        print(f"  RFE Ranking computed [{time.time()-t0:.1f}s]")

    # ── Combine ──────────────────────────────────────────────────────────────
    def _combine_rankings(self) -> None:
        def normalise(arr: np.ndarray) -> np.ndarray:
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        # All three must have shape (n_features,)
        assert self._mi_scores.shape        == self._rf_importances.shape, \
            f"MI {self._mi_scores.shape} vs RF {self._rf_importances.shape}"
        assert self._rf_importances.shape   == self._shap_importances.shape, \
            f"RF {self._rf_importances.shape} vs SHAP {self._shap_importances.shape}"

        score = (
            normalise(self._mi_scores)       * 0.33
            + normalise(self._rf_importances)  * 0.34
            + normalise(self._shap_importances)* 0.33
        )
        self._combined_ranking = np.argsort(score)[::-1]   # descending

    # ── Public API ───────────────────────────────────────────────────────────
    def transform(self, X: np.ndarray, n_features: int = DEFAULT_FEATURE_COUNT) -> np.ndarray:
        assert self.is_fitted, "Call fit() first."
        X_s1    = self._var_selector.transform(X)
        top_idx = self._combined_ranking[:n_features]
        return X_s1[:, top_idx]

    def get_top_feature_names(self, n_features: int = DEFAULT_FEATURE_COUNT) -> List[str]:
        assert self.is_fitted
        top_idx = self._combined_ranking[:n_features]
        return [self._stage1_names[i] for i in top_idx]

    def fit_transform(
        self, X: np.ndarray, y: np.ndarray, n_features: int = DEFAULT_FEATURE_COUNT
    ) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X, n_features)

    # ── Plotting ─────────────────────────────────────────────────────────────
    def plot_importance(self, n_features: int = DEFAULT_FEATURE_COUNT, save: bool = True) -> None:
        assert self.is_fitted
        names   = self._stage1_names
        top_idx = self._combined_ranking[:n_features]
        top_names = [names[i] for i in top_idx]

        self._bar_chart(self._mi_scores[top_idx],       top_names,
                        "Mutual Information Score",         PALETTE["purple"],
                        "feat_01_mutual_info.png",          save)
        self._bar_chart(self._rf_importances[top_idx],  top_names,
                        "Random Forest Feature Importance", PALETTE["teal"],
                        "feat_02_rf_importance.png",        save)
        self._bar_chart(self._shap_importances[top_idx],top_names,
                        "SHAP Feature Importance",          PALETTE["coral"],
                        "feat_03_shap_importance.png",      save)

        # Grouped comparison
        df_cmp = pd.DataFrame({
            "Feature": top_names,
            "MI":   self._mi_scores[top_idx]        / (self._mi_scores[top_idx].max()        + 1e-9),
            "RF":   self._rf_importances[top_idx]   / (self._rf_importances[top_idx].max()   + 1e-9),
            "SHAP": self._shap_importances[top_idx] / (self._shap_importances[top_idx].max() + 1e-9),
        })
        fig, ax = plt.subplots(figsize=(12, 6))
        x, w = np.arange(len(top_names)), 0.28
        ax.bar(x - w, df_cmp["MI"],   width=w, label="Mutual Info",   color=PALETTE["purple"], alpha=0.85)
        ax.bar(x,     df_cmp["RF"],   width=w, label="Random Forest", color=PALETTE["teal"],   alpha=0.85)
        ax.bar(x + w, df_cmp["SHAP"], width=w, label="SHAP",          color=PALETTE["coral"],  alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(top_names, rotation=45, ha="right")
        ax.set_title("Feature Importance Comparison (Normalised)", fontsize=13)
        ax.set_ylabel("Normalised Score")
        ax.legend()
        ax.grid(axis="y")
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / "feat_04_importance_comparison.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

        # RFE heatmap
        if self._rfe_ranking is not None:
            rfe_top = self._rfe_ranking[top_idx]
            fig, ax = plt.subplots(figsize=(12, 2.5))
            sns.heatmap(rfe_top.reshape(1, -1), annot=True, fmt="d", cmap="YlOrRd_r",
                        xticklabels=top_names, yticklabels=["RFE Rank"], ax=ax,
                        cbar_kws={"shrink": 0.6})
            ax.set_title("RFE Ranking (1 = most important)", fontsize=12)
            plt.tight_layout()
            if save:
                fig.savefig(str(IMAGE_DIR / "feat_05_rfe_heatmap.png"),
                            dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
            plt.close(fig)

        print(f"[FeatureSelector] ✓ 5 importance plots saved.")

    def compare_feature_counts(
        self, model, X_train, y_train, X_test, y_test,
        counts=None, save: bool = True,
    ) -> pd.DataFrame:
        from sklearn.metrics import f1_score
        counts = counts or FEATURE_COUNTS
        rows   = []
        for k in counts:
            X_tr_k = self.transform(X_train, n_features=k)
            X_te_k = self.transform(X_test,  n_features=k)
            model.fit(X_tr_k, y_train)
            preds  = model.predict(X_te_k)
            f1     = f1_score(y_test, preds)
            rows.append({"n_features": k, "f1_fraud": round(f1, 4)})
            print(f"  k={k:2d}  F1-fraud={f1:.4f}")

        df_res = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df_res["n_features"], df_res["f1_fraud"], marker="o",
                color=PALETTE["purple"], lw=2, ms=8)
        ax.set_xlabel("Number of Features")
        ax.set_ylabel("F1 Score (Fraud Class)")
        ax.set_title("F1 Score vs Number of Selected Features", fontsize=13)
        ax.set_xticks(counts)
        ax.grid(True)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / "feat_06_feature_count_comparison.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)
        return df_res

    @staticmethod
    def _bar_chart(values, labels, title, color, filename, save):
        order = np.argsort(values)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh([labels[i] for i in order], values[order],
                color=color, edgecolor="#111", alpha=0.85)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Score")
        ax.grid(axis="x")
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

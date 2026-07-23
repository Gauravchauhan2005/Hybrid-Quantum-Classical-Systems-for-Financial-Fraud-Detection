"""
explainability.py — Fixed v7
Fix: SHAP TreeExplainer needs feature_perturbation="tree_path_dependent"
for XGBoost models (avoids categorical split NotImplementedError).
"""

import matplotlib
matplotlib.use("Agg")

import warnings
from typing import List, Optional
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import shap

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import IMAGE_DIR, RANDOM_STATE

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PURPLE   = "#7F77DD"
TEAL     = "#1D9E75"
CORAL    = "#D85A30"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,
})


class ExplainabilityModule:
    """
    SHAP-based explainability for tree and linear models.

    Parameters
    ----------
    model        : fitted sklearn / XGBoost / LightGBM estimator
    feature_names: list of str
    model_type   : 'tree' | 'linear' | 'kernel'
    random_state : int
    """

    def __init__(
        self,
        model,
        feature_names: List[str],
        model_type:    str = "tree",
        random_state:  int = RANDOM_STATE,
    ) -> None:
        self.model         = model
        self.feature_names = feature_names
        self.model_type    = model_type
        self.random_state  = random_state
        self.explainer     = None
        self.shap_values   = None
        self._X_bg:  Optional[np.ndarray] = None
        self._X_sub: Optional[np.ndarray] = None

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, X_background: np.ndarray, n_bg: int = 100) -> "ExplainabilityModule":
        """Build SHAP explainer using a background / reference dataset."""
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X_background), min(n_bg, len(X_background)), replace=False)
        self._X_bg = X_background[idx]

        print(f"[Explainability] Building {self.model_type} SHAP explainer …")

        if self.model_type == "tree":
            # feature_perturbation="tree_path_dependent" avoids the
            # "Categorical split not yet supported" error in newer SHAP versions.
            self.explainer = shap.TreeExplainer(
                self.model,
                feature_perturbation="tree_path_dependent",
            )
        elif self.model_type == "linear":
            self.explainer = shap.LinearExplainer(self.model, self._X_bg)
        else:
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba,
                shap.kmeans(self._X_bg, 10),
            )
        return self

    # ── Compute ───────────────────────────────────────────────────────────────
    def compute(self, X: np.ndarray, max_samples: int = 300) -> np.ndarray:
        """
        Compute SHAP values for X (sub-sampled if large).
        Returns array shape (n_samples, n_features).
        """
        assert self.explainer is not None, "Call fit() first."
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), min(max_samples, len(X)), replace=False)
        self._X_sub = X[idx]

        print(f"[Explainability] Computing SHAP values for {len(self._X_sub)} samples …")
        raw = self.explainer.shap_values(self._X_sub)

        # Handle all possible return shapes from different SHAP versions
        if isinstance(raw, list):
            sv = np.array(raw[1])          # old API: list[class0, class1]
        elif isinstance(raw, np.ndarray):
            if raw.ndim == 3:
                sv = raw[:, :, 1]          # new API: (n, features, n_classes)
            else:
                sv = raw                   # (n, features)
        else:
            sv = np.array(raw)

        self.shap_values = sv
        return self.shap_values

    # ── Master plotter ────────────────────────────────────────────────────────
    def plot_all(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        max_samples: int = 300,
        save: bool = True,
    ) -> None:
        self.compute(X, max_samples)
        self.plot_summary_bar(save)
        self.plot_beeswarm(save)
        self.plot_waterfall(0, save)
        self.plot_waterfall_fraud(y, save)
        self.plot_force(0, save)
        self.plot_dependence_plots(save)
        self.plot_interaction_heatmap(save)
        print(f"[Explainability] ✓ All SHAP plots saved to {IMAGE_DIR}")

    # ── Global: Bar ───────────────────────────────────────────────────────────
    def plot_summary_bar(self, save: bool = True) -> None:
        mean_shap = np.abs(self.shap_values).mean(axis=0)
        order     = np.argsort(mean_shap)
        names     = [self.feature_names[i] for i in order]

        fig, ax = plt.subplots(figsize=(9, max(5, len(names) * 0.45)))
        bars = ax.barh(names, mean_shap[order], color=PURPLE, edgecolor="#111", alpha=0.85)
        for bar in bars[-3:]:
            bar.set_color(CORAL)
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Global Feature Importance (SHAP)", fontsize=13)
        ax.grid(axis="x")
        plt.tight_layout()
        self._save(fig, "shap_01_global_bar.png", save)

    # ── Global: Beeswarm ──────────────────────────────────────────────────────
    def plot_beeswarm(self, save: bool = True) -> None:
        try:
            shap.summary_plot(
                self.shap_values, self._X_sub,
                feature_names=self.feature_names,
                show=False, plot_type="dot",
                max_display=20, plot_size=None,
            )
            fig = plt.gcf()
            fig.patch.set_facecolor(BG_COLOR)
            plt.title("SHAP Beeswarm", fontsize=12, color="white")
            plt.tight_layout()
            self._save(fig, "shap_02_beeswarm.png", save)
        except Exception as e:
            print(f"  [Warning] Beeswarm failed: {e}")
            plt.close("all")

    # ── Local: Waterfall ──────────────────────────────────────────────────────
    def plot_waterfall(self, sample_idx: int = 0, save: bool = True) -> None:
        try:
            ev = self.explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                ev = ev[1] if len(ev) > 1 else ev[0]
            exp = shap.Explanation(
                values=self.shap_values[sample_idx],
                base_values=float(ev),
                data=self._X_sub[sample_idx],
                feature_names=self.feature_names,
            )
            plt.figure(facecolor=BG_COLOR)
            shap.plots.waterfall(exp, show=False)
            fig = plt.gcf()
            fig.patch.set_facecolor(BG_COLOR)
            plt.title(f"SHAP Waterfall — Sample {sample_idx}", fontsize=12, color="white")
            plt.tight_layout()
            self._save(fig, f"shap_03_waterfall_{sample_idx}.png", save)
        except Exception as e:
            print(f"  [Warning] Waterfall plot failed: {e}")
            plt.close("all")

    def plot_waterfall_fraud(self, y: Optional[np.ndarray], save: bool = True) -> None:
        if y is None:
            return
        fraud_idx = np.where(y[:len(self._X_sub)] == 1)[0]
        if len(fraud_idx) == 0:
            return
        self.plot_waterfall(int(fraud_idx[0]), save)

    # ── Local: Force ──────────────────────────────────────────────────────────
    def plot_force(self, sample_idx: int = 0, save: bool = True) -> None:
        try:
            ev = self.explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                ev = ev[1] if len(ev) > 1 else ev[0]
            shap.initjs()
            shap.force_plot(
                float(ev),
                self.shap_values[sample_idx],
                self._X_sub[sample_idx],
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )
            fig = plt.gcf()
            fig.patch.set_facecolor(BG_COLOR)
            plt.tight_layout()
            self._save(fig, f"shap_04_force_{sample_idx}.png", save)
        except Exception as e:
            print(f"  [Warning] Force plot failed: {e}")
            plt.close("all")

    # ── Dependence Plots ──────────────────────────────────────────────────────
    def plot_dependence_plots(self, save: bool = True, n_features: int = 4) -> None:
        mean_shap = np.abs(self.shap_values).mean(axis=0)
        top_idx   = np.argsort(mean_shap)[-n_features:][::-1]

        fig, axes = plt.subplots(1, n_features, figsize=(n_features * 4, 4))
        if n_features == 1:
            axes = [axes]

        for ax, fi in zip(axes, top_idx):
            x_vals = self._X_sub[:, fi]
            s_vals = self.shap_values[:, fi]
            sc = ax.scatter(x_vals, s_vals, c=x_vals, cmap="coolwarm",
                            s=8, alpha=0.6, rasterized=True)
            ax.axhline(0, color="white", lw=0.8, ls="--")
            ax.set_xlabel(self.feature_names[fi])
            ax.set_ylabel("SHAP Value")
            ax.set_title(f"Dependence: {self.feature_names[fi]}", fontsize=10)
            ax.grid(True)
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

        plt.suptitle("SHAP Dependence Plots — Top Features", fontsize=12)
        plt.tight_layout()
        self._save(fig, "shap_05_dependence_plots.png", save)

    # ── Interaction Heatmap ───────────────────────────────────────────────────
    def plot_interaction_heatmap(self, save: bool = True) -> None:
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        outer    = np.outer(mean_abs, mean_abs)
        outer   /= outer.max() + 1e-9

        fig, ax = plt.subplots(
            figsize=(max(8, len(self.feature_names) * 0.55),
                     max(6, len(self.feature_names) * 0.5)))
        im = ax.imshow(outer, cmap="magma", aspect="auto")
        ax.set_xticks(range(len(self.feature_names)))
        ax.set_yticks(range(len(self.feature_names)))
        ax.set_xticklabels(self.feature_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(self.feature_names, fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("SHAP Interaction Heatmap", fontsize=12)
        plt.tight_layout()
        self._save(fig, "shap_06_interaction_heatmap.png", save)

    @staticmethod
    def _save(fig: plt.Figure, filename: str, save: bool) -> None:
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close("all")

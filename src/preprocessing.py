"""
preprocessing.py
================
Phase 1 & 2 — EDA, cleaning, scaling, train/test split, class balancing.

NOTE: matplotlib.use("Agg") is set here as a safety measure.
main.py also sets it first, but this guards against importing
preprocessing standalone (e.g. in notebooks or tests).
"""

# ── Force non-interactive backend before any pyplot import ───────────────────
import matplotlib
matplotlib.use("Agg")
# ─────────────────────────────────────────────────────────────────────────────

import time
import warnings
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler, PowerTransformer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import NearMiss, RandomUnderSampler
from imblearn.combine import SMOTETomek

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATASET_PATH, TARGET_COLUMN, RANDOM_STATE,
    TEST_SIZE, N_SPLITS_CV, IMAGE_DIR, SCALER_TYPE,
)

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

PALETTE   = {"normal": "#1D9E75", "fraud": "#D85A30"}
BG_COLOR  = "#0F1117"
TEXT_COLOR = "#FAFAFA"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  TEXT_COLOR,
    "xtick.color":      TEXT_COLOR,
    "ytick.color":      TEXT_COLOR,
    "text.color":       TEXT_COLOR,
    "grid.color":       "#333",
    "grid.alpha":       0.4,
})


class DataPreprocessor:
    """
    End-to-end preprocessing for the Credit Card Fraud dataset.
    """

    def __init__(
        self,
        dataset_path: Path = DATASET_PATH,
        scaler_type:  str  = SCALER_TYPE,
        random_state: int  = RANDOM_STATE,
    ) -> None:
        self.dataset_path = dataset_path
        self.scaler_type  = scaler_type
        self.random_state = random_state
        self.df:        Optional[pd.DataFrame] = None
        self.df_clean:  Optional[pd.DataFrame] = None
        self.scaler     = self._build_scaler(scaler_type)
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.feature_names: list = []

    @staticmethod
    def _build_scaler(scaler_type: str):
        mapping = {
            "robust":   RobustScaler(),
            "standard": StandardScaler(),
            "power":    PowerTransformer(method="yeo-johnson"),
        }
        if scaler_type not in mapping:
            raise ValueError(f"Unknown scaler '{scaler_type}'.")
        return mapping[scaler_type]

    # ── Load ──────────────────────────────────────────────────────────────────
    def load_data(self, path: Optional[Path] = None) -> pd.DataFrame:
        p = path or self.dataset_path
        if Path(p).exists():
            self.df = pd.read_csv(p)
            print(f"[DataPreprocessor] Loaded {len(self.df):,} rows from {p}")
        else:
            print("[DataPreprocessor] Dataset not found — generating synthetic data for demo.")
            self.df = self._generate_synthetic()
        return self.df

    def _generate_synthetic(self, n_normal: int = 10000, n_fraud: int = 172) -> pd.DataFrame:
        rng = np.random.RandomState(self.random_state)
        n   = n_normal + n_fraud
        data = {"Time": np.sort(rng.uniform(0, 172800, n))}
        for i in range(1, 29):
            data[f"V{i}"] = rng.randn(n)
        data["Amount"] = np.abs(rng.lognormal(3, 1.5, n))
        labels = np.zeros(n, dtype=int)
        labels[-n_fraud:] = 1
        rng.shuffle(labels)
        data[TARGET_COLUMN] = labels
        fraud_idx = np.where(data[TARGET_COLUMN] == 1)[0]
        data["V1"][fraud_idx]  -= 3
        data["V4"][fraud_idx]  += 4
        data["V14"][fraud_idx] -= 5
        data["Amount"][fraud_idx] *= 0.3
        return pd.DataFrame(data)

    # ── EDA ───────────────────────────────────────────────────────────────────
    def run_eda(self, save: bool = True) -> Dict:
        assert self.df is not None, "Call load_data() first."
        stats = {}
        df    = self.df

        print("\n[EDA] ─── Basic Info ───────────────────────────────────")
        print(f"  Shape          : {df.shape}")
        print(f"  Missing values : {df.isnull().sum().sum()}")
        print(f"  Dtypes         : {df.dtypes.value_counts().to_dict()}")
        fraud_count  = df[TARGET_COLUMN].sum()
        normal_count = len(df) - fraud_count
        fraud_pct    = fraud_count / len(df) * 100
        print(f"  Fraud cases    : {fraud_count} ({fraud_pct:.4f}%)")
        stats.update({"n_samples": len(df), "n_fraud": int(fraud_count),
                      "fraud_pct": float(fraud_pct),
                      "missing":   int(df.isnull().sum().sum())})

        v_cols = [c for c in df.columns if c.startswith("V")]

        # 1. Class distribution
        fig, ax = plt.subplots(figsize=(7, 4))
        counts = [normal_count, fraud_count]
        bars   = ax.bar(["Normal", "Fraud"], counts,
                        color=[PALETTE["normal"], PALETTE["fraud"]],
                        edgecolor="#222", width=0.5)
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(counts)*0.01,
                    f"{c:,}", ha="center", va="bottom", fontsize=11)
        ax.set_title("Class Distribution", fontsize=14, pad=12)
        ax.set_ylabel("Count"); ax.set_yscale("log"); ax.grid(axis="y")
        self._save(fig, "01_class_distribution.png", save)

        # 2. Fraud ratio donut (plotly)
        fig_p = px.pie(names=["Normal", "Fraud"], values=[normal_count, fraud_count],
                       color_discrete_sequence=[PALETTE["normal"], PALETTE["fraud"]],
                       hole=0.55, title="Fraud vs Normal Ratio")
        fig_p.update_layout(template="plotly_dark")
        if save:
            try:
                fig_p.write_image(str(IMAGE_DIR / "02_fraud_ratio.png"))
            except Exception:
                pass   # kaleido optional

        # 3. Amount distribution
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, color, name in [(0, PALETTE["normal"], "Normal"),
                                    (1, PALETTE["fraud"],  "Fraud")]:
            subset = df[df[TARGET_COLUMN] == label]["Amount"]
            ax.hist(subset, bins=80, alpha=0.7, color=color,
                    label=f"{name} (n={len(subset):,})", density=True)
        ax.set_xlim(0, df["Amount"].quantile(0.995))
        ax.set_title("Transaction Amount Distribution", fontsize=13)
        ax.set_xlabel("Amount ($)"); ax.set_ylabel("Density")
        ax.legend(); ax.grid(True)
        self._save(fig, "03_amount_distribution.png", save)

        # 4. Amount boxplot
        fig, ax = plt.subplots(figsize=(7, 4))
        groups = [df[df[TARGET_COLUMN] == g]["Amount"].values for g in [0, 1]]
        bp = ax.boxplot(groups, labels=["Normal", "Fraud"], patch_artist=True,
                        medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], [PALETTE["normal"], PALETTE["fraud"]]):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        ax.set_title("Amount by Class (Boxplot)", fontsize=13)
        ax.set_ylabel("Amount ($)"); ax.set_yscale("log"); ax.grid(axis="y")
        self._save(fig, "04_amount_boxplot.png", save)

        # 5. Time distribution
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for label, color, name, ax in [(0, PALETTE["normal"], "Normal", axes[0]),
                                        (1, PALETTE["fraud"],  "Fraud",  axes[1])]:
            data = df[df[TARGET_COLUMN] == label]["Time"] / 3600
            ax.hist(data, bins=48, color=color, alpha=0.85, edgecolor="#111")
            ax.set_title(f"Time of {name} Transactions", fontsize=12)
            ax.set_xlabel("Hour (approx.)"); ax.set_ylabel("Count"); ax.grid(True)
        plt.tight_layout()
        self._save(fig, "05_time_distribution.png", save)

        # 6. Correlation heatmap
        corr = df[v_cols + ["Amount", TARGET_COLUMN]].corr()
        fig, ax = plt.subplots(figsize=(16, 13))
        mask = np.zeros_like(corr, dtype=bool)
        mask[np.triu_indices_from(mask)] = True
        sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                    linewidths=0.3, annot=False, ax=ax,
                    cbar_kws={"shrink": 0.7})
        ax.set_title("Feature Correlation Heatmap", fontsize=14)
        plt.tight_layout()
        self._save(fig, "06_correlation_heatmap.png", save)

        # 7. Correlation with target
        target_corr = corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values()
        fig, ax     = plt.subplots(figsize=(9, 7))
        colors_bar  = [PALETTE["fraud"] if v > 0 else PALETTE["normal"]
                       for v in target_corr]
        ax.barh(target_corr.index, target_corr.values,
                color=colors_bar, edgecolor="#222")
        ax.axvline(0, color="white", lw=0.8)
        ax.set_title("Feature Correlation with Fraud Label", fontsize=13)
        ax.set_xlabel("Pearson Correlation"); ax.grid(axis="x")
        plt.tight_layout()
        self._save(fig, "07_target_correlation.png", save)
        stats["top_corr_features"] = (target_corr.abs()
                                      .sort_values(ascending=False)
                                      .head(10).index.tolist())

        # 8. PCA 2-D scatter
        from sklearn.preprocessing import StandardScaler as SS
        X_pca = SS().fit_transform(df[v_cols + ["Amount"]].fillna(0).values)
        pca   = PCA(n_components=2, random_state=self.random_state)
        X_2d  = pca.fit_transform(X_pca)
        fig, ax = plt.subplots(figsize=(9, 6))
        for label, color, name in [(0, PALETTE["normal"], "Normal"),
                                    (1, PALETTE["fraud"],  "Fraud")]:
            idx = df[TARGET_COLUMN] == label
            ax.scatter(X_2d[idx, 0], X_2d[idx, 1], c=color,
                       s=4 if label == 0 else 20,
                       alpha=0.3 if label == 0 else 0.8,
                       label=name, rasterized=True)
        ax.set_title(
            f"PCA 2-D  (Var explained: {pca.explained_variance_ratio_.sum():.1%})",
            fontsize=13)
        ax.set_xlabel("PC-1"); ax.set_ylabel("PC-2")
        ax.legend(markerscale=3); ax.grid(True)
        self._save(fig, "08_pca_2d.png", save)

        # 9. V-feature distributions
        top_v = target_corr.abs().sort_values(ascending=False).head(12).index.tolist()
        fig, axes = plt.subplots(3, 4, figsize=(16, 10))
        axes = axes.ravel()
        for i, col in enumerate(top_v):
            for label, color, name in [(0, PALETTE["normal"], "Normal"),
                                        (1, PALETTE["fraud"],  "Fraud")]:
                axes[i].hist(df[df[TARGET_COLUMN] == label][col],
                             bins=50, alpha=0.65, color=color,
                             label=name, density=True)
            axes[i].set_title(col, fontsize=10); axes[i].grid(True)
        axes[0].legend(fontsize=8)
        plt.suptitle("Top Feature Distributions: Normal vs Fraud",
                     fontsize=14, y=1.01)
        plt.tight_layout()
        self._save(fig, "09_feature_distributions.png", save)

        # 10. Outlier detection
        iso      = IsolationForest(contamination=0.01,
                                   random_state=self.random_state)
        iso_pred = iso.fit_predict(df[v_cols])
        lof      = LocalOutlierFactor(contamination=0.01)
        lof_pred = lof.fit_predict(df[v_cols])
        stats["iso_outliers"] = int((iso_pred == -1).sum())
        stats["lof_outliers"] = int((lof_pred == -1).sum())
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, pred, name in [(axes[0], iso_pred, "IsolationForest"),
                                (axes[1], lof_pred, "LocalOutlierFactor")]:
            c = np.where(pred == -1, PALETTE["fraud"], PALETTE["normal"])
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c=c, s=3, alpha=0.4, rasterized=True)
            ax.set_title(f"Outliers: {name}", fontsize=12)
            ax.set_xlabel("PC-1"); ax.set_ylabel("PC-2")
        plt.tight_layout()
        self._save(fig, "10_outlier_detection.png", save)

        # 11. Violin plots
        top4 = target_corr.abs().sort_values(ascending=False).head(4).index.tolist()
        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        for ax, col in zip(axes, top4):
            data  = [df[df[TARGET_COLUMN] == 0][col].values,
                     df[df[TARGET_COLUMN] == 1][col].values]
            parts = ax.violinplot(data, positions=[0, 1], showmedians=True)
            for i, pc in enumerate(parts["bodies"]):
                pc.set_facecolor([PALETTE["normal"], PALETTE["fraud"]][i])
                pc.set_alpha(0.75)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Normal", "Fraud"])
            ax.set_title(col, fontsize=11); ax.grid(axis="y")
        plt.suptitle("Violin Plots — Top Discriminating Features", fontsize=13)
        plt.tight_layout()
        self._save(fig, "11_violin_plots.png", save)

        # 12. Cumulative PCA variance
        pca_full = PCA(random_state=self.random_state).fit(X_pca)
        cum_var  = np.cumsum(pca_full.explained_variance_ratio_)
        fig, ax  = plt.subplots(figsize=(9, 5))
        ax.plot(range(1, len(cum_var)+1), cum_var*100,
                color=PALETTE["normal"], lw=2, marker="o", markersize=4)
        ax.axhline(95, color=PALETTE["fraud"], ls="--", lw=1.5, label="95%")
        ax.axhline(99, color="#7F77DD",        ls="--", lw=1.5, label="99%")
        ax.set_xlabel("Number of Components")
        ax.set_ylabel("Cumulative Variance Explained (%)")
        ax.set_title("PCA — Cumulative Explained Variance", fontsize=13)
        ax.legend(); ax.grid(True)
        self._save(fig, "12_pca_variance.png", save)

        # 13. Fraud amount histogram
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(df[df[TARGET_COLUMN] == 1]["Amount"], bins=60,
                color=PALETTE["fraud"], edgecolor="#111", alpha=0.85)
        ax.set_title("Fraud Transaction Amount Distribution", fontsize=13)
        ax.set_xlabel("Amount ($)"); ax.set_ylabel("Count"); ax.grid(True)
        self._save(fig, "13_fraud_amount.png", save)

        # 14. Hourly fraud rate
        df_time       = df.copy()
        df_time["hour"] = (df_time["Time"] / 3600).astype(int) % 24
        hourly        = df_time.groupby("hour")[TARGET_COLUMN].mean() * 100
        fig, ax       = plt.subplots(figsize=(11, 4))
        ax.bar(hourly.index, hourly.values,
               color=PALETTE["fraud"], edgecolor="#111", alpha=0.85)
        ax.set_xlabel("Hour of Day"); ax.set_ylabel("Fraud Rate (%)")
        ax.set_title("Hourly Fraud Rate", fontsize=13); ax.grid(axis="y")
        self._save(fig, "14_hourly_fraud_rate.png", save)

        # 15. Missing values heatmap
        fig, ax = plt.subplots(figsize=(14, 3))
        sns.heatmap(df.isnull().T, cbar=False, ax=ax,
                    cmap="YlOrRd", xticklabels=False)
        ax.set_title("Missing Values Heatmap", fontsize=12)
        plt.tight_layout()
        self._save(fig, "15_missing_values.png", save)

        # 16. Descriptor stats (plotly table)
        desc    = df.describe().round(3)
        fig_tbl = go.Figure(data=[go.Table(
            header=dict(values=["Statistic"] + list(desc.columns[:8]),
                        fill_color="#26215C",
                        font=dict(color="white", size=11), align="left"),
            cells=dict(values=[desc.index.tolist()] +
                               [desc[c].tolist() for c in desc.columns[:8]],
                       fill_color="#0F1117",
                       font=dict(color="#ccc",   size=10), align="left"),
        )])
        fig_tbl.update_layout(template="plotly_dark",
                              title="Descriptive Statistics (first 8 features)")
        if save:
            try:
                fig_tbl.write_image(str(IMAGE_DIR / "16_descriptive_stats.png"))
            except Exception:
                pass

        # 17. Pairplot top-3 features
        top3     = target_corr.abs().sort_values(ascending=False).head(3).index.tolist()
        pair_df  = df[top3 + [TARGET_COLUMN]].copy()
        pair_df[TARGET_COLUMN] = pair_df[TARGET_COLUMN].map({0: "Normal", 1: "Fraud"})
        pair_fig = sns.pairplot(
            pair_df, hue=TARGET_COLUMN,
            palette={"Normal": PALETTE["normal"], "Fraud": PALETTE["fraud"]},
            plot_kws={"alpha": 0.3, "s": 8}, diag_kind="kde",
        )
        pair_fig.fig.suptitle("Pairplot — Top Discriminating Features",
                              y=1.02, fontsize=13)
        if save:
            pair_fig.savefig(str(IMAGE_DIR / "17_pairplot.png"), dpi=90,
                             bbox_inches="tight", facecolor=BG_COLOR)
        plt.close("all")

        # 18. V14 distribution
        fig, ax = plt.subplots(figsize=(9, 4))
        for label, color, name in [(0, PALETTE["normal"], "Normal"),
                                    (1, PALETTE["fraud"],  "Fraud")]:
            ax.hist(df[df[TARGET_COLUMN] == label]["V14"],
                    bins=80, density=True, alpha=0.55, color=color, label=name)
        ax.set_title("V14 — Key Fraud Discriminator", fontsize=13)
        ax.set_xlabel("V14"); ax.set_ylabel("Density")
        ax.legend(); ax.grid(True)
        self._save(fig, "18_v14_distribution.png", save)

        # 19. 3-D PCA scatter (plotly)
        pca3  = PCA(n_components=3, random_state=self.random_state)
        X_3d  = pca3.fit_transform(X_pca)
        df_3d = pd.DataFrame(X_3d, columns=["PC1", "PC2", "PC3"])
        df_3d["Class"] = df[TARGET_COLUMN].map({0: "Normal", 1: "Fraud"}).values
        fig_3d = px.scatter_3d(
            df_3d, x="PC1", y="PC2", z="PC3", color="Class",
            color_discrete_map={"Normal": PALETTE["normal"],
                                "Fraud":  PALETTE["fraud"]},
            opacity=0.5, title="PCA 3-D Projection",
        )
        fig_3d.update_layout(template="plotly_dark")
        if save:
            try:
                fig_3d.write_image(str(IMAGE_DIR / "19_pca_3d.png"))
            except Exception:
                pass

        # 20. Feature variance
        variances = df[v_cols + ["Amount"]].var().sort_values(ascending=False)
        fig, ax   = plt.subplots(figsize=(14, 4))
        ax.bar(variances.index, variances.values,
               color=PALETTE["normal"], edgecolor="#111", alpha=0.85)
        ax.set_title("Feature Variance", fontsize=13)
        ax.set_xlabel("Feature"); ax.set_ylabel("Variance")
        ax.set_yscale("log"); ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y")
        plt.tight_layout()
        self._save(fig, "20_feature_variance.png", save)

        print(f"\n[EDA] ✓ 20 visualisations saved to {IMAGE_DIR}")
        return stats

    # ── Cleaning ──────────────────────────────────────────────────────────────
    def clean(self) -> pd.DataFrame:
        assert self.df is not None
        df     = self.df.copy()
        before = len(df)
        df.drop_duplicates(inplace=True)
        df.dropna(inplace=True)
        print(f"[Preprocessing] Removed {before - len(df):,} duplicate/null rows; "
              f"{len(df):,} remain.")
        self.df_clean = df
        return df

    # ── Scaling ───────────────────────────────────────────────────────────────
    def scale(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        df = df if df is not None else (self.df_clean or self.df)
        df = df.copy()
        df["scaled_amount"] = self.scaler.fit_transform(df[["Amount"]])
        df["scaled_time"]   = StandardScaler().fit_transform(df[["Time"]])
        df.drop(["Amount", "Time"], axis=1, inplace=True)
        return df

    # ── Split ─────────────────────────────────────────────────────────────────
    def split(
        self,
        df: Optional[pd.DataFrame] = None,
        test_size: float = TEST_SIZE,
    ) -> Tuple:
        df = df if df is not None else (self.df_clean or self.df)
        y  = df[TARGET_COLUMN]
        X  = df.drop(columns=[TARGET_COLUMN])
        self.feature_names = list(X.columns)
        (self.X_train, self.X_test,
         self.y_train, self.y_test) = train_test_split(
            X.values, y.values,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )
        print(f"[Preprocessing] Train: {len(self.X_train):,} | "
              f"Test: {len(self.X_test):,}")
        print(f"  Train fraud rate: {self.y_train.mean():.4%}  |  "
              f"Test fraud rate: {self.y_test.mean():.4%}")
        return self.X_train, self.X_test, self.y_train, self.y_test

    def get_kfold(self) -> StratifiedKFold:
        return StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True,
                               random_state=self.random_state)

    # ── Balancing ─────────────────────────────────────────────────────────────
    def balance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        strategy: str = "smote",
    ) -> Tuple[np.ndarray, np.ndarray]:
        samplers = {
            "smote":        SMOTE(random_state=self.random_state),
            "adasyn":       ADASYN(random_state=self.random_state),
            "nearmiss":     NearMiss(version=2),
            "random_under": RandomUnderSampler(random_state=self.random_state),
            "smotetomek":   SMOTETomek(random_state=self.random_state),
        }
        if strategy not in samplers:
            raise ValueError(f"Unknown strategy '{strategy}'.")
        t0         = time.time()
        X_res, y_res = samplers[strategy].fit_resample(X, y)
        print(f"[Balancing] {strategy}: {len(y):,} → {len(y_res):,} samples "
              f"(fraud rate: {y_res.mean():.4%}) [{time.time()-t0:.1f}s]")
        return X_res, y_res

    def compare_sampling_methods(
        self,
        X: np.ndarray,
        y: np.ndarray,
        strategies: Optional[list] = None,
    ) -> pd.DataFrame:
        strategies = strategies or ["smote", "adasyn", "nearmiss",
                                    "random_under", "smotetomek"]
        rows = []
        for s in strategies:
            try:
                X_res, y_res = self.balance(X, y, strategy=s)
                rows.append({
                    "Strategy":       s,
                    "Total Samples":  len(y_res),
                    "Fraud Samples":  int(y_res.sum()),
                    "Normal Samples": int((y_res == 0).sum()),
                    "Fraud Rate (%)": round(y_res.mean() * 100, 2),
                })
            except Exception as e:
                print(f"  [Warning] {s} failed: {e}")
        return pd.DataFrame(rows)

    @staticmethod
    def _save(fig: plt.Figure, filename: str, save: bool) -> None:
        if save:
            fig.savefig(str(IMAGE_DIR / filename), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

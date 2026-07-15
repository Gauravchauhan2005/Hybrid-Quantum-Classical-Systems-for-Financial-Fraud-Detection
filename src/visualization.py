"""
visualization.py
================
Shared plotting utilities used across all phases.
Keeps chart styling consistent project-wide.

Usage
-----
    from src.visualization import plot_metric_table, plot_model_radar, save_fig
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import IMAGE_DIR

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PALETTE  = ["#7F77DD", "#1D9E75", "#D85A30", "#EF9F27",
            "#E87BA4", "#5DCAA5", "#AFA9EC", "#888780"]

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,            "font.size": 11,
})


# ─── Helpers ──────────────────────────────────────────────────────────────────

def save_fig(fig: plt.Figure, filename: str, dpi: int = 100) -> Path:
    path = IMAGE_DIR / filename
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    return path


def plot_metric_table(
    df: pd.DataFrame,
    title: str = "Model Scorecard",
    filename: str = "scorecard.png",
    save: bool = True,
) -> plt.Figure:
    """
    Render a styled DataFrame as a matplotlib table.
    Highlights the best value in each numeric column.
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    fig, ax = plt.subplots(figsize=(max(10, len(df.columns) * 1.4), max(4, len(df) * 0.6 + 1)))
    ax.axis("off")

    cell_colors = [["#1A1D2E"] * len(df.columns)] * len(df)
    for ci, col in enumerate(df.columns):
        if col in numeric_cols:
            best_row = df[col].idxmax()
            cell_colors[best_row][ci] = "#1A3A2A"

    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
        cellColours=cell_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333")
        if row == 0:
            cell.set_facecolor("#26215C")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_text_props(color="#FAFAFA")

    ax.set_title(title, fontsize=13, pad=8)
    plt.tight_layout()
    if save:
        save_fig(fig, filename)
    return fig


def plot_model_radar(
    models: List[str],
    metrics: Dict[str, List[float]],
    title: str = "Performance Radar",
    filename: str = "radar.png",
    save: bool = True,
) -> go.Figure:
    """
    Plotly radar chart comparing model performance across multiple metrics.
    """
    categories = list(metrics.keys())
    fig = go.Figure()

    for i, model in enumerate(models):
        vals = [metrics[cat][i] for cat in categories]
        vals += [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=categories + [categories[0]],
            fill="toself",
            name=model,
            line_color=PALETTE[i % len(PALETTE)],
            opacity=0.65,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template="plotly_dark",
        title=title,
        font=dict(color="white"),
    )
    if save:
        fig.write_image(str(IMAGE_DIR / filename))
    return fig


def plot_feature_correlation_with_target(
    df: pd.DataFrame,
    target_col: str = "Class",
    top_n: int = 20,
    filename: str = "target_corr.png",
    save: bool = True,
) -> plt.Figure:
    corr = df.corr()[target_col].drop(target_col).sort_values()
    top = pd.concat([corr.head(top_n // 2), corr.tail(top_n // 2)])
    colors = ["#D85A30" if v > 0 else "#1D9E75" for v in top]

    fig, ax = plt.subplots(figsize=(9, max(5, len(top) * 0.45)))
    ax.barh(top.index, top.values, color=colors, edgecolor="#111", alpha=0.85)
    ax.axvline(0, color="white", lw=0.8)
    ax.set_xlabel("Pearson Correlation with Target")
    ax.set_title(f"Feature Correlation with {target_col}", fontsize=13)
    ax.grid(axis="x")
    plt.tight_layout()
    if save:
        save_fig(fig, filename)
    return fig


def plot_confusion_matrix_styled(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    filename: str = "cm.png",
    save: bool = True,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["Normal", "Fraud"]
    cm_pct = cm.astype(float) / cm.sum() * 100
    annot = np.array([[f"{v:.1f}%\n({c})" for v, c in zip(rp, rc)]
                      for rp, rc in zip(cm_pct, cm)])
    sns.heatmap(cm, annot=annot, fmt="", ax=ax, cmap="magma",
                cbar=True, xticklabels=labels, yticklabels=labels,
                linewidths=1, linecolor="#222")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    if save:
        save_fig(fig, filename)
    return fig


def plot_probability_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    filename: str = "calibration.png",
    save: bool = True,
) -> plt.Figure:
    from sklearn.calibration import calibration_curve
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "w--", lw=1.2, label="Perfect")
    ax.plot(mean_pred, frac_pos, lw=2, marker="o", ms=6,
            color="#7F77DD", label=model_name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Curve — {model_name}", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True)
    plt.tight_layout()
    if save:
        save_fig(fig, filename)
    return fig

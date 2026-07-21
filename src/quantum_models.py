"""
quantum_models.py — Fixed v5
Stratified subsampling guarantees fraud in both train AND test subsets.
n_train_max reduced 300→200 to cut QSVM time from ~15min to ~3-4min.
"""
import matplotlib
matplotlib.use("Agg")

import time, warnings
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix,
)

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RANDOM_STATE, QUANTUM_FEATURE_COUNTS, DEFAULT_QUANTUM_FEATURES,
    QUANTUM_REPS, IMAGE_DIR, MODEL_DIR,
)

warnings.filterwarnings("ignore")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BG_COLOR = "#0F1117"
PURPLE   = "#7F77DD"
TEAL     = "#1D9E75"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR,
    "axes.edgecolor": "#444", "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA", "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA", "grid.color": "#333", "grid.alpha": 0.4,
})

# ── Qiskit imports ────────────────────────────────────────────────────────────
HAS_QISKIT = False
ZZFeatureMap = PauliFeatureMap = ZFeatureMap = None
FidelityQuantumKernel = QSVC = None

try:
    from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap, ZFeatureMap
    try:
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC
        HAS_QISKIT = True
        print("[QuantumModels] ✓ Qiskit + qiskit-machine-learning detected.")
    except ImportError:
        try:
            from qiskit_machine_learning.kernels import QuantumKernel as FidelityQuantumKernel
            from qiskit_machine_learning.algorithms import QSVC
            HAS_QISKIT = True
            print("[QuantumModels] ✓ Qiskit (legacy ML API) detected.")
        except ImportError:
            print("[QuantumModels] WARNING: qiskit-machine-learning not importable.")
except ImportError:
    print("[QuantumModels] WARNING: Qiskit not found. Using RBF-SVM surrogate.")

try:
    import pylatexenc
    HAS_PYLATEXENC = True
except ImportError:
    HAS_PYLATEXENC = False


def _hex_alpha(hex_color: str, alpha_hex: str = "44") -> str:
    """Expand 3-char hex to 6-char before appending alpha, preventing #88844."""
    c = hex_color.lstrip("#")
    if len(c) == 3:
        c = c[0]*2 + c[1]*2 + c[2]*2
    elif len(c) != 6:
        c = c[:6].ljust(6, "0")
    return f"#{c}{alpha_hex}"


def _stratified_subsample(X, y, n_total, min_fraud, rng):
    """
    Subsample to n_total rows, guaranteeing at least min_fraud fraud rows.

    KEY FIX: The real test set has 0.17% fraud (95/56746).
    A random draw of 200 rows has ~70% chance of ZERO fraud.
    This function forces min_fraud fraud rows into every subset.
    """
    idx_f = np.where(y == 1)[0]
    idx_n = np.where(y == 0)[0]
    n_f   = min(len(idx_f), min_fraud)
    n_n   = min(len(idx_n), max(0, n_total - n_f))
    parts = []
    if n_f > 0:
        parts.append(rng.choice(idx_f, n_f, replace=False))
    if n_n > 0:
        parts.append(rng.choice(idx_n, n_n, replace=False))
    chosen = np.concatenate(parts).astype(int)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


class QuantumModelSuite:
    def __init__(self, n_qubits=DEFAULT_QUANTUM_FEATURES,
                 reps=QUANTUM_REPS, random_state=RANDOM_STATE):
        self.n_qubits     = n_qubits
        self.reps         = reps
        self.random_state = random_state
        self._scaler      = MinMaxScaler(feature_range=(0, np.pi))
        self.feature_maps: Dict = {}
        self.kernels:      Dict = {}
        self.trained_models: Dict = {}
        self.results_:   Dict = {}

    def build_feature_maps(self) -> Dict:
        if not HAS_QISKIT:
            self.feature_maps = {k: None for k in
                ["ZZFeatureMap", "PauliFeatureMap", "ZFeatureMap"]}
            print("[QuantumModels] Quantum unavailable — placeholders only.")
            return self.feature_maps
        print(f"[QuantumModels] Building feature maps for {self.n_qubits} qubits …")
        try:
            self.feature_maps = {
                "ZZFeatureMap":    ZZFeatureMap(feature_dimension=self.n_qubits, reps=self.reps),
                "PauliFeatureMap": PauliFeatureMap(feature_dimension=self.n_qubits, reps=self.reps, paulis=["Z","ZZ"]),
                "ZFeatureMap":     ZFeatureMap(feature_dimension=self.n_qubits, reps=self.reps),
            }
            print(f"  Built: {list(self.feature_maps.keys())}")
        except Exception as e:
            print(f"  [Warning] Feature map failed: {e}")
            self.feature_maps = {k: None for k in
                ["ZZFeatureMap", "PauliFeatureMap", "ZFeatureMap"]}
        return self.feature_maps

    def plot_circuits(self, save=True):
        for name, fm in self.feature_maps.items():
            if fm is None or not HAS_PYLATEXENC:
                if fm is not None:
                    print(f"  [Info] pip install pylatexenc for real circuit art ({name})")
                self._plot_circuit_schematic(save, name)
                continue
            try:
                fig = fm.decompose().draw(output="mpl", style="dark")
                fig.suptitle(f"{name} ({self.n_qubits}q, {self.reps} reps)", fontsize=12, color="white")
                fig.patch.set_facecolor(BG_COLOR)
                if save:
                    fig.savefig(str(IMAGE_DIR / f"qc_{name.lower()}.png"),
                                dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
                plt.close(fig)
            except Exception as e:
                print(f"  [Warning] Circuit draw failed ({name}): {e}")
                self._plot_circuit_schematic(save, name)

    def _plot_circuit_schematic(self, save, name="ZZFeatureMap"):
        n = self.n_qubits
        fig, ax = plt.subplots(figsize=(12, max(3, n * 0.8)))
        ax.set_xlim(0, 10); ax.set_ylim(-0.5, n - 0.5)
        ax.axis("off"); ax.set_facecolor(BG_COLOR); fig.patch.set_facecolor(BG_COLOR)

        for q in range(n):
            y = n - 1 - q
            ax.axhline(y=y, xmin=0.05, xmax=0.95, color="#555555", lw=1.5)
            ax.text(-0.15, y, f"q{q}", ha="right", va="center", color="#CCCCCC", fontsize=10)

        for gx, gl, gc in [(1.5,"H",PURPLE),(3.5,"Rz(θ)",PURPLE),(6.5,"ZZ",TEAL),(8.5,"M","#888888")]:
            face = _hex_alpha(gc, "44")
            gw = 0.85 if gl == "Rz(θ)" else 0.70
            for q in range(n):
                y = n - 1 - q
                ax.add_patch(mpatches.FancyBboxPatch(
                    (gx - gw/2, y - 0.275), gw, 0.55,
                    boxstyle="round,pad=0.05", facecolor=face, edgecolor=gc, linewidth=1.5))
                ax.text(gx, y, gl, ha="center", va="center", color=gc, fontsize=8, fontweight="bold")
            if gl == "ZZ":
                for q in range(n - 1):
                    y1, y2 = n-1-q, n-2-q
                    ax.plot([gx, gx], [y2+0.28, y1-0.28], color=TEAL, lw=1.5, zorder=3)
                    for yc in [y1, y2]:
                        ax.add_patch(plt.Circle((gx, yc), 0.07, color=TEAL, zorder=4))

        ax.set_title(f"Quantum Circuit — {name}  ({n}q, {self.reps} reps)",
                     fontsize=12, color="white", pad=14)
        if save:
            path = IMAGE_DIR / f"qc_{name.lower()}_schematic.png"
            fig.savefig(str(path), dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
            print(f"  [Info] Schematic saved: {path.name}")
        plt.close(fig)

    def compute_kernel_matrix(self, X, feature_map_name="ZZFeatureMap", n_samples=50):
        X_scaled = self._scaler.fit_transform(X[:n_samples])
        fm = self.feature_maps.get(feature_map_name)
        if not HAS_QISKIT or fm is None:
            from sklearn.metrics.pairwise import rbf_kernel
            K = rbf_kernel(X_scaled, gamma=0.5)
            self.kernels[feature_map_name] = K
            return K
        print(f"[QuantumModels] Computing kernel ({feature_map_name}, {n_samples} samples) …")
        t0 = time.time()
        try:
            K = FidelityQuantumKernel(feature_map=fm).evaluate(x_vec=X_scaled)
        except Exception as e:
            print(f"  [Warning] Kernel failed: {e}. RBF fallback.")
            from sklearn.metrics.pairwise import rbf_kernel
            K = rbf_kernel(X_scaled, gamma=0.5)
        print(f"  Kernel {K.shape}  [{time.time()-t0:.1f}s]")
        self.kernels[feature_map_name] = K
        return K

    def plot_kernel_matrix(self, X, feature_map_name="ZZFeatureMap", n_samples=50, save=True):
        K = self.compute_kernel_matrix(X, feature_map_name, n_samples)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        im = axes[0].imshow(K, cmap="magma", aspect="auto")
        axes[0].set_title(f"Quantum Kernel — {feature_map_name}", fontsize=12)
        axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Sample index")
        plt.colorbar(im, ax=axes[0], fraction=0.046)
        K2 = K[np.ix_(np.argsort(-K.diagonal()), np.argsort(-K.diagonal()))]
        im2 = axes[1].imshow(K2, cmap="magma", aspect="auto")
        axes[1].set_title("Sorted by Self-Similarity", fontsize=12)
        axes[1].set_xlabel("Sample index (sorted)")
        plt.colorbar(im2, ax=axes[1], fraction=0.046)
        plt.suptitle("Quantum Kernel Matrix Analysis", fontsize=14, y=1.01)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / f"qk_{feature_map_name.lower()}_matrix.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    def compare_kernels(self, X, n_samples=40, save=True):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, name in zip(axes, ["ZZFeatureMap","PauliFeatureMap","ZFeatureMap"]):
            K  = self.compute_kernel_matrix(X, name, n_samples)
            im = ax.imshow(K, cmap="magma", aspect="auto")
            ax.set_title(name, fontsize=11); ax.set_xlabel("Sample index")
            plt.colorbar(im, ax=ax, fraction=0.046)
        plt.suptitle("Quantum Kernel Comparison", fontsize=14, y=1.01)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / "qk_kernel_comparison.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    def train_qsvm(
        self,
        X_train, y_train, X_test, y_test,
        feature_map_name="ZZFeatureMap",
        n_train_max=200,       # 200 rows ≈ 3-4 min (was 300 ≈ 15 min)
        n_test_max=200,
        min_fraud_train=40,    # force at least 40 fraud rows in train
        min_fraud_test=40,     # force at least 40 fraud rows in test
                               # (raw test set is 0.17% fraud — random
                               #  draw of 200 rows has ~70% chance of 0 fraud)
    ) -> Dict:
        rng = np.random.RandomState(self.random_state)
        X_tr, y_tr = _stratified_subsample(X_train, y_train, n_train_max, min_fraud_train, rng)
        X_te, y_te = _stratified_subsample(X_test,  y_test,  n_test_max,  min_fraud_test,  rng)

        print(f"\n[QuantumModels] Training QSVM ({feature_map_name}, {self.n_qubits}q) …")
        print(f"  Train : {len(y_tr):>4,} rows  |  fraud: {y_tr.sum():>3}")
        print(f"  Test  : {len(y_te):>4,} rows  |  fraud: {y_te.sum():>3}")

        if y_tr.sum() == 0:
            print("  [Warning] No fraud in train — skipping QSVM."); return {}
        if y_te.sum() == 0:
            print("  [Warning] No fraud in test  — all metrics will be 0.")

        X_tr_s = self._scaler.fit_transform(X_tr)
        X_te_s = self._scaler.transform(X_te)

        t0 = time.time()
        fm = self.feature_maps.get(feature_map_name)
        try:
            if HAS_QISKIT and fm is not None:
                model = QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=fm))
                print("  Backend : real QSVC (quantum kernel)")
            else:
                model = SVC(kernel="rbf", C=1.0, probability=True,
                            class_weight="balanced", random_state=self.random_state)
                print("  Backend : RBF-SVM surrogate")

            model.fit(X_tr_s, y_tr)
            train_time = time.time() - t0

            y_pred = model.predict(X_te_s)
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_te_s)[:, 1]
            else:
                d = model.decision_function(X_te_s)
                y_prob = 1 / (1 + np.exp(-d))

            roc = roc_auc_score(y_te, y_prob) if y_te.sum() > 0 else 0.0
            metrics = {
                "Model":    f"QSVM ({feature_map_name})",
                "Accuracy": round(accuracy_score(y_te, y_pred), 4),
                "Precision":round(precision_score(y_te, y_pred, zero_division=0), 4),
                "Recall":   round(recall_score(y_te, y_pred, zero_division=0), 4),
                "F1":       round(f1_score(y_te, y_pred, zero_division=0), 4),
                "ROC AUC":  round(roc, 4),
                "MCC":      round(matthews_corrcoef(y_te, y_pred), 4),
                "Train Time (s)": round(train_time, 3),
                "Predict Time (s)": round(time.time()-t0, 4),
                "Confusion Matrix": confusion_matrix(y_te, y_pred),
                "n_train": len(y_tr), "n_test": len(y_te),
                "_y_prob": y_prob, "_y_te": y_te,
            }
            key = f"qsvm_{feature_map_name.lower()}"
            self.trained_models[key] = model
            self.results_[key]       = metrics

            print(f"  ✓ F1={metrics['F1']:.4f}  Precision={metrics['Precision']:.4f}  "
                  f"Recall={metrics['Recall']:.4f}  ROC={metrics['ROC AUC']:.4f}  [{train_time:.1f}s]")
            return metrics

        except Exception as exc:
            print(f"  [Error] QSVM failed: {exc}"); return {}

    def compare_qubit_counts(self, X_train, y_train, X_test, y_test, counts=None, save=True):
        counts = counts or QUANTUM_FEATURE_COUNTS
        rows   = []
        for q in counts:
            print(f"\n── {q} qubits ──────────────────────────────────────")
            self.n_qubits = q
            self.build_feature_maps()
            m = self.train_qsvm(X_train[:,:q], y_train, X_test[:,:q], y_test)
            if m:
                rows.append({"n_qubits": q, "F1": m["F1"], "Recall": m["Recall"],
                             "ROC AUC": m["ROC AUC"], "Train Time (s)": m["Train Time (s)"]})
        df = pd.DataFrame(rows)
        if not df.empty:
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            for ax, col, color in [(axes[0],"F1",PURPLE),(axes[1],"Recall",TEAL),(axes[2],"ROC AUC","#D85A30")]:
                ax.bar(df["n_qubits"].astype(str), df[col], color=color, edgecolor="#111", alpha=0.85)
                ax.set_xlabel("Qubits"); ax.set_ylabel(col); ax.set_title(col); ax.grid(axis="y")
            plt.suptitle("QSVM Performance vs Qubit Count", fontsize=13)
            plt.tight_layout()
            if save:
                fig.savefig(str(IMAGE_DIR/"qsvm_qubit_comparison.png"), dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
            plt.close(fig)
        return df

    def print_quantum_analysis(self):
        print("""
╔════════════════════════════════════════════════════════╗
║           QUANTUM KERNEL ANALYSIS (Phase 12)           ║
╚════════════════════════════════════════════════════════╝
🔬 k(x,x') = |⟨φ(x)|φ(x')⟩|²  — fidelity in Hilbert space
📐 ZZFeatureMap: H⊗n → ∏ exp(-i xᵢxⱼ ZᵢZⱼ) → 2ⁿ dim space
⚡ Advantages: exponential feature space, entanglement correlations
⚠️  NISQ limits: gate noise, ~30 qubit sim cap, no proven advantage yet
""")

    def save_qsvm(self, key="qsvm_zzfeaturemap"):
        if key not in self.trained_models:
            print(f"[QuantumModels] Key '{key}' not found."); return None
        path = MODEL_DIR / "qsvm.joblib"
        joblib.dump(self.trained_models[key], path)
        print(f"[QuantumModels] QSVM saved → {path}")
        return path

    def get_probabilities(self, key, X):
        model = self.trained_models[key]
        Xs    = self._scaler.transform(X)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(Xs)[:, 1]
        return 1 / (1 + np.exp(-model.decision_function(Xs)))

"""
quantum_models.py
=================
Phases 5–7 — Quantum Feature Maps, Kernel Computation, QSVM

Supports Qiskit 1.x + qiskit-machine-learning 0.7+
Falls back gracefully to RBF-SVM surrogate if quantum unavailable.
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
    "axes.edgecolor": "#444",     "axes.labelcolor": "#FAFAFA",
    "xtick.color": "#FAFAFA",     "ytick.color": "#FAFAFA",
    "text.color": "#FAFAFA",      "grid.color": "#333",
    "grid.alpha": 0.4,
})

# ─── Qiskit import (Qiskit 1.x paths) ────────────────────────────────────────
HAS_QISKIT = False
ZZFeatureMap = PauliFeatureMap = ZFeatureMap = None
FidelityQuantumKernel = QSVC = None

try:
    # Qiskit 1.x circuit library
    from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap, ZFeatureMap

    # qiskit-machine-learning 0.7+
    try:
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC
        HAS_QISKIT = True
        print("[QuantumModels] ✓ Qiskit + qiskit-machine-learning detected.")
    except ImportError:
        # Older qiskit-machine-learning (0.6.x)
        try:
            from qiskit_machine_learning.kernels import QuantumKernel as FidelityQuantumKernel  # type: ignore
            from qiskit_machine_learning.algorithms import QSVC
            HAS_QISKIT = True
            print("[QuantumModels] ✓ Qiskit (legacy ML API) detected.")
        except ImportError:
            print("[QuantumModels] WARNING: qiskit-machine-learning not importable. "
                  "Using RBF-SVM surrogate.")

except ImportError:
    print("[QuantumModels] WARNING: Qiskit not found. Using RBF-SVM surrogate.")


class QuantumModelSuite:
    """
    End-to-end quantum ML pipeline.

    Parameters
    ----------
    n_qubits : int   — number of qubits = input features
    reps     : int   — feature map repetitions
    """

    def __init__(
        self,
        n_qubits: int = DEFAULT_QUANTUM_FEATURES,
        reps:     int = QUANTUM_REPS,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_qubits     = n_qubits
        self.reps         = reps
        self.random_state = random_state
        self._scaler      = MinMaxScaler(feature_range=(0, np.pi))
        self.feature_maps: Dict = {}
        self.kernels:      Dict = {}
        self.trained_models: Dict = {}
        self.results_:   Dict = {}

    # ── Feature Maps ─────────────────────────────────────────────────────────
    def build_feature_maps(self) -> Dict:
        if not HAS_QISKIT:
            self.feature_maps = {k: None for k in
                                 ["ZZFeatureMap", "PauliFeatureMap", "ZFeatureMap"]}
            print("[QuantumModels] Quantum unavailable — feature maps are placeholders.")
            return self.feature_maps

        print(f"[QuantumModels] Building feature maps for {self.n_qubits} qubits …")
        try:
            self.feature_maps = {
                "ZZFeatureMap":    ZZFeatureMap(
                    feature_dimension=self.n_qubits, reps=self.reps),
                "PauliFeatureMap": PauliFeatureMap(
                    feature_dimension=self.n_qubits, reps=self.reps,
                    paulis=["Z", "ZZ"]),
                "ZFeatureMap":     ZFeatureMap(
                    feature_dimension=self.n_qubits, reps=self.reps),
            }
            print(f"  Built: {list(self.feature_maps.keys())}")
        except Exception as e:
            print(f"  [Warning] Feature map construction failed: {e}")
            self.feature_maps = {k: None for k in
                                 ["ZZFeatureMap", "PauliFeatureMap", "ZFeatureMap"]}
        return self.feature_maps

    # ── Circuit Plots ────────────────────────────────────────────────────────
    def plot_circuits(self, save: bool = True) -> None:
        for name, fm in self.feature_maps.items():
            if fm is None:
                self._plot_circuit_schematic(save, name)
                continue
            try:
                fig = fm.decompose().draw(output="mpl", style="dark")
                fig.suptitle(f"{name} ({self.n_qubits} qubits, {self.reps} reps)",
                             fontsize=12, color="white")
                fig.patch.set_facecolor(BG_COLOR)
                if save:
                    fig.savefig(str(IMAGE_DIR / f"qc_{name.lower()}.png"),
                                dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
                plt.close(fig)
            except Exception as e:
                print(f"  [Warning] Circuit draw failed ({name}): {e}")
                self._plot_circuit_schematic(save, name)

    def _plot_circuit_schematic(self, save: bool, name: str = "ZZFeatureMap") -> None:
        n   = self.n_qubits
        fig, ax = plt.subplots(figsize=(12, max(3, n * 0.7)))
        ax.set_xlim(0, 10); ax.set_ylim(-0.5, n - 0.5); ax.axis("off")
        ax.set_facecolor(BG_COLOR)

        for q in range(n):
            y = n - 1 - q
            ax.axhline(y=y, xmin=0.05, xmax=0.95, color="#555", lw=1.5)
            ax.text(-0.2, y, f"q{q}", ha="right", va="center", color="#ccc", fontsize=10)

        gate_positions = [1.5, 3.5, 6.5, 8.5]
        gate_labels    = ["H", "Ry(θ)", "ZZ", "M"]
        gate_colors    = [PURPLE, PURPLE, TEAL, "#888"]

        for gx, gl, gc in zip(gate_positions, gate_labels, gate_colors):
            for q in range(n):
                y = n - 1 - q
                box = plt.Rectangle((gx - 0.3, y - 0.3), 0.7, 0.6,
                                    facecolor=gc + "44", edgecolor=gc, lw=1.5)
                ax.add_patch(box)
                ax.text(gx + 0.05, y, gl, ha="center", va="center",
                        color=gc, fontsize=8, fontweight="bold")
            if gl == "ZZ":
                for q in range(n - 1):
                    y1, y2 = n - 1 - q, n - 2 - q
                    ax.annotate("", xy=(gx + 0.05, y2), xytext=(gx + 0.05, y1),
                                arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.5))

        ax.set_title(f"Quantum Circuit — {name} ({n} qubits, {self.reps} reps)",
                     fontsize=12, color="white", pad=12)
        if save:
            fig.savefig(str(IMAGE_DIR / f"qc_{name.lower()}_schematic.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    # ── Kernel Matrix ────────────────────────────────────────────────────────
    def compute_kernel_matrix(
        self, X: np.ndarray,
        feature_map_name: str = "ZZFeatureMap",
        n_samples: int = 50,
    ) -> np.ndarray:
        X_sub    = X[:n_samples]
        X_scaled = self._scaler.fit_transform(X_sub)

        fm = self.feature_maps.get(feature_map_name)
        if not HAS_QISKIT or fm is None:
            from sklearn.metrics.pairwise import rbf_kernel
            K = rbf_kernel(X_scaled, gamma=0.5)
            self.kernels[feature_map_name] = K
            return K

        print(f"[QuantumModels] Computing quantum kernel ({feature_map_name}, "
              f"{n_samples} samples) …")
        t0 = time.time()
        try:
            qkernel = FidelityQuantumKernel(feature_map=fm)
            K = qkernel.evaluate(x_vec=X_scaled)
        except Exception as e:
            print(f"  [Warning] Quantum kernel failed: {e}. Using RBF fallback.")
            from sklearn.metrics.pairwise import rbf_kernel
            K = rbf_kernel(X_scaled, gamma=0.5)
        print(f"  Kernel {K.shape} [{time.time()-t0:.1f}s]")
        self.kernels[feature_map_name] = K
        return K

    def plot_kernel_matrix(
        self, X: np.ndarray,
        feature_map_name: str = "ZZFeatureMap",
        n_samples: int = 50,
        save: bool = True,
    ) -> None:
        K   = self.compute_kernel_matrix(X, feature_map_name, n_samples)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        im  = axes[0].imshow(K, cmap="magma", aspect="auto")
        axes[0].set_title(f"Quantum Kernel — {feature_map_name}", fontsize=12)
        axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Sample index")
        plt.colorbar(im, ax=axes[0], fraction=0.046)

        order    = np.argsort(-K.diagonal())
        K_sorted = K[np.ix_(order, order)]
        im2      = axes[1].imshow(K_sorted, cmap="magma", aspect="auto")
        axes[1].set_title("Sorted by Self-Similarity", fontsize=12)
        axes[1].set_xlabel("Sample index (sorted)")
        plt.colorbar(im2, ax=axes[1], fraction=0.046)

        plt.suptitle("Quantum Kernel Matrix Analysis", fontsize=14, y=1.01)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / f"qk_{feature_map_name.lower()}_matrix.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    def compare_kernels(self, X: np.ndarray, n_samples: int = 40, save: bool = True) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, name in zip(axes, ["ZZFeatureMap", "PauliFeatureMap", "ZFeatureMap"]):
            K  = self.compute_kernel_matrix(X, name, n_samples)
            im = ax.imshow(K, cmap="magma", aspect="auto")
            ax.set_title(name, fontsize=11)
            ax.set_xlabel("Sample index")
            plt.colorbar(im, ax=ax, fraction=0.046)
        plt.suptitle("Quantum Kernel Comparison", fontsize=14, y=1.01)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / "qk_kernel_comparison.png"),
                        dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    # ── QSVM Training ────────────────────────────────────────────────────────
    def train_qsvm(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_test:  np.ndarray, y_test:  np.ndarray,
        feature_map_name: str = "ZZFeatureMap",
        n_train_max: int = 300,
        n_test_max:  int = 100,
    ) -> Dict:
        rng    = np.random.RandomState(self.random_state)
        tr_idx = rng.choice(len(X_train), min(n_train_max, len(X_train)), replace=False)
        te_idx = rng.choice(len(X_test),  min(n_test_max,  len(X_test)),  replace=False)

        X_tr = self._scaler.fit_transform(X_train[tr_idx])
        y_tr = y_train[tr_idx]
        X_te = self._scaler.transform(X_test[te_idx])
        y_te = y_test[te_idx]

        print(f"\n[QuantumModels] Training QSVM ({feature_map_name}, "
              f"{self.n_qubits} qubits) …")
        print(f"  Train subset: {len(y_tr)} | Fraud in train: {y_tr.sum()}")
        print(f"  Test  subset: {len(y_te)} | Fraud in test:  {y_te.sum()}")

        t0 = time.time()
        fm = self.feature_maps.get(feature_map_name)

        try:
            if HAS_QISKIT and fm is not None:
                qkernel = FidelityQuantumKernel(feature_map=fm)
                model   = QSVC(quantum_kernel=qkernel)
                print("  Using: real QSVC (quantum kernel)")
            else:
                model = SVC(kernel="rbf", C=1.0, probability=True,
                            class_weight="balanced",
                            random_state=self.random_state)
                print("  Using: RBF-SVM surrogate")

            model.fit(X_tr, y_tr)
            train_time = time.time() - t0

            t1     = time.time()
            y_pred = model.predict(X_te)
            pred_time = time.time() - t1

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_te)[:, 1]
            else:
                dists  = model.decision_function(X_te)
                y_prob = 1 / (1 + np.exp(-dists))

            roc = roc_auc_score(y_te, y_prob) if y_te.sum() > 0 else 0.0
            metrics = {
                "Model":    f"QSVM ({feature_map_name})",
                "Accuracy": round(accuracy_score(y_te, y_pred), 4),
                "Precision":round(precision_score(y_te, y_pred, zero_division=0), 4),
                "Recall":   round(recall_score(y_te, y_pred, zero_division=0), 4),
                "F1":       round(f1_score(y_te, y_pred, zero_division=0), 4),
                "ROC AUC":  round(roc, 4),
                "MCC":      round(matthews_corrcoef(y_te, y_pred), 4),
                "Train Time (s)":   round(train_time, 3),
                "Predict Time (s)": round(pred_time,  4),
                "Confusion Matrix": confusion_matrix(y_te, y_pred),
                "n_train": len(y_tr),
                "n_test":  len(y_te),
                "_y_prob": y_prob,
                "_y_te":   y_te,
            }
            key = f"qsvm_{feature_map_name.lower()}"
            self.trained_models[key] = model
            self.results_[key]       = metrics

            print(f"  ✓ F1={metrics['F1']:.4f}  ROC={metrics['ROC AUC']:.4f}  "
                  f"Recall={metrics['Recall']:.4f}  [{train_time:.1f}s]")
            return metrics

        except Exception as exc:
            print(f"  [Error] QSVM failed: {exc}")
            return {}

    def compare_qubit_counts(
        self,
        X_train, y_train, X_test, y_test,
        counts: Optional[List[int]] = None,
        save: bool = True,
    ) -> pd.DataFrame:
        counts = counts or QUANTUM_FEATURE_COUNTS
        rows   = []
        for q in counts:
            print(f"\n── {q} qubits ──────────────────────────────────────")
            self.n_qubits = q
            self.build_feature_maps()
            m = self.train_qsvm(X_train[:, :q], y_train, X_test[:, :q], y_test)
            if m:
                rows.append({"n_qubits": q, "F1": m["F1"],
                             "Recall": m["Recall"], "ROC AUC": m["ROC AUC"],
                             "Train Time (s)": m["Train Time (s)"]})

        df = pd.DataFrame(rows)
        if not df.empty:
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            for ax, col, color in [(axes[0], "F1", PURPLE),
                                   (axes[1], "Recall", TEAL),
                                   (axes[2], "ROC AUC", "#D85A30")]:
                ax.bar(df["n_qubits"].astype(str), df[col],
                       color=color, edgecolor="#111", alpha=0.85)
                ax.set_xlabel("Qubits"); ax.set_ylabel(col); ax.set_title(col)
                ax.grid(axis="y")
            plt.suptitle("QSVM Performance vs Qubit Count", fontsize=13)
            plt.tight_layout()
            if save:
                fig.savefig(str(IMAGE_DIR / "qsvm_qubit_comparison.png"),
                            dpi=100, bbox_inches="tight", facecolor=BG_COLOR)
            plt.close(fig)
        return df

    # ── Quantum Analysis Text ────────────────────────────────────────────────
    def print_quantum_analysis(self) -> None:
        text = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    QUANTUM KERNEL ANALYSIS (Phase 12)                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

🔬 WHAT IS A QUANTUM KERNEL?
─────────────────────────────
  k(x, x') = |⟨φ(x)|φ(x')⟩|²
  Measures fidelity between quantum states produced by a feature map φ.
  The feature map encodes classical data into a 2ⁿ-dimensional Hilbert space.

📐 HOW ZZFeatureMap WORKS
──────────────────────────
  |0⟩ⁿ → H⊗n → ∏ᵢⱼ exp(-i xᵢxⱼ ZᵢZⱼ) → ... (reps times)
  ZZ interaction creates entanglement encoding second-order correlations.

⚡ ADVANTAGES
──────────────
  • Exponential feature space (2ⁿ for n qubits)
  • Captures high-order correlations via entanglement
  • Complementary predictions improve ensemble diversity

⚠️ NISQ CHALLENGES
───────────────────
  • Gate noise degrades fidelity on real hardware
  • Statevector sim limited to ~30 qubits (exponential memory)
  • No proven quantum advantage on classical tabular data yet

"""
        print(text)

    # ── Model persistence ────────────────────────────────────────────────────
    def save_qsvm(self, key: str = "qsvm_zzfeaturemap") -> Optional[Path]:
        if key not in self.trained_models:
            print(f"[QuantumModels] Key '{key}' not found in trained models.")
            return None
        path = MODEL_DIR / "qsvm.joblib"
        joblib.dump(self.trained_models[key], path)
        print(f"[QuantumModels] QSVM saved → {path}")
        return path

    def get_probabilities(self, key: str, X: np.ndarray) -> np.ndarray:
        model    = self.trained_models[key]
        X_scaled = self._scaler.transform(X)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_scaled)[:, 1]
        dists = model.decision_function(X_scaled)
        return 1 / (1 + np.exp(-dists))

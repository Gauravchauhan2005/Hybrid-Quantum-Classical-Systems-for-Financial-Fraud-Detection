"""
hyperparameter_tuning.py
========================
Phase 9 — Hyperparameter Optimisation

Implements:
  • Grid Search CV
  • Random Search CV
  • Optuna (Bayesian optimisation)

Tunes: Random Forest, XGBoost, QSVM (C parameter)

Usage
-----
    from src.hyperparameter_tuning import HyperparameterTuner
    tuner = HyperparameterTuner()
    best_rf  = tuner.tune_random_forest(X_train, y_train)
    best_xgb = tuner.tune_xgboost(X_train, y_train)
    tuner.plot_results()
"""

import warnings
import time
from typing import Any, Dict, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
)
from sklearn.metrics import f1_score, make_scorer
import xgboost as xgb

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    print("[HyperparamTuner] optuna not installed — Optuna trials will be skipped.")

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RANDOM_STATE, N_SPLITS_CV, OPTUNA_N_TRIALS, OPTUNA_TIMEOUT,
    GRID_SEARCH_CV, IMAGE_DIR,
)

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

SCORER = make_scorer(f1_score, zero_division=0)
CV = StratifiedKFold(n_splits=GRID_SEARCH_CV, shuffle=True, random_state=RANDOM_STATE)


class HyperparameterTuner:
    """
    Multi-strategy hyperparameter tuner.
    Stores best params and histories for all tuned models.
    """

    def __init__(self, random_state: int = RANDOM_STATE) -> None:
        self.random_state = random_state
        self.results_: Dict[str, Dict] = {}

    # ── Random Forest ────────────────────────────────────────────────────────
    def tune_random_forest(
        self,
        X: np.ndarray,
        y: np.ndarray,
        method: str = "optuna",
    ) -> RandomForestClassifier:
        """
        Tune RF via Grid Search, Random Search, or Optuna.
        Returns the best fitted estimator.
        """
        print(f"\n[HyperparamTuner] Tuning Random Forest ({method}) …")
        t0 = time.time()

        if method == "grid":
            param_grid = {
                "n_estimators": [100, 200, 300],
                "max_depth":    [6, 10, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf":  [1, 2],
            }
            base = RandomForestClassifier(class_weight="balanced",
                                          random_state=self.random_state, n_jobs=-1)
            search = GridSearchCV(base, param_grid, scoring=SCORER, cv=CV,
                                  n_jobs=-1, verbose=0, refit=True)
            search.fit(X, y)
            best = search.best_estimator_
            self.results_["RF_grid"] = {
                "best_params": search.best_params_,
                "best_score":  round(search.best_score_, 4),
                "time":        round(time.time() - t0, 1),
                "history":     pd.DataFrame(search.cv_results_),
            }

        elif method == "random":
            param_dist = {
                "n_estimators": list(range(50, 500, 50)),
                "max_depth":    [3, 5, 7, 10, 15, None],
                "min_samples_split": [2, 4, 8],
                "min_samples_leaf":  [1, 2, 4],
                "max_features": ["sqrt", "log2", 0.5],
            }
            base = RandomForestClassifier(class_weight="balanced",
                                          random_state=self.random_state, n_jobs=-1)
            search = RandomizedSearchCV(base, param_dist, n_iter=30, scoring=SCORER,
                                        cv=CV, n_jobs=-1, verbose=0,
                                        random_state=self.random_state, refit=True)
            search.fit(X, y)
            best = search.best_estimator_
            self.results_["RF_random"] = {
                "best_params": search.best_params_,
                "best_score":  round(search.best_score_, 4),
                "time":        round(time.time() - t0, 1),
                "history":     pd.DataFrame(search.cv_results_),
            }

        elif method == "optuna" and HAS_OPTUNA:
            def objective(trial):
                params = {
                    "n_estimators":      trial.suggest_int("n_estimators", 50, 400, step=50),
                    "max_depth":         trial.suggest_int("max_depth", 3, 20),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
                    "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 8),
                    "max_features":      trial.suggest_categorical("max_features",
                                                                    ["sqrt", "log2", 0.5]),
                    "class_weight":      "balanced",
                    "random_state":      self.random_state,
                    "n_jobs":            -1,
                }
                model = RandomForestClassifier(**params)
                scores = []
                for tr, val in CV.split(X, y):
                    model.fit(X[tr], y[tr])
                    scores.append(f1_score(y[val], model.predict(X[val]), zero_division=0))
                return np.mean(scores)

            study = optuna.create_study(direction="maximize",
                                         sampler=optuna.samplers.TPESampler(seed=self.random_state))
            study.optimize(objective, n_trials=OPTUNA_N_TRIALS,
                           timeout=OPTUNA_TIMEOUT, show_progress_bar=False)

            best_p = study.best_params
            best_p.update({"class_weight": "balanced", "random_state": self.random_state,
                           "n_jobs": -1})
            best = RandomForestClassifier(**best_p)
            best.fit(X, y)
            self.results_["RF_optuna"] = {
                "best_params": best_p,
                "best_score":  round(study.best_value, 4),
                "time":        round(time.time() - t0, 1),
                "study":       study,
            }
        else:
            # Fallback
            print("  [Warning] Method unavailable. Using defaults.")
            best = RandomForestClassifier(n_estimators=200, max_depth=10,
                                          class_weight="balanced",
                                          random_state=self.random_state)
            best.fit(X, y)

        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")
        return best

    # ── XGBoost ──────────────────────────────────────────────────────────────
    def tune_xgboost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        method: str = "optuna",
    ) -> xgb.XGBClassifier:
        print(f"\n[HyperparamTuner] Tuning XGBoost ({method}) …")
        t0 = time.time()

        if method == "grid":
            param_grid = {
                "n_estimators":  [100, 200],
                "max_depth":     [3, 5, 7],
                "learning_rate": [0.05, 0.1, 0.2],
                "subsample":     [0.8, 1.0],
            }
            base = xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=57,
                                      random_state=self.random_state, n_jobs=-1,
                                      use_label_encoder=False)
            search = GridSearchCV(base, param_grid, scoring=SCORER, cv=CV, n_jobs=-1, refit=True)
            search.fit(X, y)
            best = search.best_estimator_
            self.results_["XGB_grid"] = {
                "best_params": search.best_params_,
                "best_score":  round(search.best_score_, 4),
                "time":        round(time.time() - t0, 1),
            }

        elif method == "optuna" and HAS_OPTUNA:
            def objective(trial):
                params = {
                    "n_estimators":      trial.suggest_int("n_estimators", 50, 500, step=50),
                    "max_depth":         trial.suggest_int("max_depth", 3, 12),
                    "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
                    "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
                    "scale_pos_weight":  57,
                    "eval_metric":       "logloss",
                    "random_state":      self.random_state,
                    "n_jobs":            -1,
                    "use_label_encoder": False,
                }
                model = xgb.XGBClassifier(**params)
                scores = []
                for tr, val in CV.split(X, y):
                    model.fit(X[tr], y[tr])
                    scores.append(f1_score(y[val], model.predict(X[val]), zero_division=0))
                return np.mean(scores)

            study = optuna.create_study(direction="maximize",
                                         sampler=optuna.samplers.TPESampler(seed=self.random_state))
            study.optimize(objective, n_trials=OPTUNA_N_TRIALS,
                           timeout=OPTUNA_TIMEOUT, show_progress_bar=False)

            best_p = {**study.best_params, "scale_pos_weight": 57, "eval_metric": "logloss",
                      "random_state": self.random_state, "n_jobs": -1,
                      "use_label_encoder": False}
            best = xgb.XGBClassifier(**best_p)
            best.fit(X, y)
            self.results_["XGB_optuna"] = {
                "best_params": best_p,
                "best_score":  round(study.best_value, 4),
                "time":        round(time.time() - t0, 1),
                "study":       study,
            }
        else:
            best = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                      eval_metric="logloss", scale_pos_weight=57,
                                      random_state=self.random_state, n_jobs=-1,
                                      use_label_encoder=False)
            best.fit(X, y)

        print(f"  Done in {time.time()-t0:.1f}s")
        return best

    # ── Plotting ─────────────────────────────────────────────────────────────
    def plot_results(self, save: bool = True) -> None:
        """Bar chart comparing best F1 across all tuning experiments."""
        if not self.results_:
            return

        names = list(self.results_.keys())
        scores = [r["best_score"] for r in self.results_.values()]
        times  = [r["time"] for r in self.results_.values()]
        colors = ["#7F77DD", "#1D9E75", "#D85A30", "#EF9F27"][:len(names)]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].bar(names, scores, color=colors, edgecolor="#111", alpha=0.85)
        axes[0].set_ylabel("Best CV F1 Score")
        axes[0].set_title("Hyperparameter Tuning — Best Scores", fontsize=12)
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].grid(axis="y")

        axes[1].bar(names, times, color=colors, edgecolor="#111", alpha=0.85)
        axes[1].set_ylabel("Tuning Time (s)")
        axes[1].set_title("Tuning Time Comparison", fontsize=12)
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].grid(axis="y")

        plt.suptitle("Hyperparameter Optimisation Results", fontsize=13)
        plt.tight_layout()
        if save:
            fig.savefig(str(IMAGE_DIR / "tuning_01_results.png"), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    def plot_optuna_history(self, key: str, save: bool = True) -> None:
        """Plot Optuna optimisation history if available."""
        if key not in self.results_ or "study" not in self.results_[key]:
            return
        study = self.results_[key]["study"]
        vals = [t.value for t in study.trials if t.value is not None]
        best_so_far = np.maximum.accumulate(vals)

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(vals, alpha=0.5, color="#AFA9EC", lw=1, label="Trial F1")
        ax.plot(best_so_far, color="#7F77DD", lw=2, label="Best so far")
        ax.set_xlabel("Trial")
        ax.set_ylabel("F1 Score")
        ax.set_title(f"Optuna Optimisation History — {key}", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True)
        if save:
            fig.savefig(str(IMAGE_DIR / f"tuning_02_{key}_history.png"), dpi=100,
                        bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig)

    def summary(self) -> pd.DataFrame:
        rows = []
        for key, r in self.results_.items():
            rows.append({
                "Experiment": key,
                "Best F1": r["best_score"],
                "Time (s)": r["time"],
                "Best Params": str(r["best_params"]),
            })
        df = pd.DataFrame(rows).sort_values("Best F1", ascending=False)
        print("\n[HyperparamTuner] Summary:\n")
        print(df[["Experiment", "Best F1", "Time (s)"]].to_string(index=False))
        return df

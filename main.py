"""
main.py
=======
Master orchestration script for the
Hybrid Quantum-Classical Fraud Detection Pipeline.

IMPORTANT: matplotlib.use("Agg") MUST be the very first import.
This prevents the tkinter threading crash on Windows when Optuna
runs trials in background threads.

Run
---
    python main.py                              # full run
    python main.py --fast                       # skip SVM + tuning (fastest)
    python main.py --skip-quantum --skip-tuning # no quantum, no tuning
    python main.py --skip-svm                   # skip slow SVM only
"""

# ── MUST be first — before ANY other matplotlib/pyplot import ────────────────
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; no tkinter, no threading crash
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

from src.config import (
    RANDOM_STATE, DEFAULT_FEATURE_COUNT, DEFAULT_QUANTUM_FEATURES,
    MODEL_DIR, IMAGE_DIR, REPORT_DIR, DATA_DIR,
)
from src.preprocessing         import DataPreprocessor
from src.feature_selection     import FeatureSelector
from src.classical_models      import ClassicalModelSuite
from src.quantum_models        import QuantumModelSuite
from src.ensemble              import HybridEnsemble
from src.evaluation            import Evaluator
from src.explainability        import ExplainabilityModule
from src.hyperparameter_tuning import HyperparameterTuner

for d in [MODEL_DIR, IMAGE_DIR, REPORT_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEP = "═" * 72


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid Quantum-Classical Fraud Detection")
    p.add_argument("--skip-quantum",  action="store_true",
                   help="Skip QSVM phases")
    p.add_argument("--skip-tuning",   action="store_true",
                   help="Skip Optuna hyperparameter tuning")
    p.add_argument("--skip-svm",      action="store_true",
                   help="Skip Classical SVM (slow on large data)")
    p.add_argument("--fast",          action="store_true",
                   help="Fast mode: skips SVM + tuning (good for first run)")
    p.add_argument("--n-features",    type=int, default=DEFAULT_FEATURE_COUNT)
    p.add_argument("--q-features",    type=int, default=DEFAULT_QUANTUM_FEATURES)
    p.add_argument("--sampling",      type=str, default="smote",
                   choices=["smote", "adasyn", "nearmiss", "random_under", "smotetomek"])
    p.add_argument("--no-save-plots", action="store_true")
    return p.parse_args()


def banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main() -> None:
    args    = parse_args()
    t_start = time.time()
    SAVE    = not args.no_save_plots

    skip_svm    = args.skip_svm    or args.fast
    skip_tuning = args.skip_tuning or args.fast
    skip_quantum = args.skip_quantum

    # ── Phase 1 & 2 ──────────────────────────────────────────────────────────
    banner("PHASE 1 & 2 — EDA + PREPROCESSING")

    prep = DataPreprocessor(random_state=RANDOM_STATE)
    prep.load_data()
    prep.run_eda(save=SAVE)
    df_clean  = prep.clean()
    df_scaled = prep.scale(df_clean)

    print("\n[Main] Class balancing comparison:")
    balance_df = prep.compare_sampling_methods(
        df_scaled.drop(columns=["Class"]).values,
        df_scaled["Class"].values,
        strategies=["smote", "adasyn", "random_under"],
    )
    print(balance_df.to_string(index=False))

    X_train_raw, X_test_raw, y_train, y_test = prep.split(df_scaled)
    X_train_bal, y_train_bal = prep.balance(
        X_train_raw, y_train, strategy=args.sampling)

    # ── Phase 3 ──────────────────────────────────────────────────────────────
    banner("PHASE 3 — TWO-STAGE FEATURE SELECTION")

    fs = FeatureSelector(feature_names=prep.feature_names, random_state=RANDOM_STATE)
    fs.fit(X_train_bal, y_train_bal)
    fs.plot_importance(n_features=args.n_features, save=SAVE)

    X_train_fs = fs.transform(X_train_bal, n_features=args.n_features)
    X_test_fs  = fs.transform(X_test_raw,  n_features=args.n_features)
    feat_names  = fs.get_top_feature_names(n_features=args.n_features)

    X_train_q  = fs.transform(X_train_bal, n_features=args.q_features)
    X_test_q   = fs.transform(X_test_raw,  n_features=args.q_features)

    print(f"\n[Main] Selected {args.n_features} features: {feat_names}")

    # ── Phase 9 (optional) ───────────────────────────────────────────────────
    best_rf = best_xgb = None
    if not skip_tuning:
        banner("PHASE 9 — HYPERPARAMETER TUNING")
        tuner    = HyperparameterTuner(random_state=RANDOM_STATE)
        best_rf  = tuner.tune_random_forest(X_train_fs, y_train_bal, method="optuna")
        best_xgb = tuner.tune_xgboost(X_train_fs,       y_train_bal, method="optuna")
        tuner.plot_results(save=SAVE)
        tuner.summary()
    else:
        print("[Main] Hyperparameter tuning skipped (--skip-tuning / --fast).")

    # ── Phase 4 ──────────────────────────────────────────────────────────────
    banner("PHASE 4 — CLASSICAL MODEL TRAINING")

    suite = ClassicalModelSuite(
        random_state=RANDOM_STATE,
        data_is_balanced=True,   # data is SMOTE-balanced → disable class_weight
    )

    if best_rf is not None:
        suite.models["Random Forest"] = best_rf
    if best_xgb is not None:
        suite.models["XGBoost"] = best_xgb

    skip_models = []
    if skip_svm:
        skip_models.append("Classical SVM")
        print("[Main] Classical SVM skipped (use --skip-svm or --fast to control).")

    classical_results = suite.train_all(
        X_train_fs, y_train_bal, X_test_fs, y_test,
        skip=skip_models,
    )
    suite.plot_comparison(save=SAVE)
    suite.plot_roc_curves(save=SAVE)
    suite.plot_pr_curves(save=SAVE)
    suite.plot_confusion_matrices(save=SAVE)
    suite.plot_timing(save=SAVE)
    suite.save_all()

    print("\n[Main] Classical Results Summary:")
    print(classical_results.to_string(index=False))

    # ── Phases 5–7 ───────────────────────────────────────────────────────────
    qsvm_probs_test = qsvm_probs_train = None

    if not skip_quantum:
        banner("PHASES 5–7 — QUANTUM FEATURE MAPS + QSVM")

        qm = QuantumModelSuite(n_qubits=args.q_features, random_state=RANDOM_STATE)
        qm.build_feature_maps()
        qm.plot_circuits(save=SAVE)
        qm.plot_kernel_matrix(X_test_q[:80], save=SAVE)
        qm.compare_kernels(X_test_q[:50], save=SAVE)
        qm.compare_qubit_counts(X_train_q, y_train_bal, X_test_q, y_test, save=SAVE)
        qm.print_quantum_analysis()

        qsvm_metrics = qm.train_qsvm(
            X_train_q, y_train_bal, X_test_q, y_test,
            feature_map_name="ZZFeatureMap",
        )
        qm.save_qsvm()

        if qsvm_metrics:
            key = "qsvm_zzfeaturemap"
            try:
                qsvm_probs_test  = qm.get_probabilities(key, X_test_q)
                qsvm_probs_train = qm.get_probabilities(key, X_train_q[:300])
            except Exception as e:
                print(f"  [Warning] Could not extract QSVM probs: {e}")
    else:
        print("[Main] Quantum phases skipped.")

    # ── Phase 8 ──────────────────────────────────────────────────────────────
    banner("PHASE 8 — HYBRID ENSEMBLE FUSION")

    rf_probs_test  = suite.get_probabilities("Random Forest", X_test_fs)
    xgb_probs_test = suite.get_probabilities("XGBoost",       X_test_fs)

    if qsvm_probs_test is None:
        if "Classical SVM" in suite.trained_models:
            qsvm_probs_test = suite.get_probabilities("Classical SVM", X_test_fs)
        else:
            qsvm_probs_test = 0.5 * rf_probs_test + 0.5 * xgb_probs_test

    min_len = min(len(rf_probs_test), len(xgb_probs_test), len(qsvm_probs_test))
    rf_p    = rf_probs_test[:min_len]
    xgb_p   = xgb_probs_test[:min_len]
    qsvm_p  = qsvm_probs_test[:min_len]
    y_ens   = y_test[:min_len]

    ensemble = HybridEnsemble(random_state=RANDOM_STATE)
    ensemble.set_probabilities(rf_p, xgb_p, qsvm_p)
    ensemble.optimise_weights(y_ens, metric="f1")

    rf_tr  = suite.get_probabilities("Random Forest", X_train_fs)
    xgb_tr = suite.get_probabilities("XGBoost",       X_train_fs)
    if qsvm_probs_train is None:
        qsvm_tr = 0.5 * rf_tr + 0.5 * xgb_tr
    else:
        n = min(len(rf_tr), len(qsvm_probs_train))
        rf_tr, xgb_tr, qsvm_tr = rf_tr[:n], xgb_tr[:n], qsvm_probs_train
    ensemble.train_stacking(y_train_bal[:len(rf_tr)], rf_tr, xgb_tr, qsvm_tr)

    ens_results = ensemble.evaluate_all_strategies(y_ens)
    ensemble.plot_roc_comparison(y_ens, save=SAVE)
    ensemble.plot_strategy_comparison(save=SAVE)
    ensemble.plot_weight_sensitivity(y_ens, save=SAVE)
    ensemble.plot_probability_distributions(y_ens, save=SAVE)
    ensemble.save()

    # ── Phase 10 ─────────────────────────────────────────────────────────────
    banner("PHASE 10 — EXPLAINABLE AI (SHAP)")

    xai = ExplainabilityModule(
        model=suite.trained_models["XGBoost"],
        feature_names=feat_names,
        model_type="tree",
        random_state=RANDOM_STATE,
    )
    xai.fit(X_train_fs)
    xai.plot_all(X_test_fs, y_test, max_samples=300, save=SAVE)

    # ── Phase 11 ─────────────────────────────────────────────────────────────
    banner("PHASE 11 — COMPREHENSIVE EVALUATION")

    evaluator = Evaluator()
    for name in ["Logistic Regression", "Random Forest", "XGBoost",
                 "Extra Trees", "Gradient Boosting", "Classical SVM"]:
        if name in suite.trained_models:
            evaluator.add_model(name, y_test,
                                suite.get_probabilities(name, X_test_fs))

    evaluator.add_model("Hybrid Ensemble", y_ens, ensemble.weighted_average())
    if not skip_quantum and qsvm_probs_test is not None:
        evaluator.add_model("QSVM", y_ens, qsvm_probs_test)

    evaluator.plot_all(save=SAVE)
    scorecard = evaluator.generate_scorecard()

    # ── Save artefacts ───────────────────────────────────────────────────────
    joblib.dump(prep.scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(fs,          MODEL_DIR / "feature_selector.joblib")
    print(f"\n[Main] Scaler & feature selector saved.")

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    banner(f"PIPELINE COMPLETE  ({elapsed/60:.1f} min)")
    print(scorecard[["Model", "F1", "Precision", "Recall",
                      "ROC AUC", "Cost ($)"]].to_string(index=False))
    print(f"\n  Images  → {IMAGE_DIR}")
    print(f"  Models  → {MODEL_DIR}")
    print(f"  Reports → {REPORT_DIR}")
    print(f"\n{SEP}\n")


if __name__ == "__main__":
    main()

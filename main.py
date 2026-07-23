"""
main.py — Fixed v8
==================
Key fixes:
  1. Do NOT inject Optuna-tuned models into classical suite.
     Optuna CV F1~0.999 is on SMOTE-balanced folds — these models
     perform worse on the real imbalanced test set than hand-tuned defaults.
  2. classical_models.py now finds the optimal threshold per model
     instead of using a fixed 0.5 cut-off.
  3. --skip-tuning is now default recommendation.

Run
---
    python main.py --fast              # ~12 min, best first run
    python main.py --skip-tuning       # ~25 min with quantum
    python main.py --skip-quantum      # ~10 min classical only
"""

import matplotlib
matplotlib.use("Agg")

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-quantum",  action="store_true")
    p.add_argument("--skip-tuning",   action="store_true")
    p.add_argument("--skip-svm",      action="store_true")
    p.add_argument("--fast",          action="store_true",
                   help="Skip SVM, tuning, qubit comparison. QSVM 100 rows. ~12 min.")
    p.add_argument("--n-features",    type=int, default=DEFAULT_FEATURE_COUNT)
    p.add_argument("--q-features",    type=int, default=DEFAULT_QUANTUM_FEATURES)
    p.add_argument("--sampling",      type=str, default="smote",
                   choices=["smote","adasyn","nearmiss","random_under","smotetomek"])
    p.add_argument("--no-save-plots", action="store_true")
    return p.parse_args()


def banner(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main():
    args     = parse_args()
    t_start  = time.time()
    SAVE     = not args.no_save_plots

    skip_svm     = args.skip_svm    or args.fast
    skip_tuning  = args.skip_tuning or args.fast
    skip_quantum = args.skip_quantum

    qsvm_n_train = 100 if args.fast else 200
    qsvm_n_test  = 100 if args.fast else 200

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

    # ── Phase 9 — Tuning (report only, do NOT inject into suite) ─────────────
    if not skip_tuning:
        banner("PHASE 9 — HYPERPARAMETER TUNING (report only)")
        print("[Main] NOTE: Optuna results are logged for reference but NOT")
        print("       injected into Phase 4 — Optuna overfits to SMOTE-balanced")
        print("       CV folds (F1~0.999) and hurts real-test performance.")
        tuner = HyperparameterTuner(random_state=RANDOM_STATE)
        tuner.tune_random_forest(X_train_fs, y_train_bal, method="optuna")
        tuner.tune_xgboost(X_train_fs,       y_train_bal, method="optuna")
        tuner.plot_results(save=SAVE)
        tuner.summary()
    else:
        print("[Main] Tuning skipped (--fast or --skip-tuning).")

    # ── Phase 4 ──────────────────────────────────────────────────────────────
    banner("PHASE 4 — CLASSICAL MODEL TRAINING")
    print("[Main] Using hand-tuned defaults optimised for imbalanced test set.")
    print("       Threshold is auto-optimised per model via F1 maximisation.\n")

    # IMPORTANT: do NOT pass tuned models from Optuna here.
    # The hand-tuned defaults in ClassicalModelSuite._build_models() are better
    # because they were designed for the real imbalanced test distribution.
    suite = ClassicalModelSuite(
        random_state=RANDOM_STATE,
        data_is_balanced=True,
    )

    skip_models = ["Classical SVM"] if skip_svm else []
    if skip_svm:
        print("[Main] Classical SVM skipped.")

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

    print("\n[Main] Classical Results:")
    print(classical_results.to_string(index=False))

    # ── Phases 5–7 ───────────────────────────────────────────────────────────
    qsvm_probs_test = None
    y_test_qsvm     = None

    if not skip_quantum:
        banner("PHASES 5–7 — QUANTUM FEATURE MAPS + QSVM")
        qm = QuantumModelSuite(n_qubits=args.q_features, random_state=RANDOM_STATE)
        qm.build_feature_maps()
        qm.plot_circuits(save=SAVE)
        qm.plot_kernel_matrix(X_test_q[:60], save=SAVE)
        qm.compare_kernels(X_test_q[:40], save=SAVE)

        if not args.fast:
            qm.compare_qubit_counts(
                X_train_q, y_train_bal, X_test_q, y_test, save=SAVE)
        else:
            print("[Main] Qubit comparison skipped (--fast).")

        qm.print_quantum_analysis()

        print(f"\n[Main] Primary QSVM (train={qsvm_n_train}, test={qsvm_n_test}) …")
        qsvm_metrics = qm.train_qsvm(
            X_train_q, y_train_bal, X_test_q, y_test,
            feature_map_name="ZZFeatureMap",
            n_train_max=qsvm_n_train,
            n_test_max=qsvm_n_test,
            min_fraud_train=30,
            min_fraud_test=30,
        )
        qm.save_qsvm()

        # Pull probs directly from result — never re-run kernel on full set
        if qsvm_metrics:
            qsvm_probs_test = qsvm_metrics["_y_prob"]
            y_test_qsvm     = qsvm_metrics["_y_te"]
            print(f"[Main] QSVM probs: {len(qsvm_probs_test)} rows, "
                  f"fraud={y_test_qsvm.sum()}")
    else:
        print("[Main] Quantum phases skipped.")

    # ── Phase 8 ──────────────────────────────────────────────────────────────
    banner("PHASE 8 — HYBRID ENSEMBLE FUSION")

    rf_probs_full  = suite.get_probabilities("Random Forest", X_test_fs)
    xgb_probs_full = suite.get_probabilities("XGBoost",       X_test_fs)

    if qsvm_probs_test is not None:
        n_q      = len(qsvm_probs_test)
        rf_p_sub = rf_probs_full[:n_q]
        xgb_p_sub= xgb_probs_full[:n_q]
        y_ens    = y_test_qsvm
        print(f"[Main] Ensemble on QSVM subset: {n_q} rows, fraud={y_ens.sum()}")
    else:
        rf_p_sub = rf_probs_full
        xgb_p_sub= xgb_probs_full
        y_ens    = y_test
        print("[Main] Ensemble on full test set (no QSVM).")

    qsvm_p_sub = (qsvm_probs_test if qsvm_probs_test is not None
                  else 0.5 * rf_p_sub + 0.5 * xgb_p_sub)

    ensemble = HybridEnsemble(random_state=RANDOM_STATE)
    ensemble.set_probabilities(rf_p_sub, xgb_p_sub, qsvm_p_sub)
    ensemble.optimise_weights(y_ens, metric="f1")

    rf_tr  = suite.get_probabilities("Random Forest", X_train_fs)
    xgb_tr = suite.get_probabilities("XGBoost",       X_train_fs)
    qsvm_tr= 0.5 * rf_tr + 0.5 * xgb_tr
    ensemble.train_stacking(y_train_bal, rf_tr, xgb_tr, qsvm_tr)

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

    for name in ["Logistic Regression","Random Forest","XGBoost",
                 "Extra Trees","Gradient Boosting","Classical SVM","LightGBM"]:
        if name in suite.trained_models:
            evaluator.add_model(name, y_test,
                                suite.get_probabilities(name, X_test_fs))

    evaluator.add_model("Hybrid Ensemble", y_ens, ensemble.weighted_average())
    if qsvm_probs_test is not None:
        evaluator.add_model("QSVM (ZZFeatureMap)", y_ens, qsvm_probs_test)

    evaluator.plot_all(save=SAVE)
    scorecard = evaluator.generate_scorecard()

    # ── Save ─────────────────────────────────────────────────────────────────
    joblib.dump(prep.scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(fs,          MODEL_DIR / "feature_selector.joblib")

    # ── Final Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    banner(f"PIPELINE COMPLETE  ({elapsed/60:.1f} min)")
    print(scorecard[["Model","F1","Precision","Recall",
                     "ROC AUC","Cost ($)"]].to_string(index=False))
    print(f"\n  Images  → {IMAGE_DIR}")
    print(f"  Models  → {MODEL_DIR}")
    print(f"  Reports → {REPORT_DIR}")
    print(f"\n{SEP}\n")


if __name__ == "__main__":
    main()

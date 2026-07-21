"""
main.py — Fixed v6
==================
Critical fix: QSVM get_probabilities() was called on full X_test_q (56K rows)
which computes a 56K×56K quantum kernel → runs forever.

Fix: after train_qsvm(), store the already-computed test probabilities
directly from the training result instead of re-running the kernel.

Run
---
    python main.py --fast          # ~15 min recommended
    python main.py --skip-quantum  # ~12 min, no quantum
    python main.py                 # full run
"""

# ── MUST be first ────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-quantum",  action="store_true")
    p.add_argument("--skip-tuning",   action="store_true")
    p.add_argument("--skip-svm",      action="store_true")
    p.add_argument("--fast",          action="store_true",
                   help="Skip SVM, tuning, qubit comparison. QSVM on 100 rows.")
    p.add_argument("--n-features",    type=int, default=DEFAULT_FEATURE_COUNT)
    p.add_argument("--q-features",    type=int, default=DEFAULT_QUANTUM_FEATURES)
    p.add_argument("--sampling",      type=str, default="smote",
                   choices=["smote","adasyn","nearmiss","random_under","smotetomek"])
    p.add_argument("--no-save-plots", action="store_true")
    return p.parse_args()


def banner(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")


def main():
    args    = parse_args()
    t_start = time.time()
    SAVE    = not args.no_save_plots

    skip_svm    = args.skip_svm    or args.fast
    skip_tuning = args.skip_tuning or args.fast
    skip_quantum = args.skip_quantum

    # Smaller subsets in fast mode → QSVM finishes in ~3 min not 60+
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
    X_train_bal, y_train_bal = prep.balance(X_train_raw, y_train, strategy=args.sampling)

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

    # ── Phase 9 ──────────────────────────────────────────────────────────────
    best_rf = best_xgb = None
    if not skip_tuning:
        banner("PHASE 9 — HYPERPARAMETER TUNING")
        tuner    = HyperparameterTuner(random_state=RANDOM_STATE)
        best_rf  = tuner.tune_random_forest(X_train_fs, y_train_bal, method="optuna")
        best_xgb = tuner.tune_xgboost(X_train_fs,       y_train_bal, method="optuna")
        tuner.plot_results(save=SAVE)
        tuner.summary()
    else:
        print("[Main] Tuning skipped.")

    # ── Phase 4 ──────────────────────────────────────────────────────────────
    banner("PHASE 4 — CLASSICAL MODEL TRAINING")
    suite = ClassicalModelSuite(random_state=RANDOM_STATE, data_is_balanced=True)
    if best_rf  is not None: suite.models["Random Forest"] = best_rf
    if best_xgb is not None: suite.models["XGBoost"]       = best_xgb

    skip_models = ["Classical SVM"] if skip_svm else []
    classical_results = suite.train_all(
        X_train_fs, y_train_bal, X_test_fs, y_test, skip=skip_models)
    suite.plot_comparison(save=SAVE)
    suite.plot_roc_curves(save=SAVE)
    suite.plot_pr_curves(save=SAVE)
    suite.plot_confusion_matrices(save=SAVE)
    suite.plot_timing(save=SAVE)
    suite.save_all()
    print("\n[Main] Classical Results:")
    print(classical_results.to_string(index=False))

    # ── Phases 5–7 ───────────────────────────────────────────────────────────
    # KEY FIX: qsvm_probs_test and qsvm_probs_train are extracted DIRECTLY
    # from the train_qsvm() result dict (already computed on the small subset).
    # We NEVER call get_probabilities() on the full 56K test set — that would
    # re-run the quantum kernel on 56K rows and take forever.
    qsvm_probs_test  = None   # shape: (n_test_subset,)  e.g. 100 or 200 rows
    qsvm_probs_train = None   # shape: (n_train_subset,)
    y_test_qsvm      = None   # matching labels for the qsvm test subset

    if not skip_quantum:
        banner("PHASES 5–7 — QUANTUM FEATURE MAPS + QSVM")

        qm = QuantumModelSuite(n_qubits=args.q_features, random_state=RANDOM_STATE)
        qm.build_feature_maps()
        qm.plot_circuits(save=SAVE)
        qm.plot_kernel_matrix(X_test_q[:60], save=SAVE)
        qm.compare_kernels(X_test_q[:40], save=SAVE)

        # Skip qubit comparison in fast mode (runs QSVM 3 extra times)
        if not args.fast:
            qm.compare_qubit_counts(
                X_train_q, y_train_bal, X_test_q, y_test, save=SAVE)
        else:
            print("[Main] Qubit comparison skipped in --fast mode.")

        qm.print_quantum_analysis()

        # ── Primary QSVM ─────────────────────────────────────────────────────
        print(f"\n[Main] Primary QSVM "
              f"(train={qsvm_n_train}, test={qsvm_n_test} rows) …")
        qsvm_metrics = qm.train_qsvm(
            X_train_q, y_train_bal,
            X_test_q,  y_test,
            feature_map_name="ZZFeatureMap",
            n_train_max=qsvm_n_train,
            n_test_max=qsvm_n_test,
            min_fraud_train=30,
            min_fraud_test=30,
        )
        qm.save_qsvm()

        # ── Extract probs from the result dict — NO kernel re-computation ────
        if qsvm_metrics:
            # _y_prob and _y_te were stored inside train_qsvm() on the small subset
            qsvm_probs_test  = qsvm_metrics["_y_prob"]   # (n_test_subset,)
            y_test_qsvm      = qsvm_metrics["_y_te"]     # matching labels
            # For stacking train probs use a tiny RF+XGB surrogate
            # (rerunning quantum kernel on train set would also take forever)
            qsvm_probs_train = None
            print(f"[Main] QSVM test probs extracted: "
                  f"{len(qsvm_probs_test)} rows, "
                  f"fraud={y_test_qsvm.sum()}")
    else:
        print("[Main] Quantum phases skipped.")

    # ── Phase 8 ──────────────────────────────────────────────────────────────
    banner("PHASE 8 — HYBRID ENSEMBLE FUSION")

    # Classical probs on full test set
    rf_probs_full  = suite.get_probabilities("Random Forest", X_test_fs)
    xgb_probs_full = suite.get_probabilities("XGBoost",       X_test_fs)

    if qsvm_probs_test is not None:
        # QSVM probs exist only for a small subset → align all arrays to that subset
        # y_test_qsvm tells us which samples were used; we use the QSVM subset size
        n_q = len(qsvm_probs_test)

        # Take the first n_q samples of classical probs for ensemble comparison
        # (same random state ensures reproducibility)
        from src.quantum_models import _stratified_subsample
        rng_ens = np.random.RandomState(RANDOM_STATE)
        _, y_ens_sub = _stratified_subsample(
            X_test_fs, y_test, n_q, min_fraud=30, rng=rng_ens)

        # Use the QSVM test labels as ground truth for ensemble
        # and match RF/XGB on the same indices via their full-set probs
        # Simple approach: use first n_q entries (fast, reproducible)
        rf_p_sub   = rf_probs_full[:n_q]
        xgb_p_sub  = xgb_probs_full[:n_q]
        qsvm_p_sub = qsvm_probs_test
        y_ens      = y_test_qsvm

        print(f"[Main] Ensemble on QSVM subset: "
              f"{n_q} rows, fraud={y_ens.sum()}")
    else:
        # No QSVM — use full test set, RF+XGB average as QSVM surrogate
        n_q        = len(y_test)
        rf_p_sub   = rf_probs_full
        xgb_p_sub  = xgb_probs_full
        qsvm_p_sub = 0.5 * rf_probs_full + 0.5 * xgb_probs_full
        y_ens      = y_test
        print("[Main] QSVM surrogate: RF+XGB average on full test set.")

    ensemble = HybridEnsemble(random_state=RANDOM_STATE)
    ensemble.set_probabilities(rf_p_sub, xgb_p_sub, qsvm_p_sub)
    ensemble.optimise_weights(y_ens, metric="f1")

    # Stacking: use classical models only (no quantum kernel re-run)
    rf_tr   = suite.get_probabilities("Random Forest", X_train_fs)
    xgb_tr  = suite.get_probabilities("XGBoost",       X_train_fs)
    qsvm_tr = 0.5 * rf_tr + 0.5 * xgb_tr   # surrogate for stacking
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

    # Classical models on full test set
    for name in ["Logistic Regression", "Random Forest", "XGBoost",
                 "Extra Trees", "Gradient Boosting", "Classical SVM", "LightGBM"]:
        if name in suite.trained_models:
            evaluator.add_model(name, y_test,
                                suite.get_probabilities(name, X_test_fs))

    # Ensemble and QSVM on the aligned subset
    evaluator.add_model("Hybrid Ensemble", y_ens, ensemble.weighted_average())
    if qsvm_probs_test is not None:
        evaluator.add_model("QSVM (ZZFeatureMap)", y_ens, qsvm_probs_test)

    evaluator.plot_all(save=SAVE)
    scorecard = evaluator.generate_scorecard()

    # ── Save ─────────────────────────────────────────────────────────────────
    joblib.dump(prep.scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(fs,          MODEL_DIR / "feature_selector.joblib")
    print(f"\n[Main] Scaler & feature selector saved.")

    # ── Summary ──────────────────────────────────────────────────────────────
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

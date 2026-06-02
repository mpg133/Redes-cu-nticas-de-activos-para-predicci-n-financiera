"""phases/phase3.py — NG-RC baseline + CP3.1–CP3.12."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (
    K_STEPS, S_STEP, ALPHAS, REFERENCE_TICKER, RESULTS_DIR,
)
import models as mdl
import validation as val
import events as ev


def run(
    X_norm: pd.DataFrame,
    candidate_features: list[str],
    valid_mask: pd.Series,
    dates: pd.DatetimeIndex,
    close: pd.DataFrame,
    clusters: list[dict],
    labels: pd.Series,
    show: bool = False,
) -> tuple:
    """Reservorio NG-RC, regresión, clasificación y CP3.1–CP3.12."""
    print("\n" + "=" * 55)
    print("  FASE 3 — NG-RC Baseline")
    print("=" * 55)

    plot_dir  = None if show else RESULTS_DIR
    n_dates   = len(dates)
    train_end = dates[int(n_dates * 0.70)]
    val_end   = dates[int(n_dates * 0.85)]

    train_mask = (X_norm.index <= train_end) & valid_mask
    val_mask_  = (X_norm.index > train_end) & (X_norm.index <= val_end) & valid_mask
    test_mask  = (X_norm.index > val_end) & valid_mask

    #n_total = len(X_norm)
    #n_valid = int(valid_mask.sum())
    #n_tr    = int(train_mask.sum())
    #n_va    = int(val_mask_.sum())
    #n_te    = int(test_mask.sum())
    #print(f"\n[fase3] Distribución de muestras:")
    #print(f"  Total X_norm:    {n_total}")
    #print(f"  Válidas:         {n_valid}  ({n_valid/n_total:.1%})")
    #print(f"  Train (≤{train_end.date()}):  {n_tr}  ({n_tr/n_valid:.1%} de válidas)")
    #print(f"  Val   (≤{val_end.date()}):  {n_va}  ({n_va/n_valid:.1%} de válidas)")
    #print(f"  Test  (resto):   {n_te}  ({n_te/n_valid:.1%} de válidas)")
    #print(f"  Sin asignar:     {n_valid - n_tr - n_va - n_te}  (warmup / NaN)")

    # Reservorio
    print(f"\n[fase3] Construyendo reservorio  "
          f"(d={len(candidate_features)}, k={K_STEPS}, s={S_STEP})…")
   
    O_full, dates_O = mdl.build_observation_matrix(
        X_norm, k=K_STEPS, s=S_STEP, feature_cols=candidate_features
    )
    val.check_reservoir_dim(O_full, d=len(candidate_features), k=K_STEPS)

    train_dates = set(X_norm[train_mask].index)
    val_dates   = set(X_norm[val_mask_].index)
    test_dates  = set(X_norm[test_mask].index)

    idx_tr = np.array([d in train_dates for d in dates_O])
    idx_va = np.array([d in val_dates   for d in dates_O])
    idx_te = np.array([d in test_dates  for d in dates_O])

    O_train = O_full[idx_tr]; O_val = O_full[idx_va]; O_test = O_full[idx_te]
    dates_O_train = dates_O[idx_tr]
    dates_O_val   = dates_O[idx_va]
    dates_O_test  = dates_O[idx_te]

    print(f"[fase3] Train={len(O_train)}  Val={len(O_val)}  Test={len(O_test)} días")
    
    # Baselines
    print("\n[fase3] Calculando métricas de referencia…")
    
    y_cls_full    = val.build_classification_targets(clusters, dates,
                                                     lead_min=8, lead_max=12)
    y_ret_val     = (val.build_regression_targets(
        close, dates_O_val, reference_ticker=REFERENCE_TICKER
    )["ret_S5"].to_numpy())
    
    y_cls_val_arr = (y_cls_full.reindex(dates_O_val)
                     .fillna(0).astype(int).to_numpy())

    baseline_metrics = mdl.compute_baseline_metrics(
        y_true_reg=y_ret_val, y_true_cls=y_cls_val_arr, dates=dates_O_val,
    )
    
    # CP3.4 sanity check
    print("\n[fase3] CP3.4 — Train loss vs k…")
    reg_targets_full = val.build_regression_targets(
        close, dates, reference_ticker=REFERENCE_TICKER
    )
    val.check_train_loss_vs_k(
        X_norm=X_norm, feature_cols=candidate_features,
        targets=reg_targets_full, train_mask=train_mask,
        alpha=1e-4, results_dir=plot_dir,
    )
   
    # CP3.2 / CP3.3 EL reservorio empieza a predecir
    print("\n[fase3] CP3.2/CP3.3 — Regresión…")
    reg_targets_train = val.build_regression_targets(
        close, dates_O_train, reference_ticker=REFERENCE_TICKER
    )
    reg_targets_val_ = val.build_regression_targets(
        close, dates_O_val, reference_ticker=REFERENCE_TICKER
    )
    reg_results = val.run_regression_phase(
        O_train=O_train, O_val=O_val,
        targets_train=reg_targets_train, targets_val=reg_targets_val_,
        dates_train=dates_O_train, dates_val=dates_O_val,
        close=close, reference_ticker=REFERENCE_TICKER, alphas=ALPHAS,
    )
    if "_models" in reg_results and "ret_S5" in reg_results["_models"]:
        W5        = reg_results["_models"]["ret_S5"]["W_out"]
        y_pred_s5 = mdl.predict_ngrc(O_val, W5)
        y_true_s5 = reg_targets_val_["ret_S5"].reindex(dates_O_val).to_numpy()
        val.plot_ngrc_regression(
            dates_val=dates_O_val, y_true=y_true_s5, y_pred=y_pred_s5,
            horizon=5, results_dir=plot_dir,
        )
   
    # CP3.5 / CP3.6
    print("\n[fase3] CP3.5/CP3.6 — Clasificación…")
    y_cls_train_arr = (y_cls_full.reindex(dates_O_train)
                       .fillna(0).astype(int).to_numpy())
    y_cls_test_arr  = (y_cls_full.reindex(dates_O_test)
                       .fillna(0).astype(int).to_numpy())
    
    cls_results = val.run_classification_phase(
        O_train=O_train, O_val=O_val, O_test=O_test,
        y_cls_train=y_cls_train_arr, y_cls_val=y_cls_val_arr,
        y_cls_test=y_cls_test_arr,
        dates_train=dates_O_train, dates_val=dates_O_val, dates_test=dates_O_test,
        clusters=clusters, baseline_metrics=baseline_metrics, alphas=ALPHAS,
    )
    val.plot_classification_scores(
        dates_val=dates_O_val, dates_test=dates_O_test,
        scores_val=cls_results["scores_val"], scores_test=cls_results["scores_test"],
        y_val=y_cls_val_arr.astype(float), y_test=y_cls_test_arr.astype(float),
        theta=cls_results["theta"], clusters=clusters, results_dir=plot_dir,
    )
    val.plot_lead_time_histogram(
        lead_times=cls_results["lead_times"], results_dir=plot_dir,
    )
   
    # Resumen JSON
    phase3_summary = {
        "reservoir": {"d": len(candidate_features), "k": K_STEPS,
                      "s": S_STEP, "dim_total": O_full.shape[1]},
        "regression": {
            h: {k: v for k, v in m.items() if k != "alpha"}
            for h, m in reg_results.items()
            if h not in ("_models",) and isinstance(m, dict)
        },
        "classification": {
            "val_f1":   cls_results["val"]["f1"],
            "test_f1":  cls_results["test"]["f1"],
            "auc_val":  cls_results["auc_val"],
            "auc_test": cls_results["auc_test"],
            "theta":    cls_results["theta"],
            "mean_lead_time": cls_results["mean_lead"],
            "n_events_detected": len(cls_results["lead_times"]),
        },
        "baselines": baseline_metrics,
    }
    with open(RESULTS_DIR / "phase3_summary.json", "w") as f:
        json.dump(phase3_summary, f, indent=2, default=str)
    print("[fase3] Resumen guardado: phase3_summary.json")

    # CP3.7–CP3.12
    print("\n" + "─" * 55)
    print("  FASE 3 — Validaciones avanzadas CP3.7–CP3.12")
    print("─" * 55)

    val.check_model_stability(
        O_train=O_train, y_train=y_cls_train_arr.astype(float),
        O_val=O_val,     y_val=y_cls_val_arr.astype(float),
        alpha=cls_results["alpha"], theta=cls_results["theta"],
        results_dir=plot_dir,
    )
    val.check_alpha_sensitivity(
        O_train=O_train, y_train=y_cls_train_arr.astype(float),
        O_val=O_val,     y_val=y_cls_val_arr.astype(float),
        alphas=ALPHAS, best_alpha=cls_results["alpha"], results_dir=plot_dir,
    )
    dist_val = val.check_prediction_distribution(
        scores=cls_results["scores_val"], y=y_cls_val_arr.astype(float),
        theta=cls_results["theta"], label="val", results_dir=plot_dir,
    )
    dist_test = val.check_prediction_distribution(
        scores=cls_results["scores_test"], y=y_cls_test_arr.astype(float),
        theta=cls_results["theta"], label="test", results_dir=plot_dir,
    )
    separation = val.check_class_separation(
        scores_val=cls_results["scores_val"],
        scores_test=cls_results["scores_test"],
        y_val=y_cls_val_arr.astype(float),
        y_test=y_cls_test_arr.astype(float),
        results_dir=plot_dir,
    )
    wf_results = val.walk_forward_validation(
        O_full=O_full, dates_O=dates_O, y_cls=y_cls_full,
        alpha=cls_results["alpha"], theta=cls_results["theta"],
        n_folds=6, initial_frac=0.55, results_dir=plot_dir,
    )
    val.check_nonlinear_contribution(
        O_full=O_full, d=len(candidate_features), k=K_STEPS,
        y_train=y_cls_train_arr.astype(float), y_val=y_cls_val_arr.astype(float),
        idx_train=idx_tr, idx_val=idx_va,
        alpha=cls_results["alpha"], theta=cls_results["theta"],
        results_dir=plot_dir,
    )

    print("\n✓ Fase 3 completada — CP3.1–CP3.12.")
    return (
        cls_results, baseline_metrics,
        O_full, dates_O, idx_tr, idx_va, idx_te,
        O_train, O_val, O_test,
        dates_O_train, dates_O_val, dates_O_test,
        y_cls_train_arr, y_cls_val_arr, y_cls_test_arr,
    )
    
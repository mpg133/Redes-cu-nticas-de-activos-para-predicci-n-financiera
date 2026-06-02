"""phases/phase35.py — NG-RC con etiquetado extendido [lead 6–20 d]."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import ALPHAS, K_STEPS, REFERENCE_TICKER, RESULTS_DIR
import models as mdl
import validation as val
import events as ev
from validation.ngrc_checks import _auc_score as _auc


def run(
    cls_results: dict,
    baseline_metrics: dict,
    O_full: np.ndarray,
    dates_O: pd.DatetimeIndex,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    idx_te: np.ndarray,
    O_train: np.ndarray,
    O_val: np.ndarray,
    O_test: np.ndarray,
    dates_O_train: pd.DatetimeIndex,
    dates_O_val: pd.DatetimeIndex,
    dates_O_test: pd.DatetimeIndex,
    y_cls_train_arr: np.ndarray,
    y_cls_val_arr: np.ndarray,
    y_cls_test_arr: np.ndarray,
    X_norm: pd.DataFrame,
    candidate_features: list[str],
    clusters: list[dict],
    show: bool = False,
) -> None:
    """Etiquetado extendido, ridge ponderada, comparativa y CP3.5-ext–CP3.12-ext."""
    print("\n" + "=" * 55)
    print("  FASE 3.5 — NG-RC etiquetado extendido [lead 6–20 d]")
    print("=" * 55)

    plot_dir = None if show else RESULTS_DIR

    # Etiquetas extendidas
    y_ext_full  = ev.build_extended_labels(clusters, dates_O, lead_min=6, lead_max=20)
    y_ext_train = y_ext_full.reindex(dates_O_train).fillna(0).astype(int).to_numpy()
    y_ext_val   = y_ext_full.reindex(dates_O_val).fillna(0).astype(int).to_numpy()
    y_ext_test  = y_ext_full.reindex(dates_O_test).fillna(0).astype(int).to_numpy()

    n_pos_tr = int(y_ext_train.sum())
    n_pos_va = int(y_ext_val.sum())
    n_pos_te = int(y_ext_test.sum())
    print(f"[fase3.5] Positivos — train: {n_pos_tr}  val: {n_pos_va}  test: {n_pos_te}")
    print(f"[fase3.5] Tasa positiva — train: {n_pos_tr/len(y_ext_train):.1%}  "
          f"val: {n_pos_va/len(y_ext_val):.1%}  test: {n_pos_te/len(y_ext_test):.1%}")

    # Selección de α con ridge ponderada
    print("\n[fase3.5] Seleccionando α con entrenamiento ponderado…")
    valid_tr = ~np.isnan(y_ext_train.astype(float))
    valid_va = ~np.isnan(y_ext_val.astype(float))
    valid_te = ~np.isnan(y_ext_test.astype(float))

    best_alpha_ext = None
    best_score_ext = float("inf")
    for a in ALPHAS:
        W_tmp   = mdl.train_ngrc_weighted(
            O_train[valid_tr], y_ext_train[valid_tr].astype(float), alpha=a
        )
        sc_va   = mdl.predict_ngrc(O_val[valid_va], W_tmp)
        auc_tmp = _auc(sc_va, y_ext_val[valid_va].astype(int))
        neg_auc = -auc_tmp if np.isfinite(auc_tmp) else 0.0
        if neg_auc < best_score_ext:
            best_score_ext = neg_auc
            best_alpha_ext = a
    print(f"[fase3.5] Mejor α: {best_alpha_ext:.1e}  (AUC val={-best_score_ext:.4f})")

    # Entrenar modelo extendido
    W_ext = mdl.train_ngrc_weighted(
        O_train[valid_tr], y_ext_train[valid_tr].astype(float), alpha=best_alpha_ext
    )
    scores_ext_val  = mdl.predict_ngrc(O_val,  W_ext)
    scores_ext_test = mdl.predict_ngrc(O_test, W_ext)

    # Calibrar θ y evaluar
    theta_ext, _ = val.calibrate_threshold(scores_ext_val, y_ext_val.astype(float))
    cls_ext = val.evaluate_classification(
        scores_val=scores_ext_val,
        scores_test=scores_ext_test,
        y_val=y_ext_val[valid_va].astype(float),
        y_test=y_ext_test[valid_te].astype(float),
        dates_val=dates_O_val[valid_va],
        dates_test=dates_O_test[valid_te],
        clusters=clusters,
        baseline_metrics=baseline_metrics,
        theta=theta_ext,
    )

    # CP3.7–CP3.12 con etiquetado extendido
    print("\n[fase3.5] Validaciones avanzadas (etiquetado extendido)…")
    stab_ext = val.check_model_stability(
        O_train=O_train, y_train=y_ext_train.astype(float),
        O_val=O_val,     y_val=y_ext_val.astype(float),
        alpha=best_alpha_ext, theta=theta_ext, results_dir=None,
    )
    dist_ext = val.check_prediction_distribution(
        scores=scores_ext_val, y=y_ext_val.astype(float),
        theta=theta_ext, label="val_ext", results_dir=plot_dir,
    )
    sep_ext = val.check_class_separation(
        scores_val=scores_ext_val,  scores_test=scores_ext_test,
        y_val=y_ext_val.astype(float), y_test=y_ext_test.astype(float),
        results_dir=plot_dir,
    )
    wf_ext = val.walk_forward_validation(
        O_full=O_full, dates_O=dates_O, y_cls=y_ext_full,
        alpha=best_alpha_ext, theta=theta_ext,
        n_folds=6, initial_frac=0.55, results_dir=plot_dir,
    )
    nonlin_ext = val.check_nonlinear_contribution(
        O_full=O_full, d=len(candidate_features), k=K_STEPS,
        y_train=y_ext_train.astype(float), y_val=y_ext_val.astype(float),
        idx_train=idx_tr, idx_val=idx_va,
        alpha=best_alpha_ext, theta=theta_ext, results_dir=plot_dir,
    )

    # Tabla comparativa
    dist_val_p3 = val.check_prediction_distribution(
        scores=cls_results["scores_val"], y=y_cls_val_arr.astype(float),
        theta=cls_results["theta"], label="val_p3", results_dir=None,
    )
    sep_p3 = val.check_class_separation(
        scores_val=cls_results["scores_val"],
        scores_test=cls_results["scores_test"],
        y_val=y_cls_val_arr.astype(float),
        y_test=y_cls_test_arr.astype(float),
        results_dir=None,
    )
    wf_p3 = val.walk_forward_validation(
        O_full=O_full, dates_O=dates_O,
        y_cls=val.build_classification_targets(clusters, dates_O, lead_min=8, lead_max=12),
        alpha=cls_results["alpha"], theta=cls_results["theta"],
        n_folds=6, initial_frac=0.55, results_dir=None,
    )
    nonlin_p3 = val.check_nonlinear_contribution(
        O_full=O_full, d=len(candidate_features), k=K_STEPS,
        y_train=y_cls_train_arr.astype(float), y_val=y_cls_val_arr.astype(float),
        idx_train=idx_tr, idx_val=idx_va,
        alpha=cls_results["alpha"], theta=cls_results["theta"], results_dir=None,
    )
    stab_p3 = val.check_model_stability(
        O_train=O_train, y_train=y_cls_train_arr.astype(float),
        O_val=O_val,     y_val=y_cls_val_arr.astype(float),
        alpha=cls_results["alpha"], theta=cls_results["theta"], results_dir=None,
    )

    print(f"\n── Comparativa NG-RC puntual vs. extendido ──────────────────────────────")
    print(f"  {'Métrica':<28}  {'Puntual (8-12d)':>16}  {'Extendido (6-20d)':>18}")
    print(f"  {'-'*28}  {'-'*16}  {'-'*18}")
    rows = [
        ("Positivos train",    f"{int(y_cls_train_arr.sum())}",
                               f"{n_pos_tr}"),
        ("Tasa positiva train", f"{y_cls_train_arr.mean():.1%}",
                               f"{n_pos_tr/len(y_ext_train):.1%}"),
        ("AUC val",            f"{cls_results['auc_val']:.4f}",
                               f"{cls_ext['auc_val']:.4f}"),
        ("AUC test",           f"{cls_results['auc_test']:.4f}",
                               f"{cls_ext['auc_test']:.4f}"),
        ("F1 val",             f"{cls_results['val']['f1']:.4f}",
                               f"{cls_ext['val']['f1']:.4f}"),
        ("F1 test",            f"{cls_results['test']['f1']:.4f}",
                               f"{cls_ext['test']['f1']:.4f}"),
        ("Lead time medio",    f"{cls_results['mean_lead']:.1f} días",
                               f"{cls_ext['mean_lead']:.1f} días"),
        ("Bootstrap CV(F1)",   f"{stab_p3['cv_f1']:.1%}",
                               f"{stab_ext['cv_f1']:.1%}"),
        ("KS p-value (val)",   f"{dist_val_p3.get('ks_pvalue', float('nan')):.4f}",
                               f"{dist_ext.get('ks_pvalue', float('nan')):.4f}"),
        ("Walk-fwd AUC medio", f"{wf_p3['mean_auc']:.4f}",
                               f"{wf_ext['mean_auc']:.4f}"),
        ("ΔAUC no lineal",     f"{nonlin_p3['delta_auc']:+.4f}",
                               f"{nonlin_ext['delta_auc']:+.4f}"),
    ]
    for label, v_p3, v_ext in rows:
        print(f"  {label:<28}  {v_p3:>16}  {v_ext:>18}")

    # Guardar resumen
    fase35_summary = {
        "labeling": {
            "type": "extended_window", "lead_min": 6, "lead_max": 20,
            "n_positive_train": n_pos_tr, "n_positive_val": n_pos_va,
            "n_positive_test":  n_pos_te,
            "class_balance_train": float(n_pos_tr / len(y_ext_train)),
        },
        "model": {"alpha": best_alpha_ext, "theta": float(theta_ext)},
        "classification": {
            "val_f1":  cls_ext["val"]["f1"], "test_f1":  cls_ext["test"]["f1"],
            "auc_val": cls_ext["auc_val"],   "auc_test": cls_ext["auc_test"],
            "mean_lead_time":    cls_ext["mean_lead"],
            "n_events_detected": len(cls_ext["lead_times"]),
        },
        "advanced": {
            "bootstrap_cv_f1":   stab_ext["cv_f1"],
            "ks_pvalue_val":     dist_ext.get("ks_pvalue"),
            "mannwhitney_p_val": sep_ext["val"].get("p_value"),
            "walkfwd_mean_auc":  wf_ext["mean_auc"],
            "delta_auc_nonlin":  nonlin_ext["delta_auc"],
        },
        "criteria_met": {
            "auc_test_ge_065":  cls_ext["auc_test"] >= 0.65,
            "f1_test_ge_025":   cls_ext["test"]["f1"] >= 0.25,
            "lead_time_ge_8d":  cls_ext["mean_lead"] >= 8.0,
            "ks_pvalue_le_010": (dist_ext.get("ks_pvalue") or 1.0) <= 0.10,
        },
    }
    with open(RESULTS_DIR / "fase3_extended_summary.json", "w") as f:
        json.dump(fase35_summary, f, indent=2, default=str)
    print("[fase3.5] Resumen guardado: fase3_extended_summary.json")

    criteria  = fase35_summary["criteria_met"]
    n_met     = sum(criteria.values())
    print(f"\n  Criterios mínimos para Fase 4: {n_met}/4 cumplidos")
    for k_crit, v_crit in criteria.items():
        print(f"    {'✓' if v_crit else '✗'}  {k_crit}")
    print("\n  → PROCEDER A FASE 4 (QRC) ✓" if n_met >= 3
          else "\n  → BASELINE DOCUMENTADO — proceder a Fase 4 igualmente")

    print("\n✓ Fase 3.5 completada.")

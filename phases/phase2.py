"""phases/phase2.py — Ingeniería de características (grupos A, B, C, D, F)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DENSITY_WINDOW, QEWS_NORM_WIN, NORM_WINDOW, REFERENCE_TICKER, RESULTS_DIR,
)
import preprocessing as pp
import validation as val
import qna as q


def run(
    psi: np.ndarray,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dates: pd.DatetimeIndex,
    eri: np.ndarray,
    qews: np.ndarray,
    clusters: list[dict],
    labels: pd.Series,
    show: bool = False,
) -> tuple[pd.DataFrame, list[str], pd.Series, object]:
    """Grupos D/A/B/C/F → matriz normalizada → selección top-15 Spearman."""
    print("\n" + "=" * 55)
    print("  FASE 2 — Ingeniería de características")
    print("=" * 55)

    plot_dir  = None if show else RESULTS_DIR
    n_dates   = len(dates)
    train_end = dates[int(n_dates * 0.70)]

    # Grupo D — señales QNA extendidas
    print("\n[fase2] Calculando eigenvalores de ρ(t)…  (puede tardar ~1-2 min)")
    rho_eigvals = q.compute_rho_eigenvalues(psi, window=DENSITY_WINDOW, k=3)
    feat_d = pp.build_group_d(eri, qews, rho_eigvals, dates)
    val.plot_feature_overview(feat_d, clusters, group_name="D", results_dir=plot_dir)
    val.plot_event_study(feat_d, clusters, group_name="D", results_dir=plot_dir)

    # Grupo A — características técnicas de precio
    print("\n[fase2] Construyendo Grupo A…")
    feat_a = pp.build_group_a(close, volume, dates, reference_ticker=REFERENCE_TICKER)
    val.plot_feature_overview(feat_a, clusters, group_name="A", results_dir=plot_dir)
    val.plot_event_study(feat_a, clusters, group_name="A", results_dir=plot_dir)

    # Grupo B — red de correlación dinámica
    print("\n[fase2] Calculando matrices de correlación rodante…  (puede tardar ~1-2 min)")
    corr_matrices = pp.compute_rolling_corr_matrices(close, dates, window=DENSITY_WINDOW)
    feat_b = pp.build_group_b(corr_matrices, dates, theta=0.6)
    val.plot_feature_overview(feat_b, clusters, group_name="B", results_dir=plot_dir)
    val.plot_event_study(feat_b, clusters, group_name="B", results_dir=plot_dir)

    # Grupo C — entropía estructural (Louvain)
    print("\n[fase2] Calculando entropía estructural…  (puede tardar ~2-3 min)")
    feat_c = pp.build_group_c(corr_matrices, dates, theta=0.6)
    val.plot_feature_overview(feat_c, clusters, group_name="C", results_dir=plot_dir)
    val.plot_event_study(feat_c, clusters, group_name="C", results_dir=plot_dir)

    # Grupo F — RQA
    print("\n[fase2] Calculando métricas RQA…  (puede tardar ~3-5 min)")
    feat_f = pp.build_group_f(close, qews, dates, reference_ticker=REFERENCE_TICKER,
                               window=DENSITY_WINDOW)
    val.plot_feature_overview(feat_f, clusters, group_name="F", results_dir=plot_dir)
    val.plot_event_study(feat_f, clusters, group_name="F", results_dir=plot_dir)

    # Guardar grupos individuales
    for name, feat in [("d", feat_d), ("a", feat_a), ("b", feat_b),
                        ("c", feat_c), ("f", feat_f)]:
        feat.to_parquet(RESULTS_DIR / f"features_{name}.parquet")
    print("[fase2] Features individuales guardadas.")

    # Matriz de features completa
    print("\n[fase2] Construyendo matriz de features completa…")
    _X_raw, X_norm, _y_labels, valid_mask = pp.build_feature_matrix(
        feat_d=feat_d, feat_a=feat_a, feat_b=feat_b, feat_c=feat_c, feat_f=feat_f,
        labels=labels,
        norm_window=QEWS_NORM_WIN,
        train_end=train_end,
        results_dir=RESULTS_DIR,
    )

    # Selección de features — solo sobre período de train
    train_mask       = (X_norm.index <= train_end) & valid_mask
    X_train          = X_norm[train_mask]
    y_binary_train   = (_y_labels[train_mask] != 0).astype(int)

    print("\n[fase2] Ranking de Spearman…")
    spearman_df = pp.spearman_ranking(X_train, y_binary_train)

    print("\n[fase2] Verificando separación RQA…")
    pp.check_rqa_separation(X_train, y_binary_train)

    print("\n[fase2] Seleccionando top-15 candidatas…")
    candidate_features = pp.select_top_k(spearman_df, k=15)
    pp.plot_feature_importance(spearman_df, candidate_features, results_dir=RESULTS_DIR)

    pd.Series(candidate_features, name="feature").to_csv(
        RESULTS_DIR / "candidate_features.csv", index=False
    )
    print("[fase2] Pool de candidatas guardado: candidate_features.csv")
    print("\n✓ Fase 2 completada.")
    return X_norm, candidate_features, valid_mask, corr_matrices

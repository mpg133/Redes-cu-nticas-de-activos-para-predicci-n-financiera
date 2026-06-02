"""phases/phase0.py — Integridad de datos, estados cuánticos y catálogo de eventos."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DENSITY_WINDOW, QEWS_NORM_WIN, EVENT_THRESHOLD,
    NORM_WINDOW, REFERENCE_TICKER, RESULTS_DIR,
)
import preprocessing as pp
import events as ev
import qna as q
import validation as val


def run(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    show: bool = False,
) -> tuple[np.ndarray, pd.DatetimeIndex, list[str], list[dict], pd.Series]:
    """CP0.1–CP0.4: integridad de datos, estados cuánticos y catálogo."""
    print("\n" + "=" * 55)
    print("  FASE 0 — Integridad de datos")
    print("=" * 55)

    T, N = close.shape
    print(f"\n  Activos: {N}  Días: {T}  "
          f"Rango: {close.index[0].date()} → {close.index[-1].date()}")

    nan_frac = close.isna().mean()
    problem  = nan_frac[nan_frac > 0.01]
    print(f"  CP0.1 — >1% NaN: "
          f"{'ninguno ✓' if len(problem) == 0 else problem.to_dict()}")

    bad_streaks: dict[str, int] = {}
    for col in close.columns:
        s = close[col].isna().astype(int)
        if s.sum() == 0:
            continue
        groups  = s.ne(s.shift()).cumsum()
        max_run = int(s.groupby(groups).sum().max())
        if max_run > 5:
            bad_streaks[col] = max_run
    if bad_streaks:
        print(f"  CP0.1 — Huecos >5d: {bad_streaks}  ← REVISAR")
    else:
        print("  CP0.1 — Huecos >5d: ninguno ✓")

    n_zero = (close <= 0).sum().sum()
    print(f"  CP0.2 — Precios ≤ 0: {n_zero}  {'✓' if n_zero == 0 else 'ERROR'}")
    all_zero_vol = (volume == 0).all(axis=1).sum()
    print(f"  CP0.2 — Días volumen=0 global: {all_zero_vol}")
    if REFERENCE_TICKER not in close.columns:
        print(f"  ERROR: {REFERENCE_TICKER} no está en los datos.")
    else:
        print(f"  CP0.1 — {REFERENCE_TICKER} presente ✓")

    # Estados cuánticos
    psi, dates, tickers = pp.build_quantum_states(close, volume, norm_window=NORM_WINDOW)

    # ERI / QEWS / detección de eventos
    print("\n[fase0] Calculando ERI…  (puede tardar ~1-2 min)")
    eri        = q.compute_eri(psi, window=DENSITY_WINDOW)
    qews       = q.compute_qews(eri, norm_window=QEWS_NORM_WIN)
    event_mask = q.detect_events(qews, threshold=EVENT_THRESHOLD)
    print(f"[fase0] Eventos detectados (threshold={EVENT_THRESHOLD}): {event_mask.sum()}")

    # Catálogo de eventos y etiquetas de predicción
    clusters = ev.find_event_clusters(event_mask, dates)
    clusters = ev.label_event_directions(clusters, close, reference_ticker=REFERENCE_TICKER)
    labels   = ev.build_prediction_labels(clusters, dates)

    val.check_data_near_events(close, clusters)
    ev.print_catalog_summary(clusters, labels)

    frac = (labels != 0).mean()
    print(f"  CP0.3 — {frac:.1%} días etiquetados  "
          f"({'OK' if 0.02 <= frac <= 0.10 else 'REVISAR'})")

    n          = len(dates)
    train_end  = dates[int(n * 0.70)]
    val_end    = dates[int(n * 0.85)]
    tr_ev  = [e for e in clusters if e["peak_date"] <= train_end]
    va_ev  = [e for e in clusters if train_end < e["peak_date"] <= val_end]
    te_ev  = [e for e in clusters if e["peak_date"] > val_end]
    print(f"  CP0.4 — Train: {len(tr_ev)}  Val: {len(va_ev)}  Test: {len(te_ev)} eventos")

    # Plots y artefactos
    plot_dir = None if show else RESULTS_DIR
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val.plot_qews_overview(
        qews=qews, eri=eri, event_mask=event_mask, dates=dates,
        close=close, reference_ticker=REFERENCE_TICKER,
        threshold=EVENT_THRESHOLD, clusters=clusters, results_dir=plot_dir,
    )
    val.plot_cluster_zoom(clusters=clusters, close=close,
                          reference_ticker=REFERENCE_TICKER, results_dir=plot_dir)

    # Guardar señales para fase1 (carga en lugar de recomputar)
    pd.DataFrame({
        "date": dates, "eri": eri, "qews": qews,
        "event": event_mask.astype(int), "label": labels.to_numpy(),
    }).set_index("date").to_parquet(RESULTS_DIR / "signals.parquet")
    print(f"[fase0] Señales guardadas: signals.parquet")

    print("\n✓ Fase 0 completada.")
    return psi, dates, tickers, clusters, labels

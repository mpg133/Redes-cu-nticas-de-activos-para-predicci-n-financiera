"""phases/phase1.py — CP1.1–CP1.6: validación de señal QNA/QEWS."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DENSITY_WINDOW, QEWS_NORM_WIN, REFERENCE_TICKER,
    EXPECTED_WARMUP, RESULTS_DIR,
)
import qna as q
import validation as val


def run(
    psi: np.ndarray,
    dates: pd.DatetimeIndex,
    close: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carga señales de fase0 y ejecuta CP1.1–CP1.6. Devuelve (eri, qews, event_mask)."""
    print("\n" + "=" * 55)
    print("  FASE 1 — Señal QNA / QEWS")
    print("=" * 55)

    # Cargar señales pre-computadas por fase0 para evitar recomputar ERI (~2 min)
    signals    = pd.read_parquet(RESULTS_DIR / "signals.parquet")
    eri        = signals["eri"].to_numpy()
    qews       = signals["qews"].to_numpy()
    event_mask = signals["event"].to_numpy().astype(bool)

    train_end_idx = int(len(dates) * 0.70)

    verify_res = q.verify_density_matrix(psi, window=DENSITY_WINDOW, sample_dates=10)
    val.check_density_matrix(verify_res)
    val.check_eri_range(eri)
    val.check_qews_stats(qews, train_end_idx=train_end_idx)
    val.check_anticipation(qews, event_mask, dates)
    val.check_cross_correlation(qews, close, dates,
                                reference_ticker=REFERENCE_TICKER,
                                results_dir=RESULTS_DIR)
    val.check_warmup(qews, eri, dates, expected_warmup=EXPECTED_WARMUP)

    print("\n✓ Fase 1 completada.")
    return eri, qews, event_mask

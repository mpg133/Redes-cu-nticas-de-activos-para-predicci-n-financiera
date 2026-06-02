"""
preprocessing/group_f.py — Grupo F: análisis de recurrencia (RQA).

Features (calculadas sobre ventanas de 60 días):
    rr_ret    — Recurrence Rate sobre retornos de QQQ
    det_ret   — Determinism sobre retornos de QQQ
    lam_ret   — Laminarity sobre retornos de QQQ
    tt_ret    — Trapping Time sobre retornos de QQQ
    rr_qews   — Recurrence Rate sobre QEWS
    det_qews  — Determinism sobre QEWS
    lam_qews  — Laminarity sobre QEWS
    tt_qews   — Trapping Time sobre QEWS

Total: 8 features.

Implementación pura NumPy — sin dependencias externas.
ε se calibra automáticamente para obtener RR ≈ TARGET_RR (10-15 %) en
cada ventana (búsqueda de bisección).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_RR   = 0.12   # RR objetivo para calibrar ε en cada ventana
_EPS_LO     = 1e-6
_EPS_HI     = 10.0
_BISECT_TOL = 1e-4
_BISECT_ITER = 40
_MIN_LEN    = 2      # longitud mínima de diagonal/vertical para DET/LAM (estándar RQA)


# ── Construcción de la Recurrence Plot ───────────────────────────────────────

def _distance_matrix(x: np.ndarray) -> np.ndarray:
    """Matriz de distancias Euclídeas ||x_i - x_j|| para una serie 1-D."""
    diff = x[:, None] - x[None, :]
    return np.abs(diff)


def _recurrence_matrix(x: np.ndarray, eps: float) -> np.ndarray:
    """Matriz de recurrencia binaria R_ij = 1 si ||x_i - x_j|| ≤ ε.
       Marca con 1 todos los pares de tiempos donde el sistema está en estados similares 
    """
    D = _distance_matrix(x)
    return (D <= eps).astype(np.uint8)


def _calibrate_eps(x: np.ndarray, target_rr: float = TARGET_RR) -> float:
    """Bisección para encontrar ε tal que RR ≈ target_rr.
       Se ajusta epsilon dinámicamente
    
    """
    n = len(x)
    total = n * n - n   # excluye diagonal

    lo, hi = _EPS_LO, _EPS_HI

    # Asegurar que hi da RR ≥ target
    D = _distance_matrix(x)
    np.fill_diagonal(D, np.inf)
    max_d = D[np.isfinite(D)].max() if np.isfinite(D).any() else 1.0
    hi = max_d + 1.0

    for _ in range(_BISECT_ITER):
        mid = (lo + hi) / 2.0
        R = _recurrence_matrix(x, mid)
        np.fill_diagonal(R, 0)
        rr = R.sum() / total
        if rr < target_rr:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < _BISECT_TOL:
            break
    return (lo + hi) / 2.0


# ── Métricas RQA ─────────────────────────────────────────────────────────────

def _rqa_metrics(R: np.ndarray, min_len: int = _MIN_LEN) -> dict[str, float]:
    """Calcula RR, DET, LAM, TT a partir de una Recurrence Matrix binaria."""
    n = len(R)
    R_nodiag = R.copy()
    np.fill_diagonal(R_nodiag, 0)

    total = n * n - n
    rr = float(R_nodiag.sum()) / total if total > 0 else float("nan")

    # ── DET: fracción de puntos en diagonales de longitud ≥ min_len ──────────
    det_points = 0
    all_diag_points = 0
    for k in range(-(n - 1), n):
        d = np.diag(R_nodiag, k)
        if len(d) < min_len:
            continue
        # Contar tramos consecutivos de 1
        runs = _run_lengths(d)
        all_diag_points += d.sum()
        det_points += sum(r for r in runs if r >= min_len)
    det = float(det_points) / float(all_diag_points) if all_diag_points > 0 else float("nan")

    # ── LAM + TT: métricas de líneas verticales ───────────────────────────────
    lam_points = 0
    tt_sum = 0
    tt_count = 0
    all_vert_points = 0
    for j in range(n):
        col = R_nodiag[:, j]
        runs = _run_lengths(col)
        all_vert_points += col.sum()
        for r in runs:
            if r >= min_len:
                lam_points += r
                tt_sum   += r
                tt_count += 1
    lam = float(lam_points) / float(all_vert_points) if all_vert_points > 0 else float("nan")
    tt  = float(tt_sum) / float(tt_count) if tt_count > 0 else float("nan")

    return {"rr": rr, "det": det, "lam": lam, "tt": tt}


def _run_lengths(arr: np.ndarray) -> list[int]:
    """Longitudes de tramos consecutivos de 1 en un array binario."""
    runs = []
    count = 0
    for v in arr:
        if v:
            count += 1
        elif count > 0:
            runs.append(count)
            count = 0
    if count > 0:
        runs.append(count)
    return runs


# ── Pipeline principal ────────────────────────────────────────────────────────

def _rqa_series(
    signal: np.ndarray,
    dates: pd.DatetimeIndex,
    window: int = 60,
    prefix: str = "",
) -> pd.DataFrame:
    """Aplica RQA en ventana deslizante sobre signal.

    Parameters
    ----------
    signal : np.ndarray [T]   — serie 1-D (retornos o QEWS)
    dates  : DatetimeIndex [T]
    window : días de la ventana
    prefix : prefijo para los nombres de columna ("ret" o "qews")
    """
    T = len(signal)
    rr_arr  = np.full(T, np.nan)
    det_arr = np.full(T, np.nan)
    lam_arr = np.full(T, np.nan)
    tt_arr  = np.full(T, np.nan)

    for t in range(window, T):
        x = signal[t - window : t]
        # Saltar si hay NaN
        if not np.isfinite(x).all():
            continue
        # Calibrar ε y calcular RP
        eps = _calibrate_eps(x)
        R   = _recurrence_matrix(x, eps)
        m   = _rqa_metrics(R)
        rr_arr[t]  = m["rr"]
        det_arr[t] = m["det"]
        lam_arr[t] = m["lam"]
        tt_arr[t]  = m["tt"]

    suffix = f"_{prefix}" if prefix else ""
    return pd.DataFrame({
        f"rr{suffix}":  rr_arr,
        f"det{suffix}": det_arr,
        f"lam{suffix}": lam_arr,
        f"tt{suffix}":  tt_arr,
    }, index=dates)


def build_group_f(
    close: pd.DataFrame,
    qews: np.ndarray,
    dates: pd.DatetimeIndex,
    reference_ticker: str = "QQQ",
    window: int = 60,
) -> pd.DataFrame:
    """Construye el DataFrame de features del Grupo F.

    Parameters
    ----------
    close            : DataFrame de precios (todos los tickers).
    qews             : np.ndarray [T] — señal QEWS del pipeline.
    dates            : DatetimeIndex [T] — fechas del pipeline.
    reference_ticker : ticker de referencia para los retornos.
    window           : días de la ventana RQA. Default: 60.

    Returns
    -------
    pd.DataFrame indexado por dates, 8 columnas.
    """
    # Retornos logarítmicos del índice de referencia
    px  = close[reference_ticker].reindex(dates)
    ret = np.log(px).diff().to_numpy(dtype=float)

    print(f"[group_f] Calculando RQA sobre retornos ({reference_ticker})…")
    df_ret  = _rqa_series(ret,  dates, window=window, prefix="ret")

    print(f"[group_f] Calculando RQA sobre QEWS…")
    df_qews = _rqa_series(qews, dates, window=window, prefix="qews")

    df = pd.concat([df_ret, df_qews], axis=1)

    n_valid = df.dropna().shape[0]
    print(f"[group_f] Features: {df.shape[1]}  |  filas válidas: {n_valid} / {len(df)}")
    return df

"""
preprocessing/group_b.py — Grupo B: red de correlación dinámica.

Features (ventana rodante de 60 días sobre los retornos logarítmicos):
    corr_density    — fracción de pares con |C_ij| > θ  (θ=0.6)
    lambda1_corr    — eigenvalor dominante de la matriz de correlación
    clust_coef      — coeficiente de clustering medio de la red binaria
    mean_corr       — media de |C_ij| sobre pares fuera de la diagonal

Total: 4 features.

Nota: compute_rolling_corr_matrices se expone para que group_c.py la reutilice
sin recalcular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rolling_corr_matrices(
    close: pd.DataFrame,
    dates: pd.DatetimeIndex,
    window: int = 60,
) -> np.ndarray:
    """Calcula matrices de correlación rodante de los retornos.

    Parameters
    ----------
    close  : DataFrame [T_full, N] con precios de cierre.
    dates  : fechas del pipeline (subset de close.index).
    window : días de la ventana. Default: 60.

    Returns
    -------
    corr_matrices : np.ndarray [T, N, N]
        NaN para t < window. Indexado en el mismo orden que dates.
    """
    log_ret = np.log(close).diff()          # [T_full, N]
    ret_arr = log_ret.reindex(dates).to_numpy(dtype=float)   # [T, N]

    T, N = ret_arr.shape
    corr_matrices = np.full((T, N, N), np.nan)

    for t in range(window, T):
        window_data = ret_arr[t - window : t]   # [window, N]
        # Excluir columnas con std ≈ 0 (sin variación en la ventana)
        # solo se usan activos que realmente se han movido
        std = np.nanstd(window_data, axis=0, ddof=1)
        valid = std > 1e-12
        if valid.sum() < 2:
            continue #la correlación no está definida cercano a 0

        sub = window_data[:, valid]
        # Correlación de Pearson robusta a NaN por fila
        sub_clean = sub.copy()
        row_nan = np.isnan(sub_clean).any(axis=1)
        sub_clean = sub_clean[~row_nan] #se eliminan días donde falta algún dato
        if sub_clean.shape[0] < 5:
            continue

        C_sub = np.corrcoef(sub_clean.T)   # [N_valid, N_valid] “mide cuánto se mueven juntos dos activos, normalizado por su volatilidad”

        # Insertar en la matriz completa [N, N]
        idx = np.where(valid)[0]
        C_full = np.zeros((N, N))
        for i, gi in enumerate(idx):
            for j, gj in enumerate(idx):
                C_full[gi, gj] = C_sub[i, j]

        corr_matrices[t] = C_full

    return corr_matrices


# ── Métricas de red ───────────────────────────────────────────────────────────

def _clustering_coefficient(adj: np.ndarray) -> float:
    """Coeficiente de clustering medio sobre la red binaria no dirigida."""
    n = adj.shape[0]
    if n < 3:
        return float("nan")
    ki = adj.sum(axis=1)                     # grado de cada nodo
    triangles = np.diag(adj @ adj @ adj)     # nº triángulos que pasan por i
    denominator = ki * (ki - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = np.where(denominator > 0, triangles / denominator, 0.0)
    return float(ci.mean())


def build_group_b(
    corr_matrices: np.ndarray,
    dates: pd.DatetimeIndex,
    theta: float = 0.6,
) -> pd.DataFrame:
    """Construye el DataFrame de features del Grupo B.

    Parameters
    ----------
    corr_matrices : np.ndarray [T, N, N] — de compute_rolling_corr_matrices.
    dates         : pd.DatetimeIndex, shape [T].
    theta         : umbral para corr_density. Default: 0.6.

    Returns
    -------
    pd.DataFrame indexado por dates, columnas = features del grupo B.
    """
    T, N, _ = corr_matrices.shape
    n_pairs = N * (N - 1) / 2.0

    corr_density  = np.full(T, np.nan)
    lambda1_corr  = np.full(T, np.nan)
    clust_coef    = np.full(T, np.nan)
    mean_corr_arr = np.full(T, np.nan)

    for t in range(T):
        C = corr_matrices[t]
        if np.isnan(C).any():
            continue

        abs_C = np.abs(C)
        # Fracción de pares con |C_ij| > θ (excluir diagonal)
        np.fill_diagonal(abs_C, 0.0)
        corr_density[t]  = (abs_C > theta).sum() / 2.0 / n_pairs
        mean_corr_arr[t] = abs_C.sum() / 2.0 / n_pairs

        # Eigenvalor dominante de la matriz de correlación (diagonal = 1)
        np.fill_diagonal(C, 1.0)
        eigvals = np.linalg.eigvalsh(C)
        lambda1_corr[t] = eigvals[-1]   # mayor eigenvalor

        # Clustering sobre red binaria |C_ij| > θ
        adj = (abs_C > theta).astype(float)
        clust_coef[t] = _clustering_coefficient(adj)

    df = pd.DataFrame({
        "corr_density": corr_density,
        "lambda1_corr": lambda1_corr,
        "clust_coef":   clust_coef,
        "mean_corr":    mean_corr_arr,
    }, index=dates)

    n_valid = df.dropna().shape[0]
    print(f"[group_b] Features: {df.shape[1]}  |  filas válidas: {n_valid} / {len(df)}")
    return df

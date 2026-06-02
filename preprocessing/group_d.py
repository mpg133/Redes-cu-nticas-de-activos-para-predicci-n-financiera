"""
preprocessing/group_d.py — Grupo D: señales del sistema QNA.

Features:
    eri          — Entanglement Risk Index (valor bruto)
    qews         — señal estandarizada
    dqews_5      — QEWS(t) - QEWS(t-5)
    dqews_10     — QEWS(t) - QEWS(t-10)
    rho_lambda_1 — mayor eigenvalor de ρ(t)
    rho_lambda_2 — segundo eigenvalor de ρ(t)
    rho_lambda_3 — tercer eigenvalor de ρ(t)

Total: 7 features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_group_d(
    eri: np.ndarray,
    qews: np.ndarray,
    rho_eigvals: np.ndarray,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construye el DataFrame de features del Grupo D.

    Parameters
    ----------
    eri         : np.ndarray, shape [T]    — de compute_eri
    qews        : np.ndarray, shape [T]    — de compute_qews
    rho_eigvals : np.ndarray, shape [T, K] — de compute_rho_eigenvalues (K≥3)
    dates       : pd.DatetimeIndex, shape [T]

    Returns
    -------
    pd.DataFrame indexado por dates, columnas = features del grupo D.
    """
    s_qews = pd.Series(qews, index=dates)

    df = pd.DataFrame(index=dates)
    df["eri"]          = eri
    df["qews"]         = qews
    df["dqews_5"]      = s_qews - s_qews.shift(5)
    df["dqews_10"]     = s_qews - s_qews.shift(10)
    df["rho_lambda_1"] = rho_eigvals[:, 0]
    df["rho_lambda_2"] = rho_eigvals[:, 1]
    df["rho_lambda_3"] = rho_eigvals[:, 2]

    n_valid = df.dropna().shape[0]
    print(f"[group_d] Features: {df.shape[1]}  |  filas válidas: {n_valid} / {len(df)}")
    return df

"""
preprocessing/features.py — Construcción de estados cuánticos de 4 componentes.

Cada activo i en fecha t queda representado por el ket normalizado:
    |ψᵢ(t)⟩ = xᵢ(t) / ‖xᵢ(t)‖

donde xᵢ(t) = [r_i(t), σ_i(t), v_i(t), Δv_i(t)]

    r_i(t)  — retorno logarítmico en t
    σ_i(t)  — std de retornos sobre ventana de 21 días terminada en t-1  (sin look-ahead)
    v_i(t)  — V_i(t) / media de V_i sobre ventana de 21 días terminada en t-1
    Δv_i(t) — v_i(t) - v_i(t-1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_quantum_states(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    norm_window: int = 21,
) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Construye los estados cuánticos normalizados para todos los activos y fechas.

    Parameters
    ----------
    close, volume : pd.DataFrame
        Precios de cierre ajustados y volumen diario.
        Mismo índice de fechas y mismas columnas (tickers).
    norm_window : int
        Ventana (en días hábiles) para σ y volumen relativo. Default: 21.

    Returns
    -------
    psi   : np.ndarray, shape [T_valid, N, 4]
        Estados cuánticos normalizados. Dimensión 4: [r, σ, v, Δv].
    dates : pd.DatetimeIndex
        Fechas de los T_valid días válidos.
    tickers : list[str]
    """
    assert list(close.columns) == list(volume.columns), \
        "close y volume deben tener las mismas columnas en el mismo orden."

    tickers = list(close.columns)
    N = len(tickers)

    # ── Retornos logarítmicos ────────────────────────────────────────────────
    log_p = np.log(close.to_numpy(dtype=np.float64))
    r_arr = np.full_like(log_p, np.nan)
    r_arr[1:] = log_p[1:] - log_p[:-1] 
    r_df = pd.DataFrame(r_arr, index=close.index, columns=tickers)

    # ── Volatilidad histórica (ventana termina en t-1) ───────────────────────
    # rolling(n).std() en t = std de [t-n+1 … t]; .shift(1) desplaza a t-1
    sigma_df = (
        r_df.rolling(norm_window, min_periods=norm_window)
            .std(ddof=1)
            .shift(1)
    )

    # ── Volumen relativo (ventana termina en t-1) ────────────────────────────
    V_df = pd.DataFrame(
        volume.to_numpy(dtype=np.float64),
        index=volume.index,
        columns=tickers,
    )
    V_mean_prev = (
        V_df.rolling(norm_window, min_periods=norm_window)
            .mean()
            .shift(1)
    )
    v_rel_df = V_df / V_mean_prev

    # ── Cambio de volumen relativo ───────────────────────────────────────────
    delta_v_df = v_rel_df.diff()

    # ── Apilar en [T, N, 4] ──────────────────────────────────────────────────
    X = np.stack(
        [r_df.to_numpy(), sigma_df.to_numpy(),
         v_rel_df.to_numpy(), delta_v_df.to_numpy()],
        axis=-1,
    )   # shape [T, N, 4]

    # ── Filas válidas: ningún NaN en ningún activo ni componente ─────────────
    valid = ~np.isnan(X).any(axis=(1, 2))
    X_valid = X[valid]
    dates_valid = close.index[valid]

    n_dropped = (~valid).sum()
    print(f"[features] Warm-up descartado: {n_dropped} días")
    print(f"[features] Días válidos: {len(dates_valid)}  "
          f"({dates_valid[0].date()} → {dates_valid[-1].date()})")
    print(f"[features] Activos: {N}")

    # ── Normalizar cada estado a norma unitaria ──────────────────────────────
    norms = np.linalg.norm(X_valid, axis=-1, keepdims=True)   # [T, N, 1]

    # Activos con norma casi cero (todos los componentes nulos): conservar el
    # vector nulo (será excluido del cálculo de ρ mediante máscara posterior).
    zero_mask = norms < 1e-12
    if zero_mask.any():
        n_zero = zero_mask.sum()
        print(f"[features] Advertencia: {n_zero} estados con norma ≈ 0 "
              "(se mantendrán como cero, no contribuirán a ρ)")

    norms_safe = np.where(zero_mask, 1.0, norms)
    psi = X_valid / norms_safe   # [T, N, 4]; norma = 1 salvo los cero

    return psi, dates_valid, tickers
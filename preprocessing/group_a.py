"""
preprocessing/group_a.py — Grupo A: características técnicas de precio.

Features (todas calculadas sin look-ahead — ventanas terminan en t-1 donde aplica):
    r_1          — retorno logarítmico a 1 día
    r_5          — retorno logarítmico a 5 días
    r_21         — retorno logarítmico a 21 días
    vol_5        — volatilidad realizada (std de retornos, ventana 5d)
    vol_21       — volatilidad realizada (std de retornos, ventana 21d)
    vol_63       — volatilidad realizada (std de retornos, ventana 63d)
    rsi_14       — RSI de 14 días
    macd         — MACD (EMA12 - EMA26), señal de momentum
    vol_rel      — volumen relativo del índice (V(t) / media21(V), ventana t-1)

Total: 9 features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(returns: pd.Series, period: int = 14) -> pd.Series:
    """RSI clásico de Wilder (EMA suavizada)."""
    delta = returns.copy()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    # EMA con com = period - 1 equivale al suavizado de Wilder
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi


def build_group_a(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dates: pd.DatetimeIndex,
    reference_ticker: str = "QQQ",
) -> pd.DataFrame:
    """Construye el DataFrame de features del Grupo A.

    Parameters
    ----------
    close, volume     : DataFrames completos (todos los tickers).
    dates             : fechas válidas del pipeline (output de build_quantum_states).
    reference_ticker  : índice de referencia (por defecto QQQ).

    Returns
    -------
    pd.DataFrame indexado por dates, columnas = features del grupo A.
    """
    px  = close[reference_ticker].sort_index()
    vol = volume[reference_ticker].sort_index()

    # ── Retornos logarítmicos ─────────────────────────────────────────────────
    log_p = np.log(px)
    r1    = log_p.diff(1)
    r5    = log_p.diff(5)
    r21   = log_p.diff(21)

    # ── Volatilidades realizadas (ventana termina en t-1 con .shift(1)) ───────
    vol_5  = r1.rolling(5,  min_periods=5 ).std(ddof=1).shift(1)
    vol_21 = r1.rolling(21, min_periods=21).std(ddof=1).shift(1)
    vol_63 = r1.rolling(63, min_periods=63).std(ddof=1).shift(1)

    # ── RSI 14 días ───────────────────────────────────────────────────────────
    rsi = _rsi(r1, period=14).shift(1)   # shift para que el valor de t-1 esté disponible en t

    # ── MACD (EMA12 - EMA26) ─────────────────────────────────────────────────
    ema12 = px.ewm(span=12, min_periods=12).mean()
    ema26 = px.ewm(span=26, min_periods=26).mean()
    macd  = (ema12 - ema26).shift(1)

    # ── Volumen relativo (V(t) / media21 terminada en t-1) ───────────────────
    vol_mean_prev = vol.rolling(21, min_periods=21).mean().shift(1)
    vol_rel       = vol / vol_mean_prev

    # ── Ensamblar y filtrar a las fechas del pipeline ─────────────────────────
    df_full = pd.DataFrame({
        "r_1":     r1,
        "r_5":     r5,
        "r_21":    r21,
        "vol_5":   vol_5,
        "vol_21":  vol_21,
        "vol_63":  vol_63,
        "rsi_14":  rsi,
        "macd":    macd,
        "vol_rel": vol_rel,
    })

    df = df_full.reindex(dates)

    n_valid = df.dropna().shape[0]
    print(f"[group_a] Features: {df.shape[1]}  |  filas válidas: {n_valid} / {len(df)}")
    return df

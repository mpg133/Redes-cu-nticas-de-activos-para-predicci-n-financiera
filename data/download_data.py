"""
data/download_data.py — Descarga y caché de precios ajustados + volumen del NASDAQ-100.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

# ── Universo de activos ───────────────────────────────────────────────────────
# Componentes actuales del NASDAQ-100. Fuente: Nasdaq.com, mar-2026.
# Tickers recientes (IPO > 2015) serán descartados automáticamente si tienen
# más del 20% de filas faltantes.
TICKERS_NDX100: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "TSLA", "AVGO",
    "COST", "NFLX", "ASML", "AMD", "AZN", "CSCO", "ADBE", "PEP", "QCOM",
    "TMUS", "TXN", "INTU", "AMGN", "ISRG", "BKNG", "CMCSA", "HON", "VRTX",
    "PANW", "AMAT", "MU", "SBUX", "ADI", "INTC", "GILD", "LRCX", "MDLZ",
    "REGN", "KLAC", "SNPS", "CDNS", "CTAS", "MELI", "MAR", "ABNB", "ORLY",
    "PYPL", "MNST", "WDAY", "DXCM", "CEG", "FTNT", "NXPI", "CHTR", "PCAR",
    "IDXX", "ADP", "CPRT", "PAYX", "MRVL", "KDP", "ROST", "FAST", "DDOG",
    "ODFL", "BIIB", "EXC", "VRSK", "GEHC", "CCEP", "CTSH", "LULU", "ON",
    "TEAM", "ZS", "CDW", "ANSS", "BKR", "DLTR", "XEL", "TTWO", "FANG",
    "GFS", "WBD", "ILMN", "MDB", "SIRI", "ALGN", "NTAP", "SMCI", "ARM",
    "TTD", "CRWD", "MCHP", "KHC", "CSGP", "EA", "EBAY", "MRNA", "ENPH", "ZM",
]

TARGET_TICKER: str = "QQQ"

START_DATE = datetime(2015, 1, 1)
END_DATE   = datetime(2026, 3, 1)

_MAX_NAN_FRAC: float = 0.20

_DATA_DIR = Path(__file__).resolve().parent
CACHE_CLOSE  = _DATA_DIR / "ndx100_close.parquet"
CACHE_VOLUME = _DATA_DIR / "ndx100_volume.parquet"


def download_market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descarga precios de cierre ajustados y volumen para el NASDAQ-100 + QQQ.

    Returns
    -------
    close : pd.DataFrame  — índice = fechas, columnas = tickers
    volume: pd.DataFrame  — mismo shape
    """
    if CACHE_CLOSE.exists() and CACHE_VOLUME.exists():
        print("[download] Cargando desde caché…")
        return pd.read_parquet(CACHE_CLOSE), pd.read_parquet(CACHE_VOLUME)

    all_tickers = list(dict.fromkeys(TICKERS_NDX100 + [TARGET_TICKER]))
    print(f"[download] Descargando {len(all_tickers)} tickers "
          f"({START_DATE.date()} → {END_DATE.date()})…")

    raw = yf.download(
        tickers=all_tickers,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=True,
        progress=True,
        multi_level_index=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        close_raw  = raw["Close"].copy()
        volume_raw = raw["Volume"].copy()
    else:
        raise RuntimeError("[download] Formato inesperado de yfinance.")

    if close_raw.empty:
        raise RuntimeError("[download] La descarga devolvió 0 filas.")

    # Descartar tickers con demasiados NaN (IPO posterior a START_DATE)
    nan_frac = close_raw.isna().mean()
    to_drop  = nan_frac[nan_frac > _MAX_NAN_FRAC].index.tolist()
    if to_drop:
        print(f"[download] Descartando {len(to_drop)} tickers "
              f"(>{_MAX_NAN_FRAC*100:.0f}% NaN): {to_drop}")
    close_raw  = close_raw.drop(columns=to_drop)
    volume_raw = volume_raw.drop(columns=[c for c in to_drop if c in volume_raw.columns])

    # Alinear columnas (pueden diferir si algún ticker faltaba solo en volume)
    common = close_raw.columns.intersection(volume_raw.columns)
    close_raw  = close_raw[common]
    volume_raw = volume_raw[common]

    # Forward-fill huecos aislados (festivos, suspensiones de trading)
    close_raw  = close_raw.ffill()
    volume_raw = volume_raw.ffill()

    # Eliminar filas iniciales con NaN residual
    combined = pd.concat([close_raw, volume_raw], axis=1)
    combined = combined.dropna(how="any")
    half = len(close_raw.columns)
    close_raw  = combined.iloc[:, :half]
    volume_raw = combined.iloc[:, half:]
    close_raw.columns  = common
    volume_raw.columns = common

    # Eliminar duplicados de índice
    close_raw  = close_raw[~close_raw.index.duplicated(keep="first")]
    volume_raw = volume_raw[~volume_raw.index.duplicated(keep="first")]

    T, N = close_raw.shape
    print(f"[download] Dataset final: {T} días hábiles × {N} activos")

    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    close_raw.to_parquet(CACHE_CLOSE)
    volume_raw.to_parquet(CACHE_VOLUME)
    print(f"[download] Caché guardada: {CACHE_CLOSE.name}, {CACHE_VOLUME.name}")

    return close_raw, volume_raw

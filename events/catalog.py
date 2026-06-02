"""
events/catalog.py — Catálogo de eventos QEWS y etiquetado de predicción.

Un "evento" es un día donde QEWS > threshold. Para predecir con anticipación
de 10 días (±2), cada evento en t_e genera una ventana de predicción
[t_e - 12, t_e - 8] que se etiqueta según la dirección del evento.

Dirección del evento: retorno del índice de referencia en los 21 días
posteriores al evento (positivo → alcista, negativo → bajista).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def find_event_clusters(
    event_mask: np.ndarray,
    dates: pd.DatetimeIndex,
    min_gap: int = 5,
) -> list[dict]:
    """Agrupa días de evento consecutivos (o muy próximos) en clusters.

    Parameters
    ----------
    event_mask : bool array, shape [T]
    dates      : DatetimeIndex, shape [T]
    min_gap    : días mínimos entre clusters para considerarlos separados

    Returns
    -------
    List of dicts with keys: 'start', 'end', 'peak_idx', 'peak_date', 'n_days'
    """
    event_indices = np.where(event_mask)[0]
    if len(event_indices) == 0:
        return []

    clusters = []
    cluster_start = event_indices[0]
    cluster_end   = event_indices[0]

    for idx in event_indices[1:]:
        #Dos eventos pertenecen al mismo grupo si la distancia entre sus días es menor o igual que un umbral de separación
        if idx - cluster_end <= min_gap:
            cluster_end = idx
        else:
            clusters.append((cluster_start, cluster_end))
            cluster_start = idx
            cluster_end   = idx
    clusters.append((cluster_start, cluster_end))

    result = []
    for start, end in clusters:
        peak_idx = start   # primer día del cluster como representante
        result.append({
            "start":      dates[start],
            "end":        dates[end],
            "peak_idx":   int(peak_idx),
            "peak_date":  dates[peak_idx],
            "n_days":     end - start + 1,
        })
    return result


def label_event_directions(
    clusters: list[dict],
    close: pd.DataFrame,
    reference_ticker: str = "QQQ",
    forward_days: int = 21,
) -> list[dict]:
    """Asigna dirección (alcista/bajista) a cada cluster según retorno posterior.

    Parameters
    ----------
    clusters         : salida de find_event_clusters
    close            : DataFrame de precios de cierre
    reference_ticker : ticker de referencia para la dirección
    forward_days     : horizonte de retorno en días hábiles

    Returns
    -------
    Los mismos clusters con clave añadida 'direction': +1 (alcista) o -1 (bajista).
    """
    prices = close[reference_ticker]

    for ev in clusters:
        peak_date = ev["peak_date"]
        future = prices[prices.index > peak_date]
        if len(future) < forward_days:
            ev["direction"] = 0   # sin datos suficientes
            ev["forward_return"] = np.nan
            continue
        p0 = prices.loc[peak_date] if peak_date in prices.index else \
             prices[prices.index <= peak_date].iloc[-1]
        p1 = future.iloc[forward_days - 1]
        ret = (p1 - p0) / p0
        ev["direction"]      = +1 if ret > 0 else -1
        ev["forward_return"] = float(ret)

    return clusters


def build_prediction_labels(
    clusters: list[dict],
    dates: pd.DatetimeIndex,
    lead_min: int = 8,
    lead_max: int = 12,
) -> pd.Series:
    """Etiqueta cada día según si precede a un evento en la ventana de anticipación.
        Se devuelve una serie temporal donde cada día tiene una etiqueta de evento futuro, o cero si no hay información
    Para un evento en t_e, los días del intervalo [t_e - lead_max, t_e - lead_min]
    reciben la etiqueta de dirección del evento.

    Labels: +1 (bullish upcoming), -1 (bearish upcoming), 0 (no event).
    Si un día cae en ventanas de dos eventos con distinta dirección, se etiqueta 0.

    Parameters
    ----------
    clusters  : lista de eventos con 'peak_date' y 'direction'
    dates     : DatetimeIndex de todos los días válidos
    lead_min, lead_max : rango de anticipación en días hábiles

    Returns
    -------
    pd.Series indexed by dates, values in {-1, 0, +1}
    """
    labels = pd.Series(0, index=dates, dtype=int)

    for ev in clusters:
        if ev.get("direction", 0) == 0:
            continue

        peak_date = ev["peak_date"]
        direction = ev["direction"]

        # Índice del peak en el array de fechas
        peak_pos = dates.searchsorted(peak_date)
        if peak_pos >= len(dates):
            continue

        # Ventana de anticipación en índices
        win_start = max(0, peak_pos - lead_max)
        win_end   = max(0, peak_pos - lead_min + 1)

        if win_start >= win_end:
            continue

        window_dates = dates[win_start:win_end]

        #Se asigna al día la dirección del evento
        for d in window_dates:
            existing = labels.loc[d]
            if existing != 0 and existing != direction:
                labels.loc[d] = 0   # conflicto → neutro
            else:
                labels.loc[d] = direction

    return labels


def build_extended_labels(
    clusters: list[dict],
    dates: pd.DatetimeIndex,
    lead_min: int = 6,
    lead_max: int = 20,
) -> pd.Series:
    """Etiquetado de ventana extendida para Fase 3.5.

    "El etiquetado puntual (lead 8-12) genera solo 5 días positivos por evento.
     Con tan pocos ejemplos, el modelo no tiene suficiente señal para aprender
     la dinámica pre-evento.

     El etiquetado extendido marca como positivos todos los días t tal que
     existe un evento en el intervalo [t + lead_min, t + lead_max]:

         y_ext(t) = 1  si algún pico está en [t+lead_min, t+lead_max]
         y_ext(t) = 0  en cualquier otro caso

     Con lead_min=6 y lead_max=20:
       - Cada evento genera 15 días positivos (vs. 5 anteriores → ×3 positivos)
       - El modelo NUNCA ve días a menos de 6 días del pico como positivos,
         garantizando que aprende a anticipar el evento con ≥6 días de margen
       - Los días 1-5 antes del pico se dejan como negativos: si el modelo
         los predijera como positivos, el lead time sería insuficiente
       - lead_max=20 captura el período de 'buildup' pre-evento documentado
         en Gong et al. (2025): la señal QEWS se eleva 6-8 semanas antes"

    Parameters
    ----------
    clusters : lista de eventos con 'peak_date'
    dates    : DatetimeIndex del pipeline
    lead_min : días mínimos antes del pico (default 6, garantiza ≥6 días lead)
    lead_max : días máximos antes del pico (default 20, captura buildup completo)

    Returns
    -------
    pd.Series binaria (0/1) indexada por dates
    """
    y_ext = pd.Series(0, index=dates, dtype=int)

    for ev in clusters:
        peak_date = pd.Timestamp(ev["peak_date"])
        peak_pos  = dates.searchsorted(peak_date)
        if peak_pos >= len(dates):
            continue

        # Días t ∈ [peak - lead_max, peak - lead_min] → y_ext = 1
        win_start = max(0, peak_pos - lead_max)
        win_end   = max(0, peak_pos - lead_min + 1)

        if win_start < win_end:
            y_ext.iloc[win_start:win_end] = 1

    n_pos = int(y_ext.sum())
    print(f"[catalog] Etiquetado extendido [lead {lead_min}–{lead_max}d]: "
          f"{n_pos}/{len(dates)} positivos ({n_pos/len(dates):.1%})")
    return y_ext


def print_catalog_summary(clusters: list[dict], labels: pd.Series) -> None:
    """Imprime resumen del catálogo de eventos (CP0.3)."""
    n_clusters = len(clusters)
    n_bullish  = sum(1 for e in clusters if e.get("direction") == +1)
    n_bearish  = sum(1 for e in clusters if e.get("direction") == -1)
    n_unknown  = sum(1 for e in clusters if e.get("direction", 0) == 0)

    n_total      = len(labels)
    n_labeled    = (labels != 0).sum()
    label_frac   = n_labeled / n_total

    print("\n" + "=" * 55)
    print("  CATÁLOGO DE EVENTOS QEWS")
    print("=" * 55)
    print(f"  Clusters detectados:  {n_clusters}")
    print(f"    Alcistas:           {n_bullish}")
    print(f"    Bajistas:           {n_bearish}")
    print(f"    Sin dirección:      {n_unknown}")
    print(f"\n  Días con etiqueta:    {n_labeled} / {n_total}  "
          f"({label_frac:.1%})")
    print(f"  ✓ CP0.3 esperado:     2–10%  → {'OK' if 0.02 <= label_frac <= 0.10 else 'REVISAR'}")
    print("=" * 55 + "\n")

    for i, ev in enumerate(clusters):
        ret_str = (f"{ev['forward_return']:+.1%}" if not np.isnan(ev.get('forward_return', np.nan))
                   else "n/d")
        dir_str = "↑" if ev.get("direction") == 1 else ("↓" if ev.get("direction") == -1 else "?")
        print(f"  [{i+1:2d}] {str(ev['peak_date'])[:10]}  {dir_str}  "
              f"retorno 21d: {ret_str}  (cluster: {ev['n_days']} días)")
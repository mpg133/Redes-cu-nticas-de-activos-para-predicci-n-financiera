"""
models/baselines.py — Fase 3: modelos de referencia (baselines).

Define tres predictores simples contra los que comparar el NG-RC:

    naive_forecast         — repite la última observación conocida (random walk)
    moving_average_forecast — media de los últimos N días
    event_base_rate        — clasifica todos los días como 'no evento'
                             usando la frecuencia base del train

    "Un buen modelo debe superar estos baselines. Si el NG-RC no mejora
     el naive forecast en regresión, o no supera la tasa base en clasificación,
     significa que no ha aprendido ninguna señal útil del mercado."

Estos baselines son intencionadamente simples:
    - naive_forecast es el competidor más duro en retornos financieros
      (hipótesis del mercado eficiente: el mejor predictor del mañana es hoy).
    - event_base_rate con clase 'no evento' maximiza la exactitud (accuracy)
      pero tiene F1 = 0 — ilustra por qué no debemos usar accuracy como métrica
      cuando hay desequilibrio de clases (7.3% de días con evento).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_forecast(
    y: np.ndarray,
) -> np.ndarray:
    """Predictor naive: repite el valor del período anterior.

    "El 'paseo aleatorio' (random walk) es el modelo más básico para una
     serie temporal financiera. Dice: 'el mejor predictor del retorno de
     mañana es el retorno de hoy'.

     Para retornos logarítmicos, esto equivale a asumir que los precios
     siguen un paseo aleatorio sin deriva — la hipótesis del mercado eficiente
     en su forma débil.

     Fórmula: ŷ(t) = y(t-1)

     MSE del naive es el benchmark mínimo que cualquier modelo más complejo
     debe superar para justificar su complejidad adicional."

    Parameters
    ----------
    y : np.ndarray [T] — serie de valores reales (targets)

    Returns
    -------
    np.ndarray [T] — predicciones desplazadas un paso; el primer elemento es NaN
    """
    pred = np.empty_like(y, dtype=float)
    pred[0] = np.nan
    pred[1:] = y[:-1]
    return pred


def moving_average_forecast(
    y: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """Predictor de media móvil: promedia los últimos 'window' valores.

    "La media móvil asume que el futuro es similar al promedio del pasado
     reciente. Para ventanas cortas (3-5 días) captura la tendencia inmediata;
     para ventanas largas (20-60 días) captura tendencias de medio plazo.

     Fórmula: ŷ(t) = (1/w) · Σ_{i=1}^{w} y(t-i)

     Sin look-ahead: la predicción en t usa SOLO los w días anteriores,
     nunca el valor del propio día t."

    Parameters
    ----------
    y      : np.ndarray [T] — serie de valores reales
    window : int            — número de días para la media (default 5)

    Returns
    -------
    np.ndarray [T] — predicciones; los primeros 'window' elementos son NaN
    """
    pred = np.full(len(y), np.nan, dtype=float)
    for t in range(window, len(y)):
        pred[t] = np.mean(y[t - window : t])
    return pred


def event_base_rate(
    n_days: int,
    event_rate: float,
    threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Clasificador de tasa base: predice 'evento' solo cuando la probabilidad
    base supera un umbral.

    "La 'tasa base' es la fracción de días con evento en el período de train.
     Con una tasa del 7.3%, el clasificador base siempre predice 'no evento'
     (porque 0.073 < 0.5).

     Este clasificador tiene:
       - Accuracy = 92.7%  (impresionante en apariencia)
       - Precision = indefinida (nunca predice evento)
       - Recall = 0%        (no detecta ningún evento)
       - F1 = 0             (el peor resultado posible en la métrica relevante)

     Esto ilustra por qué accuracy es una métrica engañosa con clases
     desequilibradas, y por qué usamos F1 como métrica principal."

    Parameters
    ----------
    n_days     : número de días a predecir
    event_rate : fracción de días con evento en el período de train
    threshold  : umbral para clasificar como evento (default 0.5)

    Returns
    -------
    predictions : np.ndarray [n_days] — 0 o 1 (constante basada en tasa base)
    prob        : float               — probabilidad constante predicha
    """
    prob = event_rate
    pred_class = 1 if prob >= threshold else 0
    predictions = np.full(n_days, pred_class, dtype=int)
    return predictions, prob


def compute_baseline_metrics(
    y_true_reg: np.ndarray,
    y_true_cls: np.ndarray,
    dates: pd.DatetimeIndex,
) -> dict:
    """Calcula las métricas de todos los baselines sobre un período dado.

    "Estas métricas son el piso de rendimiento que el NG-RC debe superar:
       - MSE naive: error cuadrático medio del paseo aleatorio
       - MSE MA5:   error cuadrático medio de la media móvil de 5 días
       - F1 base:   F1 del clasificador de tasa base (siempre 0.0)

     Si el NG-RC no supera estos valores, no tiene utilidad práctica."

    Parameters
    ----------
    y_true_reg : retornos reales [T]
    y_true_cls : etiquetas binarias [T]
    dates      : fechas del período

    Returns
    -------
    dict con claves: mse_naive, mse_ma5, f1_base, event_rate
    """
    valid = ~np.isnan(y_true_reg)

    # MSE del naive forecast (solo sobre días válidos)
    naive_pred = naive_forecast(y_true_reg)
    naive_valid = ~np.isnan(naive_pred) & valid
    mse_naive = float(np.mean((y_true_reg[naive_valid] - naive_pred[naive_valid]) ** 2))

    # MSE de la media móvil de 5 días
    ma5_pred = moving_average_forecast(y_true_reg, window=5)
    ma5_valid = ~np.isnan(ma5_pred) & valid
    mse_ma5 = float(np.mean((y_true_reg[ma5_valid] - ma5_pred[ma5_valid]) ** 2))

    # Tasa base de eventos
    event_rate = float(np.mean(y_true_cls))

    # F1 del clasificador base (predice siempre la clase mayoritaria = 0)
    # F1 = 0 porque recall = 0 cuando nunca predice evento
    f1_base = 0.0

    print(f"\n── Baselines  ({len(dates)} días, event rate: {event_rate:.1%}) ──────────")
    print(f"  MSE naive forecast:     {mse_naive:.6f}")
    print(f"  MSE moving average(5):  {mse_ma5:.6f}")
    print(f"  F1 clasificador base:   {f1_base:.4f}  (predice siempre clase 0)")

    return {
        "mse_naive":   mse_naive,
        "mse_ma5":     mse_ma5,
        "f1_base":     f1_base,
        "event_rate":  event_rate,
    }

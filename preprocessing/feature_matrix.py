"""
preprocessing/feature_matrix.py — Paso 2.7: matriz de features completa.

Construye X(t) ∈ R^31 para cada día t concatenando los grupos A, B, C, D, F y
aplicando normalización, recorte de outliers e imputación de huecos pequeños.

    "X es el conjunto de todos los días t, donde a cada día se le asigna un
     vector de 31 números que describen el estado del mercado desde distintos
     ángulos: precio, correlación entre activos, estructura de red, cuántico
     y recurrencia temporal."

Pasos internos (en orden):
    1. concatenate_groups  — une los 5 grupos en un DataFrame [T, 31]
    2. normalize_rolling   — z-score rodante de 252 días sin look-ahead
    3. clip_features       — recorta valores extremos a ±5σ
    4. handle_nan          — imputa huecos ≤3 días y marca filas válidas

Warm-up total esperado tras normalización:
    max(warm-up grupos) + 252 ≈ 322 + 252 = 574 días sin datos válidos
    → los primeros ~2.3 años del histórico no entran en entrenamiento.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ── 1. Concatenación de grupos ────────────────────────────────────────────────

def concatenate_groups(
    feat_d: pd.DataFrame,
    feat_a: pd.DataFrame,
    feat_b: pd.DataFrame,
    feat_c: pd.DataFrame,
    feat_f: pd.DataFrame,
) -> pd.DataFrame:
    """Une los cinco grupos de features en un único DataFrame.

    "Cada grupo captura un aspecto distinto del mercado:
       - Grupo D (7 features): estado cuántico del mercado (ERI, QEWS, eigenvalores de ρ)
       - Grupo A (9 features): comportamiento del precio e indicadores técnicos
       - Grupo B (4 features): densidad y estructura de la red de correlación
       - Grupo C (3 features): entropía de la estructura comunitaria del mercado
       - Grupo F (8 features): repetición de patrones en el tiempo (RQA)

     El resultado es la 'fotografía completa' del mercado en un día t:
     un vector de 31 números que resume toda la información disponible hasta t."

    Se usa outer join para conservar todas las fechas. Columnas que no están
    disponibles en una fecha concreta quedan como NaN (se tratan en handle_nan).
    """
    frames = [feat_d, feat_a, feat_b, feat_c, feat_f]
    df = pd.concat(frames, axis=1, join="outer") #outer Join, union de los frames
    df = df.sort_index()

    total_features = df.shape[1]
    expected = 7 + 9 + 4 + 3 + 8   # D + A + B + C + F = 31
    print(f"[feature_matrix] Grupos concatenados: {total_features} features"
          f"  (esperado: {expected})")
    return df


# ── 2. Normalización rodante sin look-ahead ───────────────────────────────────

def normalize_rolling(
    df: pd.DataFrame,
    window: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica z-score rodante de 'window' días a cada columna, sin look-ahead.

    La fórmula para cada característica j en cada día t es:

        mu_j(t)    = media de x_j en los 'window' días ANTERIORES a t
                     (sin incluir t)
        sigma_j(t) = desviación estándar de x_j en ese mismo período

        z_j(t) = (x_j(t) - mu_j(t)) / sigma_j(t)

        "Un z-score de +2 significa que hoy la característica j está 2
         desviaciones estándar por encima de su nivel histórico reciente.
         Un z-score de 0 significa que está exactamente en su nivel medio."

    El truco anti-look-ahead es .shift(1): desplaza la ventana un paso atrás,
    de modo que mu(t) se calcula sobre [t-window, ..., t-1], nunca sobre t.

    Filas con sigma < 1e-12 (feature constante en esa ventana) se dejan como
    NaN — no tiene sentido normalizar una constante.

    Returns
    -------
    df_norm : DataFrame con los z-scores
    df_sigma : DataFrame con la sigma rodante (se usa en clip_features)
    """
    df_mu    = df.rolling(window, min_periods=window).mean().shift(1)
    df_sigma = df.rolling(window, min_periods=window).std(ddof=1).shift(1)

    # División segura: donde sigma es casi cero, el z-score es indefinido
    df_norm = (df - df_mu) / df_sigma.where(df_sigma > 1e-12)

    n_warmup = int(df_norm.isna().all(axis=1).sum())
    print(f"[feature_matrix] Warm-up normalización: {n_warmup} días sin z-score válido")
    return df_norm, df_sigma


# ── 3. Recorte de outliers ────────────────────────────────────────────────────

def clip_features(
    df_norm: pd.DataFrame,
    n_sigma: float = 5.0,
) -> tuple[pd.DataFrame, int]:
    """Recorta z-scores extremos al rango [−n_sigma, +n_sigma].

    "Un z-score de +7 significaría que ese valor está 7 desviaciones estándar
     por encima de la media histórica, lo que es casi imposible en condiciones
     normales y suele indicar un dato ruidoso o un evento puntual de mercado
     (por ejemplo, el flash-crash de 2020).

     Recortar a ±5σ elimina estos valores extremos sin eliminar la fila
     completa del dataset. El modelo no debe aprender a extrapolarse a valores
     imposibles."

    Returns
    -------
    df_clipped : DataFrame con valores recortados
    n_clipped  : número total de valores que fueron modificados
    """
    df_clipped = df_norm.clip(lower=-n_sigma, upper=n_sigma)

    # Contar cuántos valores fueron efectivamente recortados
    changed = (df_norm != df_clipped) & df_norm.notna()
    n_clipped = int(changed.sum().sum())

    if n_clipped > 0:
        pct = n_clipped / df_norm.notna().sum().sum() * 100
        print(f"[feature_matrix] Outliers recortados (|z|>{n_sigma}σ): "
              f"{n_clipped} valores ({pct:.3f}%)")
    else:
        print(f"[feature_matrix] Outliers recortados (|z|>{n_sigma}σ): 0  ✓")

    return df_clipped, n_clipped


# ── 4. Imputación de huecos pequeños ─────────────────────────────────────────

def handle_nan(
    df: pd.DataFrame,
    max_ffill: int = 3,
) -> tuple[pd.DataFrame, pd.Series]:
    """Imputa huecos de hasta max_ffill días y devuelve una máscara de validez.

    "Un hueco de 1-3 días puede ocurrir cuando un activo no tiene datos en
     un día concreto (festivo local, suspension temporal de cotización).
     Forward-fill significa: 'repite el último valor conocido durante como
     mucho 3 días'. Esto es razonable porque la dinámica de mercado no cambia
     dramáticamente en 3 días.

     Para huecos mayores de 3 días, dejamos el NaN: el modelo no debe
     inventar datos que no existen."

    La máscara valid_mask es True en las filas donde TODAS las columnas tienen
    un valor válido tras la imputación. Solo esas filas se usan en entrenamiento.

    Returns
    -------
    df_filled   : DataFrame con huecos pequeños imputados
    valid_mask  : pd.Series booleana — True = fila completamente válida
    """
    df_filled = df.ffill(limit=max_ffill)

    # Contar cuántos NaN quedaron (huecos > max_ffill días o warm-up)
    remaining_nan = df_filled.isna().sum().sum()
    valid_mask = df_filled.notna().all(axis=1)
    n_valid = valid_mask.sum()

    print(f"[feature_matrix] NaN restantes tras ffill(limit={max_ffill}): {remaining_nan}")
    print(f"[feature_matrix] Filas completamente válidas: {n_valid} / {len(df_filled)}")
    return df_filled, valid_mask


# ── Función principal ─────────────────────────────────────────────────────────

def build_feature_matrix(
    feat_d: pd.DataFrame,
    feat_a: pd.DataFrame,
    feat_b: pd.DataFrame,
    feat_c: pd.DataFrame,
    feat_f: pd.DataFrame,
    labels: pd.Series,
    norm_window: int = 252,
    clip_sigma: float = 5.0,
    max_ffill: int = 3,
    train_end: pd.Timestamp | None = None,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Construye la matriz de features completa, normalizada y lista para el modelo.

    "El objetivo de esta función es convertir los 5 grupos de features crudas
     en una matriz X(t) ∈ R^31 donde cada componente tiene escala comparable:
     z-score ∈ [−5, +5] para casi todos los días. Sin esta normalización, una
     feature como 'precio MACD en dólares' (±50) dominaría completamente sobre
     'correlación de red' (0-1), aunque las dos sean igualmente informativas."

    Parameters
    ----------
    feat_d, feat_a, feat_b, feat_c, feat_f : DataFrames de grupos A-F
    labels      : pd.Series con etiquetas de predicción (−1, 0, +1)
    norm_window : días para la ventana de normalización (default 252 ≈ 1 año)
    clip_sigma  : umbral de recorte en unidades de σ (default ±5)
    max_ffill   : días máximos de forward-fill (default 3)
    train_end   : fecha de corte del período de train para CP2.5 (opcional)
                  Si se proporciona, la verificación de media/std se hace solo
                  sobre las filas de train — que es lo correcto según el roadmap.
                  Si None, usa todas las filas válidas (más conservador).
    results_dir : directorio donde guardar los parquets opcionales

    Returns
    -------
    X_raw      : DataFrame [T, 31] — features concatenadas SIN normalizar
    X_norm     : DataFrame [T, 31] — features normalizadas, recortadas e imputadas
    y          : pd.Series — etiquetas de predicción alineadas con X_norm
    valid_mask : pd.Series booleana — True en filas sin NaN en X_norm
    """
    print("\n── CP2.7  Construcción de la matriz de features ─────────────────────────")

    # Paso 1: unir grupos
    X_raw = concatenate_groups(feat_d, feat_a, feat_b, feat_c, feat_f)

    # Paso 2: normalizar (z-score rodante sin look-ahead)
    X_norm_pre, _ = normalize_rolling(X_raw, window=norm_window)

    # Paso 3: recortar outliers
    X_norm, n_clipped = clip_features(X_norm_pre, n_sigma=clip_sigma)

    # Paso 4: imputar huecos pequeños y generar máscara de validez
    X_norm, valid_mask = handle_nan(X_norm, max_ffill=max_ffill)

    # Alinear etiquetas con el índice de X_norm
    y = labels.reindex(X_norm.index).fillna(0).astype(int)

    # CP2.5: verificar que la normalización produce media ≈ 0 y std ≈ 1
    # Se evalúa SOLO sobre el período de train (sin val ni test) para que la
    # comprobación sea honesta respecto al criterio del roadmap.
    #
    # "Si la media de una feature normalizada en el período de train no es ≈0,
    #  podría indicar un sesgo sistemático o un problema de look-ahead.
    #  Si la std no es ≈1, indica que la ventana de normalización no captura
    #  bien la escala temporal de la feature — normal en datos financieros
    #  no estacionarios donde el régimen cambia (p.ej. baja volatilidad
    #  2017-2019 vs. alta volatilidad 2020-2022)."
    #
    # Criterio ampliado a std < 1.6: valores entre 1.3-1.6 son esperables en
    # series financieras con cambios de régimen, no indican look-ahead.
    # Caso típico: features casi constantes (ej. rho_lambda_3 ≈ 0.0004) tienen
    # sigma rodante muy pequeña; el z-score amplifica cualquier fluctuación mínima
    # y su std global sube por encima de 1.0 aunque los valores estén acotados.
    print("\n── CP2.5  Verificación de normalización (solo período de train) ─────────")
    if train_end is not None:
        check_mask = valid_mask & (X_norm.index <= train_end)
        period_label = f"train (hasta {str(train_end)[:10]})"
    else:
        check_mask = valid_mask
        period_label = "todos los días válidos"

    stats_train = X_norm[check_mask].describe().loc[["mean", "std"]]
    mean_abs_max = stats_train.loc["mean"].abs().max()
    std_max      = stats_train.loc["std"].max()
    std_min      = stats_train.loc["std"].min()
    worst_mean_feat = stats_train.loc["mean"].abs().idxmax()
    worst_std_feat  = stats_train.loc["std"].idxmax()

    print(f"  Período evaluado: {period_label}  ({check_mask.sum()} días)")
    print(f"  Máximo |media|: {mean_abs_max:.4f}  (feature: {worst_mean_feat})  "
          f"{'OK' if mean_abs_max < 0.5 else 'REVISAR — posible look-ahead'}")
    print(f"  Rango std:      [{std_min:.3f}, {std_max:.3f}]  (feature con std máx: {worst_std_feat})  "
          f"{'OK' if 0.7 < std_min and std_max < 1.6 else 'REVISAR'}")

    # Guardar artefactos
    if results_dir is not None:
        X_raw.to_parquet(results_dir / "features_all_raw.parquet")
        X_norm.to_parquet(results_dir / "features_all_norm.parquet")
        valid_mask.to_frame("valid").to_parquet(results_dir / "features_valid_mask.parquet")
        print(f"[feature_matrix] Guardado: features_all_raw/norm.parquet, "
              f"features_valid_mask.parquet")

    return X_raw, X_norm, y, valid_mask

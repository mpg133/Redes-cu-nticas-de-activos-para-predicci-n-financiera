"""
models/ngrc.py — Fase 3: Next-Generation Reservoir Computing (NG-RC).

Implementa el modelo NG-RC de Gauthier et al. (2021), también conocido como
NVAR (Nonlinear Vector Autoregression). No necesita una red de neuronas:
el 'reservorio' es puramente matemático.

    "La idea central del NG-RC es: dado el estado del mercado hoy y en los
     k días anteriores, ¿podemos predecir lo que va a ocurrir en el futuro
     usando solo combinaciones lineales y cuadráticas de esa historia?

     Es el baseline más fuerte antes de añadir el hardware cuántico en Fase 4.
     Si el NG-RC ya predice bien con 15 features clásicas, el QRC añadirá valor
     solo si supera esta cota inferior."

Arquitectura:
    O_lin(t)    = [x(t), x(t-s), x(t-2s), ..., x(t-(k-1)s)]  ∈ R^{d·k}
    O_nonlin(t) = todos los productos únicos x_i(t-as) · x_j(t-bs)  ∈ R^{d·k·(d·k+1)/2}
    O_total(t)  = [1 | O_lin(t) | O_nonlin(t)]                 ∈ R^{1 + d·k + dim_nonlin}

    W_out se calcula mediante ridge regression:
        W_out = Y · O^T · (O · O^T + α · I)^{-1}
    donde Y son los targets y O la matriz de observaciones [T, dim_total]^T.

Parámetros típicos:
    d = 15   (features candidatas de Fase 2)
    k = 3    (pasos de historia)
    s = 1    (espaciado entre pasos)
    → dim_lin    = d·k = 45
    → dim_nonlin = 45·(45+1)/2 = 1035
    → dim_total  = 1 + 45 + 1035 = 1081
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── 1. Vector de observaciones ────────────────────────────────────────────────

def _quadratic_features(o_lin: np.ndarray) -> np.ndarray:
    """Calcula todos los productos cuadráticos únicos del vector lineal.

    "Si el vector lineal tiene n componentes [v_1, v_2, ..., v_n], los productos
     cuadráticos son todos los pares (v_i · v_j) con i ≤ j.

     Esto captura interacciones entre features: ¿el QEWS alto combinado con
     alta correlación de red predice eventos mejor que cada uno por separado?

     El número de productos únicos es n·(n+1)/2:
       - n productos de la forma v_i²  (i = j)
       - n·(n-1)/2 productos cruzados (i < j)
     Para n=45: 45·46/2 = 1035 productos."

    Parameters
    ----------
    o_lin : np.ndarray, shape [n] — vector lineal de una fila

    Returns
    -------
    np.ndarray, shape [n·(n+1)/2] — productos cuadráticos únicos
    """
    n = len(o_lin)
    # np.triu_indices devuelve los índices (i, j) con i ≤ j
    rows, cols = np.triu_indices(n)
    return o_lin[rows] * o_lin[cols]


def build_observation_matrix(
    X: pd.DataFrame,
    k: int = 3,
    s: int = 1,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Construye la matriz de observaciones O_total para todas las filas de X.

    "Cada fila de la matriz de observaciones es el 'estado del reservorio' en
     un día t: recoge la historia de las últimas k·s días del mercado y sus
     interacciones no lineales.

     El día t necesita datos válidos en [t, t-s, t-2s, ..., t-(k-1)·s].
     Los primeros (k-1)·s días no pueden construir un vector completo y se
     descartan — este es el warm-up del NG-RC."

    Parameters
    ----------
    X            : DataFrame [T, d] — features normalizadas
    k            : pasos de historia (default 3)
    s            : espaciado entre pasos en días (default 1)
    feature_cols : columnas a usar; si None, usa todas las de X

    Returns
    -------
    O_total : np.ndarray [T_valid, 1 + d·k + d·k·(d·k+1)/2]
    dates   : pd.DatetimeIndex de longitud T_valid — fechas válidas
    """
    if feature_cols is not None:
        X = X[feature_cols]

    arr = X.to_numpy(dtype=float)   # [T, d]
    T, d = arr.shape
    dim_lin    = d * k
    dim_nonlin = dim_lin * (dim_lin + 1) // 2
    dim_total  = 1 + dim_lin + dim_nonlin

    warmup = (k - 1) * s   # días necesarios antes de poder construir el primer vector
    valid_rows = []
    valid_dates = []
    
    #bucle ventan deslizante
    for t in range(warmup, T):
        # Recoger los k pasos de historia: t, t-s, t-2s, ..., t-(k-1)s
        steps = [arr[t - i * s] for i in range(k)]   # lista de k arrays de longitud d
        # Verificar que todos los pasos tienen datos válidos
        o_lin_parts = np.concatenate(steps)   # [d·k]
        if np.any(np.isnan(o_lin_parts)):
            continue

        # Productos cuadráticos únicos
        o_nonlin = _quadratic_features(o_lin_parts)   # [d·k·(d·k+1)/2]

        # Vector completo: [1 | lineal | no-lineal]
        o_total = np.empty(dim_total)
        o_total[0] = 1.0
        o_total[1 : 1 + dim_lin]    = o_lin_parts
        o_total[1 + dim_lin :]       = o_nonlin

        valid_rows.append(o_total)
        valid_dates.append(X.index[t])

    if len(valid_rows) == 0:
        return np.empty((0, dim_total)), pd.DatetimeIndex([])

    O_total = np.array(valid_rows)   # [T_valid, dim_total]
    dates   = pd.DatetimeIndex(valid_dates)

    print(f"[ngrc] Dimensión reservorio: dim_lin={dim_lin}, "
          f"dim_nonlin={dim_nonlin}, dim_total={dim_total}")
    print(f"[ngrc] Filas válidas: {len(valid_rows)} / {T - warmup}  "
          f"(warm-up descartado: {warmup} días)")

    return O_total, dates


# ── 2. Entrenamiento (ridge regression) ──────────────────────────────────────

def train_ngrc(
    O_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1e-4,
) -> np.ndarray:
    """Ajusta los pesos de salida W_out mediante ridge regression.

    "La fórmula cerrada de la ridge regression es:
         W_out = Y · O^T · (O · O^T + α · I)^{-1}

     donde:
       - O es la matriz de observaciones [T_train, dim_total]
       - Y es el vector de targets [T_train]
       - α es el parámetro de regularización

     La regularización α previene el sobreajuste: sin ella, W_out puede
     ajustarse perfectamente a los datos de train pero fallar en validación
     porque aprende el ruido en lugar de la señal.

     Un α grande → más regularización → W_out más pequeño y suave.
     Un α pequeño → menos regularización → más ajuste al train pero riesgo
     de sobreajuste."

    Parameters
    ----------
    O_train : np.ndarray [T_train, dim_total] — matriz de observaciones train
    y_train : np.ndarray [T_train]            — targets de entrenamiento
    alpha   : float                           — parámetro de regularización L2

    Returns
    -------
    W_out : np.ndarray [dim_total] — vector de pesos ajustados
    """
    # Forma vectorizada: W = (O^T O + α I)^{-1} O^T y
    # Equivalente a la forma matricial pero más eficiente numéricamente
    OtO = O_train.T @ O_train                              # [dim, dim]
    reg = OtO + alpha * np.eye(OtO.shape[0])               # regularización
    Oty = O_train.T @ y_train                              # [dim]
    W_out = np.linalg.solve(reg, Oty)                      # solución de Ax = b
    return W_out


def train_ngrc_weighted(
    O_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1e-4,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Ridge regression con pesos por muestra para compensar desequilibrio de clases.

    "Con 15% de positivos y 85% de negativos, el modelo sin pesos minimiza el
     error cuadrático tratando todos los días igual. Como hay 5.7 veces más
     negativos que positivos, aprende principalmente a predecir 0.

     La solución es asignar mayor peso a los días de evento:
         peso_positivo = n_negativos / n_positivos  ≈ 5.7
         peso_negativo = 1.0

     Matemáticamente, los pesos se incorporan como una matriz diagonal S:
         W_out = (O^T · S · O + α · I)^{-1} · O^T · S · y

     El truco computacional es equivalente y más eficiente: si multiplicamos
     cada fila i de O por √(peso_i) y cada elemento y_i por √(peso_i), la
     ridge regression estándar sobre los datos escalados da exactamente la
     misma solución que la fórmula con S. Esto evita construir la matriz
     diagonal S de tamaño [T, T]."

    Parameters
    ----------
    O_train       : np.ndarray [T_train, dim_total]
    y_train       : np.ndarray [T_train]
    alpha         : regularización L2
    sample_weight : np.ndarray [T_train] — si None, calcula pesos balanceados
                    automáticamente según la proporción de clases en y_train

    Returns
    -------
    W_out : np.ndarray [dim_total]
    """
    if sample_weight is None:
        n_pos = max(1, int((y_train == 1).sum()))
        n_neg = max(1, int((y_train == 0).sum()))
        sample_weight = np.where(y_train == 1, n_neg / n_pos, 1.0)

    # Escalar filas por √(peso): equivale a la ridge weighted sin construir S
    sqrt_w = np.sqrt(sample_weight)
    O_w    = O_train * sqrt_w[:, None]   # [T, dim]
    y_w    = y_train * sqrt_w            # [T]

    OtO = O_w.T @ O_w
    reg = OtO + alpha * np.eye(OtO.shape[0])
    Oty = O_w.T @ y_w
    return np.linalg.solve(reg, Oty)


def predict_ngrc(
    O: np.ndarray,
    W_out: np.ndarray,
) -> np.ndarray:
    """Genera predicciones con el modelo entrenado.

    "La predicción del NG-RC para el día t es simplemente el producto escalar
     entre el vector de observaciones O(t) y los pesos W_out:
         ŷ(t) = W_out · O(t)

     Es una combinación lineal de las features lineales y cuadráticas del
     histórico reciente. Toda la no-linealidad está en la construcción de
     O(t) — el readout es siempre lineal."

    Parameters
    ----------
    O     : np.ndarray [T, dim_total] — matriz de observaciones
    W_out : np.ndarray [dim_total]    — pesos del modelo entrenado

    Returns
    -------
    np.ndarray [T] — predicciones continuas
    """
    return O @ W_out


# ── 3. Selección del parámetro de regularización ──────────────────────────────

def select_alpha(
    O_train: np.ndarray,
    y_train: np.ndarray,
    O_val: np.ndarray,
    y_val: np.ndarray,
    alphas: list[float] | None = None,
    metric: str = "mse",
) -> tuple[float, pd.DataFrame]:
    """Selecciona el α óptimo evaluando sobre el período de validación.

    "Probamos cada valor de α en la cuadrícula [1e-8, 1e-6, ..., 10.0]:
       1. Entrenamos W_out con ese α sobre los datos de train.
       2. Calculamos el error (MSE) o F1 sobre los datos de validación.
       3. Elegimos el α que minimiza el error (o maximiza el F1) en validación.

     Este proceso es correcto porque la validación no se usa para entrenar W_out
     — solo para elegir el hiperparámetro α. Los datos de test no se tocan."

    Parameters
    ----------
    O_train, O_val : matrices de observaciones train y validación
    y_train, y_val : targets train y validación
    alphas         : cuadrícula de valores; default [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 10.0]
    metric         : 'mse' (regresión) o 'f1' (clasificación binaria)

    Returns
    -------
    best_alpha : float — valor óptimo de α
    results_df : pd.DataFrame con columnas [alpha, score] — para diagnóstico
    """
    if alphas is None:
        alphas = [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 10.0]

    records = []
    for a in alphas:
        W = train_ngrc(O_train, y_train, alpha=a)
        y_pred = predict_ngrc(O_val, W)

        if metric == "mse":
            score = float(np.mean((y_val - y_pred) ** 2))
        elif metric == "f1":
            # Umbral 0.5 para clasificación binaria — se afina en calibrate_threshold
            pred_bin = (y_pred >= 0.5).astype(int)
            tp = int(np.sum((pred_bin == 1) & (y_val == 1)))
            fp = int(np.sum((pred_bin == 1) & (y_val == 0)))
            fn = int(np.sum((pred_bin == 0) & (y_val == 1)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            score = -2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        else:
            raise ValueError(f"metric debe ser 'mse' o 'f1', recibido: {metric!r}")

        records.append({"alpha": a, "score": score})

    results_df = pd.DataFrame(records)

    if metric == "mse":
        best_idx = results_df["score"].idxmin()
    else:
        best_idx = results_df["score"].idxmin()   # score = −F1, así que min = mejor

    best_alpha = float(results_df.loc[best_idx, "alpha"])

    print(f"\n[ngrc] Selección de α ({metric}):")
    for _, row in results_df.iterrows():
        mark = " ←" if row["alpha"] == best_alpha else ""
        print(f"  α={row['alpha']:.1e}  score={row['score']:.6f}{mark}")
    print(f"[ngrc] Mejor α: {best_alpha:.1e}")

    return best_alpha, results_df

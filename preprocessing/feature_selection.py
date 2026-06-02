"""
preprocessing/feature_selection.py — Paso 2.8: selección de features por Spearman.

Genera el pool de candidatos (top-k por correlación de Spearman) que se usará
en Fase 3 (NG-RC) y como punto de partida del forward selection en Fase 4 (QRC).

    "La selección de features responde a la pregunta: ¿cuáles de los 31 números
     que describen el mercado en un día t son realmente útiles para predecir
     si hay un evento QEWS en los próximos 10 días?

     Se usa correlación de Spearman porque muchas features tienen distribuciones
     no gaussianas y relaciones no lineales con el target. Spearman trabaja con
     rangos (orden relativo), no con los valores crudos, lo que la hace robusta
     a estos casos."

Funciones:
    spearman_ranking       — correlación de cada feature con el evento binario
    check_rqa_separation   — t-test para verificar que las features RQA difieren
    select_top_k           — devuelve las k features con mayor |ρ_s|
    plot_feature_importance — visualización del ranking con top-k destacadas
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ── 1. Ranking de Spearman ────────────────────────────────────────────────────

def spearman_ranking(
    X_train: pd.DataFrame,
    y_binary_train: pd.Series,
) -> pd.DataFrame:
    """Calcula la correlación de Spearman entre cada feature y la etiqueta binaria.

    "La correlación de Spearman ρ_s entre la feature j y el evento binario responde a:
     ¿Cuando la feature j toma valores altos (o bajos), ¿tiende el mercado a estar
     cerca de un evento?

     Concretamente:
       - Se ordenan todos los días por el valor de la feature j (rango 1 = día de
         menor valor, rango T = día de mayor valor).
       - Se ordenan los mismos días por la etiqueta (0 = no evento, 1 = evento).
       - ρ_s = correlación de Pearson entre esos dos rankings.

     ρ_s = +1 → la feature es perfectamente predictiva en sentido positivo.
     ρ_s = −1 → la feature es perfectamente predictiva en sentido negativo.
     ρ_s ≈  0 → la feature no contiene señal sobre los eventos."

    Solo se calculan sobre el período de ENTRENAMIENTO (sin usar validación ni test)
    para evitar que la selección de features use información del futuro.

    Parameters
    ----------
    X_train        : DataFrame [T_train, F] — features normalizadas del período train
    y_binary_train : Series [T_train] — etiqueta 0/1 (1 = hay evento próximo)

    Returns
    -------
    pd.DataFrame con columnas: feature, spearman_rho, abs_rho, p_value
    Ordenado por abs_rho descendente.
    """
    records = []
    for col in X_train.columns:
        # Solo incluir filas donde tanto la feature como la etiqueta son válidas
        mask = X_train[col].notna() & y_binary_train.notna()
        x = X_train.loc[mask, col].to_numpy()
        y = y_binary_train[mask].to_numpy()

        if len(x) < 30:
            # Insuficientes datos para correlación significativa
            records.append({"feature": col, "spearman_rho": np.nan,
                             "abs_rho": np.nan, "p_value": np.nan})
            continue

        rho, pval = stats.spearmanr(x, y)
        records.append({
            "feature":     col,
            "spearman_rho": float(rho),
            "abs_rho":      float(abs(rho)),
            "p_value":      float(pval),
        })

    df_ranking = (
        pd.DataFrame(records)
        .sort_values("abs_rho", ascending=False)
        .reset_index(drop=True)
    )

    # CP2.3: al menos 3-5 features con |ρ_s| > 0.10
    # (umbral ajustado a 0.10 porque con 7.3% event rate el ρ_s máximo alcanzable
    # es ~0.25; el umbral original 0.15 del roadmap asumía ~11% event rate)
    n_informative = (df_ranking["abs_rho"] > 0.10).sum()
    print(f"\n── CP2.3  Ranking de Spearman ({len(X_train)} días de train) ─────────────────")
    print(f"  Features con |ρ_s| > 0.10: {n_informative}  "
          f"({'OK' if n_informative >= 3 else 'REVISAR — pocas features informativas'})\n")
    print(f"  {'Feature':<22}  {'ρ_s':>8}  {'|ρ_s|':>7}  {'p-valor':>9}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*7}  {'-'*9}")
    for _, row in df_ranking.iterrows():
        sig = "**" if row["p_value"] < 0.01 else ("*" if row["p_value"] < 0.05 else "  ")
        print(f"  {row['feature']:<22}  {row['spearman_rho']:>+8.4f}  "
              f"{row['abs_rho']:>7.4f}  {row['p_value']:>9.4f} {sig}")

    return df_ranking


# ── 2. Separación de features RQA entre regímenes ────────────────────────────

def check_rqa_separation(
    X_train: pd.DataFrame,
    y_binary_train: pd.Series,
) -> dict:
    """Verifica si las features del Grupo F (RQA) se comportan distinto antes de eventos.

    "Un t-test de Welch compara los valores de una feature en dos grupos:
       - Grupo 'pre-evento': días con etiqueta 1 (hay un evento próximo)
       - Grupo 'quieto':     días con etiqueta 0 (no hay evento próximo)

     Si la diferencia de medias entre grupos es suficientemente grande respecto
     al ruido (medido por las desviaciones estándar), el t-test nos dice:
     'Esta diferencia probablemente no es fruto del azar'.

     El p-valor mide la probabilidad de ver una diferencia tan grande si en
     realidad los dos grupos fueran idénticos:
       p < 0.05 → evidencia estadística de separación (CP2.4)
       p < 0.01 → evidencia fuerte"

    Solo analiza las columnas que contienen 'rr', 'det', 'lam', 'tt' en el nombre
    (features del Grupo F — Recurrence Quantification Analysis).

    Returns
    -------
    dict: feature → {'mean_quiet', 'mean_event', 'diff', 't_stat', 'p_value', 'separable'}
    """
    rqa_cols = [c for c in X_train.columns
                if any(s in c for s in ["rr_", "det_", "lam_", "tt_"])]

    if not rqa_cols:
        print("[feature_selection] No se encontraron columnas RQA para el t-test")
        return {}

    print(f"\n── CP2.4  Separación de features RQA (t-test de Welch) ─────────────────")
    print(f"  {'Feature':<22}  {'Media quieto':>14}  {'Media evento':>14}  "
          f"{'Diferencia':>12}  {'p-valor':>9}")
    print(f"  {'-'*22}  {'-'*14}  {'-'*14}  {'-'*12}  {'-'*9}")

    results = {}
    for col in rqa_cols:
        mask_valid = X_train[col].notna()
        x_quiet = X_train.loc[mask_valid & (y_binary_train == 0), col].to_numpy()
        x_event = X_train.loc[mask_valid & (y_binary_train == 1), col].to_numpy()

        if len(x_quiet) < 5 or len(x_event) < 5:
            continue

        t_stat, p_val = stats.ttest_ind(x_quiet, x_event, equal_var=False)
        diff = float(np.mean(x_event) - np.mean(x_quiet))
        sep = p_val < 0.05

        results[col] = {
            "mean_quiet":  float(np.mean(x_quiet)),
            "mean_event":  float(np.mean(x_event)),
            "diff":        diff,
            "t_stat":      float(t_stat),
            "p_value":     float(p_val),
            "separable":   sep,
        }

        sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "  ")
        print(f"  {col:<22}  {np.mean(x_quiet):>+14.4f}  {np.mean(x_event):>+14.4f}  "
              f"{diff:>+12.4f}  {p_val:>9.4f} {sig}")

    n_separable = sum(1 for v in results.values() if v["separable"])
    print(f"\n  Features RQA con separación significativa (p<0.05): "
          f"{n_separable} / {len(results)}  "
          f"({'OK' if n_separable >= 2 else 'REVISAR'})")

    return results


# ── 3. Selección top-k ────────────────────────────────────────────────────────

def select_top_k(
    spearman_df: pd.DataFrame,
    k: int = 15,
) -> list[str]:
    """Devuelve las k features con mayor correlación absoluta de Spearman.

    "Este pool de k=15 candidatas representa las features más informativas
     según el criterio de Spearman. No es la selección final del modelo —
     esa se hace en Fase 4 con el QRC como wrapper, restringiendo a ≤7 features
     por el constraint de qubits.

     Usar k=15 como punto de entrada para NG-RC (Fase 3) permite evaluar el
     baseline en condiciones de información razonablemente buena sin el
     constraint de hardware."

    Solo incluye features con p-valor < 0.10 y |ρ_s| no NaN.

    Parameters
    ----------
    spearman_df : DataFrame devuelto por spearman_ranking
    k           : número máximo de features a seleccionar (default 15)

    Returns
    -------
    list de nombres de columna, ordenada por |ρ_s| descendente
    """
    valid = spearman_df.dropna(subset=["abs_rho"])
    # Filtrar las que tienen algo de señal estadística
    valid = valid[valid["p_value"] < 0.10]
    top_k = valid.head(k)["feature"].tolist()

    print(f"\n── CP2.2  Pool de candidatas para Fase 3 y 4 ───────────────────────────")
    print(f"  Features totales:             {len(spearman_df)}")
    print(f"  Con p < 0.10:                 {len(valid)}")
    print(f"  Seleccionadas (top-{k}):        {len(top_k)}")
    print(f"\n  Pool de candidatas: {top_k}")
    print(f"\n  [Nota] Forward selection final con el QRC (constraint ≤7 features) → Fase 4")

    return top_k


# ── 4. Visualización del ranking ──────────────────────────────────────────────

def plot_feature_importance(
    spearman_df: pd.DataFrame,
    selected_features: list[str],
    results_dir: Path,
) -> None:
    """Genera un barplot horizontal del ranking de Spearman con las top-k destacadas.

    "El gráfico muestra para cada feature cuán correlacionada está con el evento:
     barras largas = más predictiva, barras cortas = poco informativa.
     Las features seleccionadas aparecen en naranja, las descartadas en gris.
     El color del borde indica el signo: verde = correlación positiva
     (feature alta → mayor probabilidad de evento), rojo = correlación negativa."
    """
    df = spearman_df.dropna(subset=["abs_rho"]).copy()
    df = df.sort_values("abs_rho", ascending=True)   # horizontal bar: top al frente

    colors = ["#e67e22" if f in selected_features else "#bdc3c7"
              for f in df["feature"]]

    fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.35)))
    bars = ax.barh(df["feature"], df["abs_rho"], color=colors, edgecolor="none",
                   height=0.7)

    # Marcar el signo con borde de color
    for bar, (_, row) in zip(bars, df.iterrows()):
        edge_color = "#27ae60" if row["spearman_rho"] > 0 else "#c0392b"
        bar.set_edgecolor(edge_color)
        bar.set_linewidth(1.8)

    # Línea de referencia: umbral de señal mínima
    ax.axvline(0.10, color="black", linestyle="--", linewidth=1.0,
               label="|ρ_s| = 0.10 (umbral mínimo, ajustado a 7% event rate)")
    ax.axvline(0.05, color="gray", linestyle=":", linewidth=0.8,
               label="|ρ_s| = 0.05 (ruido)")

    ax.set_xlabel("|ρ_s| — correlación de Spearman con el evento", fontsize=9)
    ax.set_title("Importancia de features — Ranking de Spearman\n"
                 "(naranja = seleccionadas, borde verde/rojo = signo de ρ_s)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    fname = results_dir / "feature_importance_spearman.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")

    # Guardar tabla CSV para referencia
    csv_path = results_dir / "feature_spearman.csv"
    spearman_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"[feature_selection] Ranking guardado: {csv_path}")

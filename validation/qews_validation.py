"""
validation/qews_validation.py — Verificación cuantitativa de la señal QEWS.

Implementa los Puntos de Prueba CP1.1 – CP1.6 del roadmap.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ── CP0.2b — Integridad de datos en períodos críticos ────────────────────────

def check_data_near_events(
    close: pd.DataFrame,
    clusters: list[dict],
    window_before: int = 30,
    window_after: int = 10,
) -> None:
    """CP0.2b: verifica que no hay NaN en close en la ventana alrededor de cada clúster.

    Parameters
    ----------
    close          : DataFrame de precios (índice = fechas)
    clusters       : lista de clústeres con 'peak_date'
    window_before  : días hábiles antes del pico a verificar
    window_after   : días hábiles después del pico a verificar
    """
    print("\n── CP0.2b  Integridad cerca de eventos ─────────────────────────")
    if not clusters:
        print("  Sin clústeres — check omitido")
        return

    issues: list[str] = []
    for ev in clusters:
        peak = pd.Timestamp(ev["peak_date"])
        idx  = close.index.searchsorted(peak)
        i0   = max(0, idx - window_before)
        i1   = min(len(close), idx + window_after + 1)
        window_data = close.iloc[i0:i1]
        n_nan = window_data.isna().sum().sum()
        if n_nan > 0:
            bad_cols = window_data.columns[window_data.isna().any()].tolist()
            issues.append(f"    {str(peak)[:10]}: {n_nan} NaN en {bad_cols[:3]}")

    if issues:
        print(f"  NaN detectados cerca de {len(issues)} eventos:")
        for msg in issues:
            print(msg)
    else:
        print(f"  Sin NaN en ±{window_before}/{window_after}d alrededor de "
              f"{len(clusters)} eventos ✓")


# ── CP1.1 — ρ es una matriz de densidad válida ────────────────────────────────

def check_density_matrix(verify_results: dict) -> None:
    """Imprime resultados del CP1.1."""
    print("\n── CP1.1  Validez de ρ(t) ──────────────────────────────────────")
    print(f"  Tr(ρ) = 1 en todos los samples: {verify_results['trace_ok']}")
    print(f"  Todos λᵢ ≥ 0:                   {verify_results['eigenvalues_ok']}")
    print(f"  ρ simétrica:                     {verify_results['symmetric_ok']}")
    for d in verify_results["details"][:3]:
        print(f"    t={d['t']:4d}  Tr={d['trace']:.8f}  λ_min={d['min_eigval']:.2e}  "
              f"sym={d['symmetric']}")


# ── CP1.2 — ERI en rango esperado ────────────────────────────────────────────

def check_eri_range(eri: np.ndarray) -> None:
    """CP1.2: ERI ∈ (0, 0.75) para d=4 el máximo teórico es 1-1/4 = 0.75."""
    valid = eri[np.isfinite(eri)]
    below = (valid < 0).sum()
    above = (valid > 0.75).sum()
    print("\n── CP1.2  Rango de ERI ─────────────────────────────────────────")
    print(f"  Min: {valid.min():.4f}   Max: {valid.max():.4f}   "
          f"Media: {valid.mean():.4f}")
    print(f"  Valores < 0:    {below}  {'OK' if below == 0 else 'ERROR'}")
    print(f"  Valores > 0.75: {above}  {'OK' if above == 0 else 'REVISAR'}")


# ── CP1.3 — QEWS centrado (media ≈ 0, std ≈ 1) ───────────────────────────────

def check_qews_stats(qews: np.ndarray, train_end_idx: int | None = None) -> None:
    """CP1.3: sobre el período de train, QEWS debe estar centrado.

    Parameters
    ----------
    qews          : array completo de QEWS
    train_end_idx : índice (exclusivo) del final del período de train.
                    Si None, se usa todo el array (comportamiento anterior).
    """
    subset = qews[:train_end_idx] if train_end_idx is not None else qews
    valid  = subset[np.isfinite(subset)]
    mu  = valid.mean()
    sig = valid.std()
    period = f"train (primeros {train_end_idx} días)" if train_end_idx else "período completo"
    print("\n── CP1.3  Estadísticas de QEWS ─────────────────────────────────")
    print(f"  Período evaluado: {period}")
    print(f"  Media: {mu:+.4f}  (esperado ≈ 0)")
    print(f"  Std:   {sig:.4f}  (esperado ≈ 1)")
    mu_ok  = abs(mu)  < 0.3
    std_ok = abs(sig - 1.0) < 0.3
    print(f"  {'OK' if mu_ok  else 'REVISAR'} media  |  {'OK' if std_ok else 'REVISAR'} std")


# ── CP1.4 — Anticipación visual ───────────────────────────────────────────────

def check_anticipation(
    qews: np.ndarray,
    event_mask: np.ndarray,
    dates: pd.DatetimeIndex,
    pre_window: int = 30,
    baseline_window: int = 90,
    threshold_sigma: float = 1.0,
) -> None:
    """CP1.4: QEWS es mayor en los días previos a eventos que en períodos tranquilos."""
    event_indices = np.where(event_mask)[0]
    pre_means, base_means = [], []

    for idx in event_indices:
        pre_start  = max(0, idx - pre_window)
        base_start = max(0, idx - baseline_window)

        pre_vals  = qews[pre_start : idx]
        base_vals = qews[base_start : idx - pre_window]

        if len(pre_vals) < 5 or len(base_vals) < 5:
            continue
        if not (np.isfinite(pre_vals).all() and np.isfinite(base_vals).all()):
            continue

        pre_means.append(np.nanmean(pre_vals))
        base_means.append(np.nanmean(base_vals))

    if not pre_means:
        print("\n── CP1.4  Sin eventos suficientes para calcular anticipación")
        return

    pre_mean  = np.mean(pre_means)
    base_mean = np.mean(base_means)
    n_above   = sum(1 for p in pre_means if p > threshold_sigma)

    print("\n── CP1.4  Anticipación de eventos ──────────────────────────────")
    print(f"  QEWS medio 30d pre-evento:     {pre_mean:+.3f}")
    print(f"  QEWS medio 60-90d pre-evento:  {base_mean:+.3f}")
    print(f"  Eventos con QEWS_pre > +{threshold_sigma}σ:  "
          f"{n_above} / {len(pre_means)}  "
          f"({'OK' if n_above >= len(pre_means)*0.4 else 'REVISAR'})")


# ── CP1.5 — Correlograma QEWS vs volatilidad futura ──────────────────────────

def check_cross_correlation(
    qews: np.ndarray,
    close: pd.DataFrame,
    dates: pd.DatetimeIndex,
    reference_ticker: str = "QQQ",
    lags: list[int] | None = None,
    results_dir: Path | None = None,
) -> None:
    """CP1.5: Correlación cruzada QEWS(t) vs volatilidad futura del índice."""
    if lags is None:
        lags = [0, 5, 10, 20, 30, 60]

    prices = close[reference_ticker].reindex(dates)
    log_p  = np.log(prices.to_numpy(dtype=np.float64))
    r      = np.full(len(log_p), np.nan)
    r[1:]  = log_p[1:] - log_p[:-1]

    # Volatilidad realizada (std 21d rodante)
    vol = pd.Series(r).rolling(21, min_periods=21).std(ddof=1).to_numpy()

    # Filtrar NaN
    valid = np.isfinite(qews) & np.isfinite(vol)

    print("\n── CP1.5  Correlación cruzada QEWS → volatilidad futura ────────")
    print(f"  {'Lag (días)':>12}  {'Corr(QEWS, vol_t+lag)':>22}")

    corrs: list[tuple[int, float]] = []
    for lag in lags:
        q = qews[valid][: -lag] if lag > 0 else qews[valid]
        v = vol[valid][lag:]    if lag > 0 else vol[valid]
        min_len = min(len(q), len(v))
        if min_len < 30:
            continue
        corrs.append((lag, float(np.corrcoef(q[:min_len], v[:min_len])[0, 1])))

    # Criterio: la correlación debe ser monotónicamente no decreciente con el lag
    # (refleja que QEWS precede a la volatilidad con un lead > 0 días)
    prev_corr = -np.inf
    for lag, corr in corrs:
        monotone_ok = corr >= prev_corr - 0.02   # tolerancia numérica de 0.02
        prev_corr   = corr
        if lag == 0:
            status = "↑ baseline"
        else:
            status = "↑ OK" if monotone_ok else "↓ revisar (no monótono)"
        print(f"  {lag:>12}  {corr:>+.4f}  {status}")

    # Resumen: ¿la última correlación (lag máximo) es positiva?
    if corrs:
        last_lag, last_corr = corrs[-1]
        zero_cross = next(
            (lags[i] for i in range(1, len(corrs)) if corrs[i][1] >= 0 > corrs[i-1][1]),
            None,
        )
        cross_str = (f"cruce por cero ≈ lag {zero_cross}d"
                     if zero_cross else
                     ("siempre positiva" if corrs[0][1] >= 0 else "nunca cruza cero"))
        last_ok = last_corr > 0
        print(f"  Resumen: {cross_str}  |  lag {last_lag}d → {last_corr:+.4f}  "
              f"{'✓' if last_ok else '← REVISAR: último lag negativo'}")


# ── CP1.6 — Warm-up correcto ──────────────────────────────────────────────────

def check_warmup(
    qews: np.ndarray,
    eri: np.ndarray,
    dates: pd.DatetimeIndex,
    expected_warmup: int = 312,
) -> None:
    """CP1.6: Los primeros expected_warmup días no tienen valor de QEWS."""
    first_valid_qews = int(np.argmax(np.isfinite(qews))) if np.isfinite(qews).any() else -1
    first_valid_eri  = int(np.argmax(np.isfinite(eri)))  if np.isfinite(eri).any()  else -1

    print("\n── CP1.6  Warm-up ───────────────────────────────────────────────")
    print(f"  Primeros {expected_warmup} días esperados como NaN")
    print(f"  Primer ERI  válido: índice {first_valid_eri}  "
          f"({str(dates[first_valid_eri])[:10] if first_valid_eri >= 0 else 'n/d'})")
    print(f"  Primer QEWS válido: índice {first_valid_qews}  "
          f"({str(dates[first_valid_qews])[:10] if first_valid_qews >= 0 else 'n/d'})")
    ok = first_valid_qews >= expected_warmup - 30   # margen de ±30 días
    print(f"  {'OK' if ok else 'REVISAR — demasiado poco warm-up'}")


# ── Visualización principal ───────────────────────────────────────────────────

def plot_qews_overview(
    qews: np.ndarray,
    eri: np.ndarray,
    event_mask: np.ndarray,
    dates: pd.DatetimeIndex,
    close: pd.DataFrame,
    reference_ticker: str = "QQQ",
    threshold: float = 2.15,
    clusters: list[dict] | None = None,
    results_dir: Path | None = None,
) -> None:
    """Gráfico de 3 paneles: precio índice, ERI, QEWS con eventos marcados.

    Si se pasa `clusters`, el panel de precio muestra bandas coloreadas por
    dirección (verde=alcista, rojo=bajista) en lugar de líneas individuales.
    """
    prices = close[reference_ticker].reindex(dates)

    _DIR_COLOR = {1: "#2ecc71", -1: "#e74c3c", 0: "#95a5a6"}

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Panel 1 — Precio de referencia
    ax = axes[0]
    ax.plot(dates, prices.to_numpy(), color="steelblue", linewidth=1)

    if clusters:
        for ev in clusters:
            color = _DIR_COLOR.get(ev.get("direction", 0), "#95a5a6")
            ax.axvspan(ev["start"], ev["end"], color=color, alpha=0.25)
            ret = ev.get("forward_return", None)
            label = (f"{str(ev['peak_date'])[:10]}\n"
                     f"{'+' if ev.get('direction') == 1 else ('↓' if ev.get('direction') == -1 else '?')}"
                     f"{ret:+.1%}" if ret is not None else
                     f"{str(ev['peak_date'])[:10]}\n?")
            y_pos = prices.reindex([ev["peak_date"]], method="nearest").iloc[0]
            ax.annotate(
                label,
                xy=(ev["peak_date"], y_pos),
                xytext=(0, 12), textcoords="offset points",
                fontsize=6, ha="center", va="bottom",
                color=color,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.5),
            )
    else:
        for d in dates[event_mask]:
            ax.axvline(d, color="red", alpha=0.3, linewidth=0.8)

    ax.set_ylabel(reference_ticker)
    n_cl = len(clusters) if clusters else event_mask.sum()
    label_str = f"clústeres ({n_cl})" if clusters else f"eventos raw ({n_cl})"
    ax.set_title(f"Precio de cierre — {reference_ticker}  [{label_str}]")

    # Panel 2 — ERI
    ax = axes[1]
    valid_eri = np.where(np.isfinite(eri), eri, np.nan)
    ax.plot(dates, valid_eri, color="darkorange", linewidth=1)
    if clusters:
        for ev in clusters:
            color = _DIR_COLOR.get(ev.get("direction", 0), "#95a5a6")
            ax.axvspan(ev["start"], ev["end"], color=color, alpha=0.15)
    ax.set_ylabel("ERI")
    ax.set_title("Entanglement Risk Index (ERI)")

    # Panel 3 — QEWS
    ax = axes[2]
    valid_qews = np.where(np.isfinite(qews), qews, np.nan)
    ax.plot(dates, valid_qews, color="purple", linewidth=1, label="QEWS")
    ax.axhline(threshold, linestyle="--", color="red", linewidth=1,
               label=f"Umbral {threshold}")
    ax.axhline(0, linestyle=":", color="gray", linewidth=0.8)
    if clusters:
        for ev in clusters:
            color = _DIR_COLOR.get(ev.get("direction", 0), "#95a5a6")
            ax.axvspan(ev["start"], ev["end"], color=color, alpha=0.20)
        # Marcadores en los picos de cada clúster
        peak_dates = [ev["peak_date"] for ev in clusters]
        peak_idx = [np.searchsorted(dates, pd.Timestamp(d)) for d in peak_dates]
        peak_idx = [i for i in peak_idx if i < len(qews) and np.isfinite(qews[i])]
        if peak_idx:
            ax.scatter(
                [dates[i] for i in peak_idx],
                [qews[i] for i in peak_idx],
                color="black", s=50, zorder=6, marker="^",
                label=f"Picos clúster ({len(peak_idx)})",
            )
    elif event_mask.sum() > 0:
        ax.scatter(
            dates[event_mask],
            qews[event_mask],
            color="red", s=20, zorder=5, label=f"Eventos ({event_mask.sum()})",
        )
    ax.set_ylabel("QEWS (z-score)")
    ax.set_title("Quantum Early Warning Signal (QEWS)")
    ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()

    if results_dir is not None:
        path = Path(results_dir) / "qews_overview.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[plot] Guardado: {path}")
    else:
        plt.show()
    plt.close(fig)


def plot_cluster_zoom(
    clusters: list[dict],
    close: pd.DataFrame,
    reference_ticker: str = "QQQ",
    window_days: int = 21,
    results_dir: Path | None = None,
) -> None:
    """Grid de mini-subplots con el precio QQQ ±window_days alrededor de cada clúster.

    Cada subplot muestra la ventana de precio, marca el día pico con línea
    vertical y anota la dirección + retorno 21d en el título.
    """
    if not clusters:
        return

    prices = close[reference_ticker].sort_index()
    n = len(clusters)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    _DIR_COLOR = {1: "#2ecc71", -1: "#e74c3c", 0: "#95a5a6"}

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes_flat = axes.flatten() if n > 1 else [axes]

    for i, ev in enumerate(clusters):
        ax = axes_flat[i]
        peak = pd.Timestamp(ev["peak_date"])
        color = _DIR_COLOR.get(ev.get("direction", 0), "#95a5a6")

        # Ventana de ±window_days hábiles alrededor del pico
        price_arr = prices[prices.index <= peak].iloc[-window_days:]
        after = prices[prices.index > peak].iloc[:window_days]
        window_prices = pd.concat([price_arr, after])

        if window_prices.empty:
            ax.set_visible(False)
            continue

        ax.plot(window_prices.index, window_prices.values,
                color="steelblue", linewidth=1.2)
        ax.axvline(peak, color=color, linewidth=1.5, linestyle="--")
        ax.axvspan(peak, after.index[window_days - 1] if len(after) >= window_days
                   else (after.index[-1] if not after.empty else peak),
                   color=color, alpha=0.10)

        ret = ev.get("forward_return")
        dir_str = "↑ Alcista" if ev.get("direction") == 1 else \
                  ("↓ Bajista" if ev.get("direction") == -1 else "? Sin dir.")
        ret_str = f"  ret21d={ret:+.1%}" if ret is not None else ""
        ax.set_title(
            f"[{i+1}] {str(peak)[:10]}  {dir_str}{ret_str}\n"
            f"cluster: {ev['n_days']}d",
            fontsize=8, color=color, fontweight="bold",
        )
        ax.tick_params(axis="x", labelsize=6, rotation=30)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel(reference_ticker, fontsize=7)

    # Ocultar subplots vacíos
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Precio {reference_ticker} ±{window_days} días hábiles alrededor de cada clúster QEWS",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()

    if results_dir is not None:
        path = Path(results_dir) / "cluster_zoom.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[plot] Guardado: {path}")
    else:
        plt.show()
    plt.close(fig)

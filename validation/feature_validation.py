"""
validation/feature_validation.py — Validación visual estándar para cada grupo de features.

Genera dos figuras por grupo:
  1. <group>_overview.png  — series temporales de todas las features con bandas de clústeres
  2. <group>_event_study.png — comportamiento medio alineado al evento (pre/post)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


_DIR_COLOR  = {1: "#2ecc71", -1: "#e74c3c", 0: "#95a5a6"}
_MAX_PANELS = 8   # máximo de features por figura en el overview


# ── Figura 1: Series temporales con bandas de clústeres ──────────────────────

def plot_feature_overview(
    features: pd.DataFrame,
    clusters: list[dict],
    group_name: str,
    results_dir: Path,
) -> None:
    """Traza cada feature del grupo como serie temporal con bandas de eventos.

    Si el grupo tiene más de _MAX_PANELS features, se crean varias figuras
    numeradas (_part1, _part2, …).
    """
    cols    = list(features.columns)
    n_parts = (len(cols) + _MAX_PANELS - 1) // _MAX_PANELS

    for part in range(n_parts):
        part_cols = cols[part * _MAX_PANELS : (part + 1) * _MAX_PANELS]
        n = len(part_cols)
        fig, axes = plt.subplots(n, 1, figsize=(16, 2.4 * n), sharex=True)
        if n == 1:
            axes = [axes]

        for ax, col in zip(axes, part_cols):
            s = features[col].dropna()
            ax.plot(s.index, s.values, linewidth=0.9, color="steelblue")

            for ev in clusters:
                color = _DIR_COLOR.get(ev.get("direction", 0), "#95a5a6")
                ax.axvspan(ev["start"], ev["end"], color=color, alpha=0.18)

            ax.set_ylabel(col, fontsize=8)
            ax.tick_params(axis="both", labelsize=7)

        suffix = f"_part{part+1}" if n_parts > 1 else ""
        title  = f"Grupo {group_name} — features ({part_cols[0]} … {part_cols[-1]})"
        fig.suptitle(title, fontsize=10)
        plt.tight_layout()

        fname = results_dir / f"group_{group_name.lower()}_overview{suffix}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[plot] Guardado: {fname}")


# ── Figura 2: Event study — comportamiento medio alineado al evento ───────────

def plot_event_study(
    features: pd.DataFrame,
    clusters: list[dict],
    group_name: str,
    results_dir: Path,
    window_before: int = 30,
    window_after:  int = 10,
) -> None:
    """Para cada feature muestra el valor medio en el intervalo [-window_before, +window_after]
    días respecto al pico de cada clúster, separando alcistas y bajistas.

    También imprime un resumen numérico (media pre-evento vs. baseline).
    """
    lags = np.arange(-window_before, window_after + 1)
    cols = list(features.columns)

    bullish = [ev for ev in clusters if ev.get("direction") ==  1]
    bearish = [ev for ev in clusters if ev.get("direction") == -1]

    def _aligned(ev_list: list[dict], col: str) -> np.ndarray:
        """Devuelve array [N_eventos, N_lags] con el valor de la feature."""
        rows = []
        s = features[col]
        for ev in ev_list:
            peak = pd.Timestamp(ev["peak_date"])
            idx  = s.index.searchsorted(peak)
            i0   = idx + lags[0]
            i1   = idx + lags[-1] + 1
            if i0 < 0 or i1 > len(s):
                continue
            rows.append(s.iloc[i0:i1].to_numpy())
        return np.array(rows) if rows else np.empty((0, len(lags)))

    ncols = min(len(cols), 4)
    nrows = (len(cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 3.5 * nrows),
                             squeeze=False)

    print(f"\n── Event study — Grupo {group_name} ──────────────────────────")
    print(f"  {'Feature':<22}  {'Media pre30d alcista':>22}  "
          f"{'Media pre30d bajista':>22}  {'Baseline (quiet)':>18}")

    for i, col in enumerate(cols):
        ax = axes[i // ncols][i % ncols]

        b_mat  = _aligned(bullish, col)
        be_mat = _aligned(bearish, col)

        # Baseline: media global de la feature (período válido)
        baseline = float(features[col].dropna().mean())

        for mat, color, label in [
            (b_mat,  "#2ecc71", f"Alcista (n={len(b_mat)})"),
            (be_mat, "#e74c3c", f"Bajista (n={len(be_mat)})"),
        ]:
            if len(mat) == 0:
                continue
            mean_line = mat.mean(axis=0)
            std_line  = mat.std(axis=0)
            ax.plot(lags, mean_line, color=color, linewidth=1.5, label=label)
            ax.fill_between(lags, mean_line - std_line, mean_line + std_line,
                            color=color, alpha=0.15)

        ax.axvline(0, color="black", linewidth=1, linestyle="--")
        ax.axhline(baseline, color="gray", linewidth=0.8, linestyle=":",
                   label="baseline")
        ax.set_title(col, fontsize=8)
        ax.set_xlabel("días rel. al evento", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper left")

        # Resumen numérico: media en [-30, -1]
        pre_idx   = lags < 0
        b_pre     = float(b_mat[:, pre_idx].mean()) if len(b_mat) else float("nan")
        be_pre    = float(be_mat[:, pre_idx].mean()) if len(be_mat) else float("nan")
        print(f"  {col:<22}  {b_pre:>+22.4f}  {be_pre:>+22.4f}  {baseline:>+18.4f}")

    # Ocultar paneles vacíos
    for j in range(len(cols), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    fig.suptitle(
        f"Grupo {group_name} — Perfil medio ±{window_before}/{window_after}d alrededor de eventos",
        fontsize=10,
    )
    plt.tight_layout()
    fname = results_dir / f"group_{group_name.lower()}_event_study.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")

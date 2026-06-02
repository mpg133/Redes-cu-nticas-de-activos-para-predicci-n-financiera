"""
plot_threshold_sensitivity.py — Curva de sensibilidad del umbral QEWS.

Genera figura de calidad publicación para el TFG:
 - eje izquierdo : número de clústeres de eventos detectados
 - eje derecho   : % de días de entrenamiento con etiqueta positiva (proxy)
 - marcador      : θ = 1.0 (umbral seleccionado en config.py)
 - zona objetivo : entre 5 y 8 % de días positivos en entrenamiento

Uso:
    python plot_threshold_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from events.catalog import find_event_clusters

# ── Datos ─────────────────────────────────────────────────────────────────────

raw   = pd.read_parquet(ROOT / "results" / "features_d.parquet")
qews  = raw["qews"].dropna()
dates = qews.index

# días de entrenamiento (train_end = 2023-05-08, misma que en ablation.py)
TRAIN_END    = pd.Timestamp("2023-05-08")
N_TRAIN_DAYS = int((dates <= TRAIN_END).sum())
N_POS_FIXED  = 75   # etiquetas positivas calculadas con 15 clusters × 5 días (lead 8-12)

# ── Sweep de θ ────────────────────────────────────────────────────────────────

thetas        = np.arange(0.50, 3.51, 0.04)
n_clusters    = []
event_pct     = []   # % días donde QEWS > θ (días de evento crudo)
label_pct_tr  = []   # proxy: (n_clusters × 5) / N_TRAIN_DAYS × 100
pctiles       = []

for theta in thetas:
    mask = (qews > theta).to_numpy()
    c    = find_event_clusters(mask, dates, min_gap=5)
    n_c  = len(c)
    n_clusters.append(n_c)
    event_pct.append(mask.mean() * 100)
    label_pct_tr.append(min(n_c * 5 / N_TRAIN_DAYS * 100, 30.0))  # 5 días por cluster
    pctiles.append(float((qews < theta).mean() * 100))

n_clusters   = np.array(n_clusters, dtype=float)
event_pct    = np.array(event_pct)
label_pct_tr = np.array(label_pct_tr)
pctiles      = np.array(pctiles)

# ── Umbral seleccionado ───────────────────────────────────────────────────────

THETA_SEL = 1.00
idx_sel   = int(np.argmin(np.abs(thetas - THETA_SEL)))

n_sel     = n_clusters[idx_sel]
lbl_sel   = label_pct_tr[idx_sel]
pct_sel   = pctiles[idx_sel]
ev_sel    = event_pct[idx_sel]

# ── Figura ────────────────────────────────────────────────────────────────────

BLUE   = "#1565C0"
RED    = "#C62828"
GREEN  = "#2E7D32"
PURPLE = "#6A1B9A"
GRAY   = "#546E7A"

fig, ax1 = plt.subplots(figsize=(9, 5.2))
ax2      = ax1.twinx()

# Zona objetivo: 5–8 % de días positivos en entrenamiento
ax2.axhspan(5.0, 8.0, color=GREEN, alpha=0.10, zorder=0)
zone_label = mpatches.Patch(color=GREEN, alpha=0.25,
                             label="Zona objetivo: 5–8 % días positivos (train)")

# Curvas
lc, = ax1.plot(thetas, n_clusters,    color=BLUE, lw=2.2, label="N.º clústeres de eventos")
lr, = ax2.plot(thetas, label_pct_tr,  color=RED,  lw=2.2, linestyle="--",
               label="% días positivos en train (estimado)")

# ── Marcador del umbral seleccionado ─────────────────────────────────────────

ax1.axvline(THETA_SEL, color=BLUE, lw=1.6, linestyle=":", alpha=0.85)

# Punto en curva de clusters
ax1.scatter([THETA_SEL], [n_sel], color=BLUE, s=70, zorder=6)

# Punto en curva de etiquetas
ax2.scatter([THETA_SEL], [lbl_sel], color=RED, s=70, zorder=6)

# Anotación principal
ax1.annotate(
    (
        f"Umbral seleccionado\n"
        f"θ = {THETA_SEL:.2f}  (pct. {pct_sel:.0f})\n"
        f"{n_sel:.0f} clústeres detectados\n"
        f"~{lbl_sel:.1f} % días positivos (train)"
    ),
    xy=(THETA_SEL, n_sel),
    xytext=(THETA_SEL + 0.25, n_sel + 2.0),
    fontsize=9, color=BLUE,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=BLUE, alpha=0.85),
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
)

# ── Anotaciones de contexto ───────────────────────────────────────────────────

# Etiqueta zona verde
ax2.text(2.80, 6.4, "Zona objetivo\n5–8 %", fontsize=8, color=GREEN,
         ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREEN, alpha=0.7))

# Flecha mostrando el trade-off
ax1.annotate("", xy=(2.5, 4), xytext=(0.7, 14),
             arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.0,
                             connectionstyle="arc3,rad=-0.2"))
ax1.text(1.55, 11.5, "↑ θ  →  menos clusters\nmás selectivo",
         fontsize=8, color=GRAY, ha="center", style="italic")

# ── Eje superior: percentiles ─────────────────────────────────────────────────

ax_top = ax1.twiny()
ax_top.set_xlim(ax1.get_xlim())
tick_thetas  = [0.5, 1.0, 1.5, 1.76, 2.0, 2.5, 3.0, 3.5]
tick_labels  = [f"p{int(round(float((qews < t).mean()*100)))}" for t in tick_thetas]
ax_top.set_xticks(tick_thetas)
ax_top.set_xticklabels(tick_labels, fontsize=7.5, color=GRAY)
ax_top.set_xlabel("Percentil empírico del QEWS", fontsize=9, color=GRAY, labelpad=4)
ax_top.tick_params(axis="x", colors=GRAY)

# ── Ejes y etiquetas principales ─────────────────────────────────────────────

ax1.set_xlabel("Umbral θ (z-score QEWS sobre ventana 252 días)", fontsize=10.5)
ax1.set_ylabel("Número de clústeres de eventos", color=BLUE, fontsize=10)
ax2.set_ylabel("% días positivos en entrenamiento (estimado)", color=RED, fontsize=10)

ax1.tick_params(axis="y", labelcolor=BLUE)
ax2.tick_params(axis="y", labelcolor=RED)

ax1.set_xlim(thetas[0], thetas[-1])
ax1.set_ylim(-0.5, max(n_clusters) + 5)
ax2.set_ylim(-0.3, 28)

ax1.set_title(
    "Sensibilidad del catálogo de eventos al umbral θ\n"
    r"QEWS$(t)$ = z-score del ERI · ventana $W = 252$ días · separación mínima $\Delta_\mathrm{gap} = 5$ días",
    fontsize=10.5, pad=12,
)

# ── Leyenda ───────────────────────────────────────────────────────────────────

fig.legend(
    [lc, lr, zone_label],
    ["N.º clústeres de eventos",
     "% días positivos en train (proxy: $n_c \cdot 5 \,/\, N_\mathrm{train}$)",
     "Zona objetivo: 5–8 %"],
    loc="upper right", bbox_to_anchor=(0.97, 0.86),
    fontsize=8.8, framealpha=0.90,
)

ax1.grid(axis="x", alpha=0.20, linestyle=":")
ax1.grid(axis="y", alpha=0.15, linestyle=":")

fig.tight_layout(rect=[0, 0, 1, 0.97])

out = ROOT / "results" / "qews_threshold_sensitivity.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Figura guardada: {out}")

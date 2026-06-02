"""
plot_spearman_compact.py
Compact two-panel Spearman ranking figure for the thesis.

Left:  lollipop chart — top significant features (p < 0.05) only
Right: group-level summary bars

Output: results/fig_spearman_compact.png   (~half page, landscape)

Usage:
    python plot_spearman_compact.py
"""

from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent

# ── Palette & metadata ────────────────────────────────────────────────────────

COLORS = {
    "A": "#4472C4",
    "B": "#70AD47",
    "C": "#8C8C8C",
    "D": "#ED7D31",
    "F": "#7B3FA0",
}

GROUPS = {
    "A": ["r_1", "r_5", "r_21", "vol_5", "vol_21", "vol_63", "rsi_14", "macd", "vol_rel"],
    "B": ["corr_density", "lambda1_corr", "clust_coef", "mean_corr"],
    "C": ["s_struct", "ds_struct_5", "n_communities"],
    "D": ["eri", "qews", "dqews_5", "dqews_10", "rho_lambda_1", "rho_lambda_2", "rho_lambda_3"],
    "F": ["rr_ret", "det_ret", "lam_ret", "tt_ret", "rr_qews", "det_qews", "lam_qews", "tt_qews"],
}

GROUP_LABELS = {
    "A": "Grupo A\nIndicadores técnicos",
    "B": "Grupo B\nRed de correlación",
    "C": "Grupo C\nEntropía estructural",
    "D": "Grupo D\nSeñales QNA",
    "F": "Grupo F\nAnálisis de recurrencia",
}

PRETTY = {
    "r_1": r"$r^{(1)}$",
    "r_5": r"$r^{(5)}$",
    "r_21": r"$r^{(21)}$",
    "vol_5": r"$\sigma^{(5)}$",
    "vol_21": r"$\sigma^{(21)}$",
    "vol_63": r"$\sigma^{(63)}$",
    "rsi_14": "RSI(14)",
    "macd": "MACD",
    "vol_rel": r"$v_{\rm rel}$",
    "corr_density": r"$D_{\rm corr}$",
    "lambda1_corr": r"$\lambda_1^C$",
    "clust_coef": r"$C_{\rm clust}$",
    "mean_corr": r"$\bar{C}$",
    "s_struct": r"$S(t)$",
    "ds_struct_5": r"$\Delta S(t)$",
    "n_communities": r"$K(t)$",
    "eri": "ERI",
    "qews": "QEWS",
    "dqews_5": r"$\Delta_5$QEWS",
    "dqews_10": r"$\Delta_{10}$QEWS",
    "rho_lambda_1": r"$\lambda_1^\rho$",
    "rho_lambda_2": r"$\lambda_2^\rho$",
    "rho_lambda_3": r"$\lambda_3^\rho$",
    "rr_ret": r"$\mathrm{RR}_r$",
    "det_ret": r"$\mathrm{DET}_r$",
    "lam_ret": r"$\mathrm{LAM}_r$",
    "tt_ret": r"$\mathrm{TT}_r$",
    "rr_qews": r"$\mathrm{RR}_Q$",
    "det_qews": r"$\mathrm{DET}_Q$",
    "lam_qews": r"$\mathrm{LAM}_Q$",
    "tt_qews": r"$\mathrm{TT}_Q$",
}

# ── Load data ─────────────────────────────────────────────────────────────────

sp = pd.read_csv(ROOT / "results" / "feature_spearman.csv")
feat_to_grp = {f: g for g, fs in GROUPS.items() for f in fs}
sp["group"] = sp["feature"].map(feat_to_grp).fillna("?")
sp["label"] = sp["feature"].map(PRETTY).fillna(sp["feature"])
sp["sign"] = sp["spearman_rho"].apply(lambda x: "+" if x >= 0 else "−")

# Left panel: only significant (p < 0.05), sorted desc by |ρ| (top at top)
sig = sp[sp["p_value"] < 0.05].sort_values("abs_rho", ascending=False).reset_index(drop=True)

# Right panel: group-level mean |ρ| and count
grp_summary = (
    sp.groupby("group")
    .agg(mean_abs=("abs_rho", "mean"), n=("abs_rho", "count"))
    .reindex(["A", "B", "C", "D", "F"])
    .reset_index()
)

# ── Figure layout ─────────────────────────────────────────────────────────────

fig, (ax_l, ax_r) = plt.subplots(
    1, 2,
    figsize=(10.5, 5.0),
    gridspec_kw={"width_ratios": [2.6, 1], "wspace": 0.08},
)
fig.patch.set_facecolor("white")

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT — lollipop chart
# ═══════════════════════════════════════════════════════════════════════════════

n = len(sig)
y_pos = np.arange(n)[::-1]  # top feature at y = n-1

for i, (_, row) in enumerate(sig.iterrows()):
    y = y_pos[i]
    c = COLORS.get(row["group"], "#AAAAAA")

    # horizontal stem
    ax_l.plot([0, row["abs_rho"]], [y, y], color=c, lw=1.6, alpha=0.7, solid_capstyle="round")

    # dot
    ax_l.scatter(row["abs_rho"], y, color=c, s=52, zorder=4, linewidths=0)

    # value + sign annotation
    ax_l.text(
        row["abs_rho"] + 0.0018, y,
        f"{row['sign']}{row['abs_rho']:.3f}",
        va="center", ha="left", fontsize=7.5, color="#444444",
    )

# y-axis labels
ax_l.set_yticks(y_pos)
ax_l.set_yticklabels(sig["label"].tolist(), fontsize=8.5)

# reference lines
for xv in [0.05, 0.10, 0.15]:
    ax_l.axvline(xv, color="#E0E0E0", lw=0.9, linestyle="--", zorder=0)

# group separator lines
current_y = n - 0.5
for g in ["A", "B", "C", "D", "F"]:
    mask = sig["group"] == g
    if not mask.any():
        continue
    # find the lowest y position for this group in sig
    last_idx = mask[mask].index[-1]
    y_last = y_pos[last_idx]
    separator_y = y_last - 0.5
    if separator_y > -0.5:
        ax_l.axhline(separator_y, color="#DDDDDD", lw=0.7, linestyle="-", zorder=0)

ax_l.set_xlim(0, sig["abs_rho"].max() * 1.28)
ax_l.set_ylim(-0.6, n - 0.4)
ax_l.set_xlabel(
    r"$|\rho_S|$ — correlación de Spearman con etiqueta de evento",
    fontsize=9.5,
)
ax_l.set_title(
    f"Features significativas (p < 0.05, n = {n} de 31)",
    fontsize=10, fontweight="bold", pad=6,
)
ax_l.spines["top"].set_visible(False)
ax_l.spines["right"].set_visible(False)
ax_l.grid(axis="x", alpha=0.15, linestyle=":")

# Group legend inside left panel
leg_patches = [
    mpatches.Patch(color=COLORS[g], label=lbl)
    for g, lbl in [
        ("A", "Grupo A — técnicos"),
        ("B", "Grupo B — topológico"),
        ("C", "Grupo C — informacional"),
        ("D", "Grupo D — QNA"),
        ("F", "Grupo F — recurrencia"),
    ]
]
ax_l.legend(
    handles=leg_patches,
    loc="lower right",
    fontsize=7.5,
    framealpha=0.92,
    edgecolor="#CCCCCC",
    handlelength=1.2,
)

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT — group summary
# ═══════════════════════════════════════════════════════════════════════════════

grp_order = ["F", "D", "C", "B", "A"]  # top at top (F has highest features)
grp_df = grp_summary.set_index("group").reindex(grp_order).reset_index()

bar_colors = [COLORS[g] for g in grp_df["group"]]
y_grp = np.arange(len(grp_df))

ax_r.barh(
    y_grp,
    grp_df["mean_abs"],
    color=bar_colors,
    alpha=0.88,
    height=0.55,
    edgecolor="white",
)

# y labels
ax_r.set_yticks(y_grp)
ax_r.set_yticklabels(
    [GROUP_LABELS[g] for g in grp_df["group"]],
    fontsize=8,
)

# value labels
for i, (_, row) in enumerate(grp_df.iterrows()):
    ax_r.text(
        row["mean_abs"] + 0.0012, i,
        f"{row['mean_abs']:.3f}\n(n={int(row['n'])})",
        va="center", ha="left", fontsize=7.5, color="#444444",
    )

ax_r.set_xlim(0, grp_df["mean_abs"].max() * 1.55)
ax_r.set_xlabel(r"$|\rho_S|$ promedio del grupo", fontsize=9)
ax_r.set_title("Por grupo", fontsize=10, fontweight="bold", pad=6)
ax_r.spines["top"].set_visible(False)
ax_r.spines["right"].set_visible(False)
ax_r.spines["left"].set_visible(False)
ax_r.grid(axis="x", alpha=0.18, linestyle=":")

fig.suptitle(
    "Relevancia predictiva de las características (Spearman) — conjunto de entrenamiento",
    fontsize=11, fontweight="bold", y=1.01,
)

out = ROOT / "results" / "fig_spearman_compact.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"OK: {out}")

"""
run_tau_sensitivity.py
Figura de sensibilidad de AUC (clasificacion) y MSE (regresion S=5) respecto a tau.

Usa exactamente los mismos splits, S_opt y arquitectura que Phase 4.

Output: results/fig_tau_sensitivity.png

Usage:
    python run_tau_sensitivity.py
"""

from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.qrc import QRCReservoir
from models.ngrc import train_ngrc, predict_ngrc
from validation.ngrc_checks import _auc_score

RESULTS = ROOT / "results"

# ── Parametros (mismos que Phase 4) ──────────────────────────────────────────

S_OPT   = ["det_qews", "dqews_5", "tt_qews", "rsi_14", "qews"]  # phase4_summary
N1      = 5     # qubits de entrada = |S_opt|
N2      = 3     # qubits ocultos
K       = 3     # pasos de historia
S_STEP  = 1
DELTA   = 1e-4  # regularizacion ridge (misma que phase4)
SEED    = 42

TAU_GRID = [0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
TAU_CHOSEN = 0.3   # valor elegido en phase4

# ── Cargar datos ──────────────────────────────────────────────────────────────

feat = pd.read_parquet(RESULTS / "features_all_norm.parquet")
sig  = pd.read_parquet(RESULTS / "signals.parquet")
mask = pd.read_parquet(RESULTS / "features_valid_mask.parquet")

valid_dates = mask.index[mask["valid"]]
X_all  = feat.loc[valid_dates, S_OPT]
y_cls  = (sig.loc[valid_dates, "label"] != 0).astype(int)

# Retorno forward S=5 para regresion (target: log-retorno del indice t+5)
close   = pd.read_parquet(ROOT / "data" / "ndx100_close.parquet")
qqq     = np.log(close["QQQ"]).diff()          # log-retorno diario
ret_s5  = qqq.rolling(5).sum().shift(-5)       # retorno acumulado en [t+1, t+5]
y_reg   = ret_s5.reindex(valid_dates)

# Splits temporales (identicos a phase3: 70/15/15)
n = len(valid_dates)
train_end = valid_dates[int(n * 0.70)]
val_end   = valid_dates[int(n * 0.85)]

tr = valid_dates <= train_end
va = (valid_dates > train_end) & (valid_dates <= val_end)

X_tr, X_va = X_all.loc[tr].values, X_all.loc[va].values
y_cls_tr, y_cls_va = y_cls.loc[tr].values, y_cls.loc[va].values
y_reg_tr, y_reg_va = y_reg.loc[tr].values, y_reg.loc[va].values

print(f"Split: train={tr.sum()}  val={va.sum()}")
print(f"Event rate  train={y_cls_tr.mean():.1%}  val={y_cls_va.mean():.1%}")
print(f"S_opt features: {S_OPT}")
print(f"Tau grid: {TAU_GRID}\n")

# ── Bucle de sensibilidad ─────────────────────────────────────────────────────

auc_vals: list[float] = []
mse_vals: list[float] = []

for tau in TAU_GRID:
    print(f"tau={tau:.1f} ...", end=" ", flush=True)

    qrc = QRCReservoir(n1=N1, n2=N2, tau=tau, seed=SEED, n_total=N1 + N2)

    R_tr, idx_tr = qrc.transform(X_tr, k=K, s=S_STEP)
    R_va, idx_va = qrc.transform(X_va, k=K, s=S_STEP)

    if len(R_tr) == 0 or len(R_va) == 0:
        print("skip (sin datos)")
        auc_vals.append(float("nan"))
        mse_vals.append(float("nan"))
        continue

    # -- Clasificacion (AUC) --
    y_c_tr = y_cls_tr[idx_tr]
    y_c_va = y_cls_va[idx_va]
    vtr_c  = ~np.isnan(y_c_tr.astype(float))
    vva_c  = ~np.isnan(y_c_va.astype(float))

    W_cls  = train_ngrc(R_tr[vtr_c], y_c_tr[vtr_c].astype(float), alpha=DELTA)
    sc_va  = predict_ngrc(R_va[vva_c], W_cls)
    auc    = _auc_score(sc_va, y_c_va[vva_c])
    auc_vals.append(float(auc))

    # -- Regresion S=5 (MSE) --
    y_r_tr = y_reg_tr[idx_tr]
    y_r_va = y_reg_va[idx_va]
    vtr_r  = ~np.isnan(y_r_tr)
    vva_r  = ~np.isnan(y_r_va)
    mse    = float("nan")
    if vtr_r.sum() >= 10 and vva_r.sum() >= 3:
        W_reg  = train_ngrc(R_tr[vtr_r], y_r_tr[vtr_r], alpha=DELTA)
        pr_va  = predict_ngrc(R_va[vva_r], W_reg)
        mse    = float(np.mean((y_r_va[vva_r] - pr_va) ** 2))
    mse_vals.append(mse)

    print(f"AUC={auc:.4f}  MSE={mse:.6f}")

# ── Figura ────────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
fig.patch.set_facecolor("white")

C_LINE  = "#2E4057"
C_DOT   = "#ED7D31"
C_MARK  = "#C0392B"
C_BEST  = "#27AE60"

tau_arr  = np.array(TAU_GRID)
auc_arr  = np.array(auc_vals)
mse_arr  = np.array(mse_vals)

# -- Panel izquierdo: AUC vs tau --
ax1.plot(tau_arr, auc_arr, color=C_LINE, lw=2.0, marker="o",
         markersize=7, markerfacecolor=C_DOT, markeredgecolor="white",
         markeredgewidth=1.5, zorder=3)

# Best AUC
best_auc_idx = int(np.nanargmax(auc_arr))
ax1.scatter(tau_arr[best_auc_idx], auc_arr[best_auc_idx],
            s=120, color=C_BEST, zorder=5,
            label=f"Mejor AUC  (tau={tau_arr[best_auc_idx]:.1f}, AUC={auc_arr[best_auc_idx]:.4f})")

# tau chosen marker
idx_chosen = TAU_GRID.index(TAU_CHOSEN)
ax1.axvline(TAU_CHOSEN, color=C_MARK, lw=1.5, linestyle="--", zorder=2,
            label=f"tau elegida ({TAU_CHOSEN})")
ax1.annotate(
    f"tau={TAU_CHOSEN}\nAUC={auc_arr[idx_chosen]:.4f}",
    xy=(TAU_CHOSEN, auc_arr[idx_chosen]),
    xytext=(TAU_CHOSEN + 0.3, auc_arr[idx_chosen] - 0.025),
    fontsize=8.5, color=C_MARK,
    arrowprops=dict(arrowstyle="->", color=C_MARK, lw=1.2),
)

ax1.axhline(0.5, color="#BBBBBB", lw=0.9, linestyle=":", zorder=0)
ax1.text(TAU_GRID[-1], 0.503, "azar", fontsize=7.5, color="#AAAAAA", ha="right")

ax1.set_xscale("log")
ax1.set_xlabel("tau (escala log)", fontsize=10.5)
ax1.set_ylabel("AUC-ROC (validacion)", fontsize=10.5)
ax1.set_title("Sensibilidad de AUC a tau\n(tarea de clasificacion)", fontsize=10.5, fontweight="bold")
ax1.legend(fontsize=8, framealpha=0.9, loc="lower right")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", alpha=0.20, linestyle=":")

# -- Panel derecho: MSE vs tau --
valid_mse = ~np.isnan(mse_arr)
ax2.plot(tau_arr[valid_mse], mse_arr[valid_mse], color=C_LINE, lw=2.0,
         marker="o", markersize=7, markerfacecolor="#4472C4",
         markeredgecolor="white", markeredgewidth=1.5, zorder=3)

if valid_mse.sum() > 0:
    best_mse_idx = int(np.nanargmin(mse_arr))
    ax2.scatter(tau_arr[best_mse_idx], mse_arr[best_mse_idx],
                s=120, color=C_BEST, zorder=5,
                label=f"Mejor MSE  (tau={tau_arr[best_mse_idx]:.1f})")

ax2.axvline(TAU_CHOSEN, color=C_MARK, lw=1.5, linestyle="--", zorder=2,
            label=f"tau elegida ({TAU_CHOSEN})")

idx_chosen_mse = np.where(valid_mse)[0]
chosen_in_valid = np.where(tau_arr[valid_mse] == TAU_CHOSEN)[0]
if len(chosen_in_valid):
    ax2.annotate(
        f"tau={TAU_CHOSEN}\nMSE={mse_arr[idx_chosen]:.6f}",
        xy=(TAU_CHOSEN, mse_arr[idx_chosen]),
        xytext=(TAU_CHOSEN + 0.3, mse_arr[idx_chosen] * 1.05),
        fontsize=8.5, color=C_MARK,
        arrowprops=dict(arrowstyle="->", color=C_MARK, lw=1.2),
    )

ax2.set_xscale("log")
ax2.set_xlabel("tau (escala log)", fontsize=10.5)
ax2.set_ylabel("MSE validacion (regresion S=5)", fontsize=10.5)
ax2.set_title("Sensibilidad de MSE a tau\n(criterio de seleccion original)", fontsize=10.5, fontweight="bold")
ax2.legend(fontsize=8, framealpha=0.9, loc="upper left")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="y", alpha=0.20, linestyle=":")

fig.suptitle(
    "Sensibilidad del QRC al parametro de evolucion tau -- validacion",
    fontsize=11.5, fontweight="bold", y=1.02,
)

fig.tight_layout()
out = RESULTS / "fig_tau_sensitivity.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nFigura guardada: {out}")

# -- Resumen texto --
print("\n" + "=" * 50)
print(f"  {'tau':>6}  {'AUC val':>9}  {'MSE val':>12}")
print("=" * 50)
for tau, auc, mse in zip(TAU_GRID, auc_vals, mse_vals):
    mark = " <-- elegida" if tau == TAU_CHOSEN else ""
    auc_s = f"{auc:.4f}" if not np.isnan(auc) else "   nan"
    mse_s = f"{mse:.8f}" if not np.isnan(mse) else "         nan"
    print(f"  {tau:>6.1f}  {auc_s:>9}  {mse_s:>12}{mark}")
print("=" * 50)

best_tau_auc = TAU_GRID[int(np.nanargmax(auc_vals))]
best_tau_mse = TAU_GRID[int(np.nanargmin([m if not np.isnan(m) else 1e9 for m in mse_vals]))]
print(f"\nMejor tau por AUC : {best_tau_auc}")
print(f"Mejor tau por MSE : {best_tau_mse}")
if best_tau_auc == TAU_CHOSEN:
    print("=> tau=0.3 es optimo en AUC: criterio MSE y AUC coinciden.")
else:
    print(f"=> tau=0.3 NO es optimo en AUC (mejor: {best_tau_auc}). Ver diferencia.")
    diff = auc_vals[TAU_GRID.index(TAU_CHOSEN)] - auc_vals[TAU_GRID.index(best_tau_auc)]
    print(f"   Diferencia AUC: {diff:.4f}")

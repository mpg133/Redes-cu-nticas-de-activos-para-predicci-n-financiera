"""
run_ml_baselines.py
Baselines no-reservorio sobre las mismas features y splits que Phase 3/4.

Modelos:
    - Logistic Regression (lineal, regularizado)
    - Random Forest
    - Gradient Boosting (XGBoost si disponible, sklearn GBM si no)

Outputs:
    results/ml_baselines_summary.json   — métricas AUC / F1 / lead time
    results/fig_ml_baselines.png        — comparativa con NG-RC y QRC

Misma metodología que Phase 3:
    - Split temporal 70/15/15 sobre fechas válidas
    - Umbral calibrado en val (max F1), aplicado a test
    - class_weight='balanced' en todos los modelos
    - Sin look-ahead: train solo usa datos anteriores a val_end

Usage:
    python run_ml_baselines.py
"""

from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

# ── Load data ─────────────────────────────────────────────────────────────────

feat = pd.read_parquet(RESULTS / "features_all_norm.parquet")
sig  = pd.read_parquet(RESULTS / "signals.parquet")
mask = pd.read_parquet(RESULTS / "features_valid_mask.parquet")

valid_dates = mask.index[mask["valid"]]
X = feat.loc[valid_dates].copy()
y = (sig.loc[valid_dates, "label"] != 0).astype(int)  # binary: event próximo

n = len(valid_dates)
train_end = valid_dates[int(n * 0.70)]
val_end   = valid_dates[int(n * 0.85)]

tr = valid_dates <= train_end
va = (valid_dates > train_end) & (valid_dates <= val_end)
te = valid_dates > val_end

X_tr, y_tr = X.loc[tr].values, y.loc[tr].values
X_va, y_va = X.loc[va].values, y.loc[va].values
X_te, y_te = X.loc[te].values, y.loc[te].values

print(f"Split: train={tr.sum()} val={va.sum()} test={te.sum()} días")
print(f"Event rate — train: {y_tr.mean():.1%}  val: {y_va.mean():.1%}  test: {y_te.mean():.1%}")

# Logistic Regression needs rescaling (features ya normalizadas, pero por si acaso)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_va_s = scaler.transform(X_va)
X_te_s = scaler.transform(X_te)

# ── Helpers ───────────────────────────────────────────────────────────────────

def best_threshold_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Umbral que maximiza F1 sobre el conjunto dado."""
    prec, rec, thresholds = precision_recall_curve(y_true, scores)
    f1s = np.where((prec + rec) == 0, 0, 2 * prec * rec / (prec + rec))
    return float(thresholds[np.argmax(f1s[:-1])]) if len(thresholds) else 0.5


def evaluate(
    name: str,
    model,
    X_tr_fit, X_va_fit, X_te_fit,
    y_tr_fit, y_va_fit, y_te_fit,
) -> dict:
    model.fit(X_tr_fit, y_tr_fit)

    prob_va = model.predict_proba(X_va_fit)[:, 1]
    prob_te = model.predict_proba(X_te_fit)[:, 1]

    auc_val  = roc_auc_score(y_va_fit, prob_va)
    auc_test = roc_auc_score(y_te_fit, prob_te)

    theta    = best_threshold_f1(y_va_fit, prob_va)
    f1_val   = f1_score(y_va_fit, (prob_va >= theta).astype(int), zero_division=0)
    f1_test  = f1_score(y_te_fit, (prob_te >= theta).astype(int), zero_division=0)

    print(f"  {name:<28}  AUC val={auc_val:.3f}  AUC test={auc_test:.3f}  "
          f"F1 test={f1_test:.3f}  theta={theta:.3f}")

    return {
        "auc_val":  round(auc_val,  4),
        "auc_test": round(auc_test, 4),
        "f1_val":   round(f1_val,   4),
        "f1_test":  round(f1_test,  4),
        "theta":    round(theta,    4),
    }


# ── Models ────────────────────────────────────────────────────────────────────

print("\n-- ML baselines (" + ("XGBoost disponible" if HAS_XGB else "sin XGBoost, usando GBM sklearn") + ") --")

results: dict[str, dict] = {}

# Logistic Regression
results["Logistic Regression"] = evaluate(
    "Logistic Regression",
    LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42),
    X_tr_s, X_va_s, X_te_s, y_tr, y_va, y_te,
)

# Random Forest
results["Random Forest"] = evaluate(
    "Random Forest",
    RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ),
    X_tr, X_va, X_te, y_tr, y_va, y_te,
)

# Gradient Boosting / XGBoost
pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

if HAS_XGB:
    results["XGBoost"] = evaluate(
        "XGBoost",
        XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss", verbosity=0, random_state=42,
        ),
        X_tr, X_va, X_te, y_tr, y_va, y_te,
    )
else:
    results["Gradient Boosting"] = evaluate(
        "Gradient Boosting",
        HistGradientBoostingClassifier(
            max_iter=300, max_depth=4, learning_rate=0.05,
            class_weight="balanced", random_state=42,
        ),
        X_tr, X_va, X_te, y_tr, y_va, y_te,
    )

# ── Load existing reservoir results ──────────────────────────────────────────

with open(RESULTS / "phase3_summary.json") as f:
    p3 = json.load(f)
with open(RESULTS / "phase4_summary.json") as f:
    p4 = json.load(f)

reservoir_results = {
    "NG-RC": {
        "auc_val":  round(p4["classification"]["ngrc_auc_val"],  4),
        "auc_test": round(p4["classification"]["ngrc_auc_test"], 4),
        "f1_val":   round(p3["classification"]["val_f1"],        4),
        "f1_test":  round(p3["classification"]["test_f1"],       4),
    },
    "QRC": {
        "auc_val":  round(p4["classification"]["qrc_auc_val"],  4),
        "auc_test": round(p4["classification"]["qrc_auc_test"], 4),
        "f1_val":   None,
        "f1_test":  None,
    },
}

# ── Save JSON ─────────────────────────────────────────────────────────────────

summary = {
    "ml_baselines": results,
    "reservoir_reference": reservoir_results,
    "data": {
        "n_train": int(tr.sum()),
        "n_val":   int(va.sum()),
        "n_test":  int(te.sum()),
        "event_rate_train": round(float(y_tr.mean()), 4),
        "n_features": X.shape[1],
    },
}

out_json = RESULTS / "ml_baselines_summary.json"
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nJSON guardado: {out_json}")

# ── Comparison figure ─────────────────────────────────────────────────────────

PALETTE = {
    "Logistic Regression": "#4472C4",
    "Random Forest":       "#70AD47",
    "Gradient Boosting":   "#ED7D31",
    "XGBoost":             "#ED7D31",
    "NG-RC":               "#C0392B",
    "QRC":                 "#8E44AD",
}

all_models = list(results.keys()) + ["NG-RC", "QRC"]
auc_val_vals  = [results[m]["auc_val"]  for m in results] + \
                [reservoir_results["NG-RC"]["auc_val"],  reservoir_results["QRC"]["auc_val"]]
auc_test_vals = [results[m]["auc_test"] for m in results] + \
                [reservoir_results["NG-RC"]["auc_test"], reservoir_results["QRC"]["auc_test"]]

x = np.arange(len(all_models))
w = 0.36

fig, ax = plt.subplots(figsize=(9, 4.5))
fig.patch.set_facecolor("white")

bars_val  = ax.bar(x - w/2, auc_val_vals,  w, label="Validación", alpha=0.65,
                   color=[PALETTE.get(m, "#AAAAAA") for m in all_models],
                   edgecolor="white")
bars_test = ax.bar(x + w/2, auc_test_vals, w, label="Test",       alpha=0.95,
                   color=[PALETTE.get(m, "#AAAAAA") for m in all_models],
                   edgecolor="white")

# value labels
for bar, v in zip(bars_val,  auc_val_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="#555555")
for bar, v in zip(bars_test, auc_test_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222")

# reference line: random classifier
ax.axhline(0.5, color="#BBBBBB", lw=1.0, linestyle="--", zorder=0)
ax.text(len(all_models) - 0.4, 0.505, "azar (AUC=0.5)", fontsize=7.5, color="#999999")

# vertical separator between ML and reservoir
ax.axvline(len(results) - 0.5, color="#DDDDDD", lw=1.2, linestyle=":", zorder=0)
ax.text(len(results) - 0.5, ax.get_ylim()[1] if ax.get_ylim()[1] > 0.85 else 0.85,
        "Reservorio >>", fontsize=7.5, color="#999999", ha="center", va="bottom")

ax.set_xticks(x)
ax.set_xticklabels(all_models, fontsize=9.5)
ax.set_ylabel("AUC-ROC", fontsize=10)
ax.set_ylim(0.40, max(auc_test_vals) * 1.12)
ax.set_title(
    "Comparativa de modelos — AUC-ROC en clasificación de eventos QEWS",
    fontsize=11, fontweight="bold", pad=8,
)
ax.legend(fontsize=9, framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.20, linestyle=":")

fig.tight_layout()
out_fig = RESULTS / "fig_ml_baselines.png"
fig.savefig(out_fig, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Figura guardada: {out_fig}")

# ── Console summary ───────────────────────────────────────────────────────────

print("\n" + "=" * 62)
print(f"  {'Modelo':<28}  {'AUC val':>8}  {'AUC test':>8}  {'F1 test':>8}")
print("=" * 62)
for name, r in results.items():
    print(f"  {name:<28}  {r['auc_val']:>8.3f}  {r['auc_test']:>8.3f}  {r['f1_test']:>8.3f}")
print("-" * 62)
for name, r in reservoir_results.items():
    f1_str = f"{r['f1_test']:>8.3f}" if r["f1_test"] is not None else "       -"
    print(f"  {name:<28}  {r['auc_val']:>8.3f}  {r['auc_test']:>8.3f}  {f1_str}")
print("=" * 62)

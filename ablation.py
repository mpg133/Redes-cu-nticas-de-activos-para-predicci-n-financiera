"""ablation.py — Ablation study: QNA vs Classical features.

Compara NG-RC y QRC sobre cuatro configuraciones de features:
  classical : Grupos A+B+C (16 features) — baseline clásico
  qna       : Grupo D     (7 features)  — señales QNA puras
  qna_plus  : Grupos D+F  (15 features) — QNA + amplificación RQA
  full      : A+B+C+D+F   (31 features) — sistema completo

Tests estadísticos:
  Bootstrap CI (1000 muestras) sobre AUC_test de cada config.
  Paired permutation test (1000 permutaciones) para p-values entre pares.

Uso:
  python ablation.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ── Rutas y constantes ────────────────────────────────────────────────────────

ROOT         = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import K_STEPS, S_STEP, ALPHAS, RESULTS_DIR          # noqa: E402
from models.ngrc import build_observation_matrix, train_ngrc_weighted, predict_ngrc
from models.qrc import QRCReservoir
from validation.ngrc_classification import build_classification_targets, calibrate_threshold

CACHE_PATH     = ROOT / "results" / "cache_phases_03.pkl"
OUT_JSON       = ROOT / "results" / "ablation_summary.json"
OUT_PNG        = ROOT / "results" / "ablation_auc_comparison.png"
OUT_TEX        = ROOT / "results" / "ablation_latex_table.tex"

N_BOOTSTRAP    = 1000
N_PERM         = 1000
QRC_TAU        = 0.3
QRC_N1         = 5
QRC_N_TOTAL    = 8
RNG_SEED       = 42
QRC_C_GRID     = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]  # logistic C (inverso de α)

# ── Definición de grupos y configs ────────────────────────────────────────────

GROUPS: dict[str, list[str]] = {
    "A": ["r_1", "r_5", "r_21", "vol_5", "vol_21", "vol_63", "rsi_14", "macd", "vol_rel"],
    "B": ["corr_density", "lambda1_corr", "clust_coef", "mean_corr"],
    "C": ["s_struct", "ds_struct_5", "n_communities"],
    "D": ["eri", "qews", "dqews_5", "dqews_10", "rho_lambda_1", "rho_lambda_2", "rho_lambda_3"],
    "F": ["rr_ret", "det_ret", "lam_ret", "tt_ret", "rr_qews", "det_qews", "lam_qews", "tt_qews"],
}

CONFIGS: dict[str, list[str]] = {
    "classical": GROUPS["A"] + GROUPS["B"] + GROUPS["C"],
    "qna":       GROUPS["D"],
    "qna_plus":  GROUPS["D"] + GROUPS["F"],
    "full":      GROUPS["A"] + GROUPS["B"] + GROUPS["C"] + GROUPS["D"] + GROUPS["F"],
}

# ── Utilidades estadísticas ───────────────────────────────────────────────────

def _bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Intervalo de confianza 95% para AUC por bootstrap con reemplazo."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    n = len(y_true)
    aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, ys = y_true[idx], scores[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        aucs.append(float(roc_auc_score(yt, ys)))
    if not aucs:
        return float("nan"), float("nan")
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def _paired_permutation_p(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_perm: int = N_PERM,
    rng: np.random.Generator | None = None,
) -> float:
    """p-value del paired permutation test: H0 = intercambiabilidad de scores.

    Para cada permutación, se hace flip aleatorio (Bernoulli p=0.5) por muestra
    de qué predicción pertenece a qué modelo — correcto porque ambos modelos
    ven el mismo conjunto de test.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    obs_delta = roc_auc_score(y_true, scores_a) - roc_auc_score(y_true, scores_b)
    n = len(y_true)
    count = 0
    for _ in range(n_perm):
        flip     = rng.integers(0, 2, size=n).astype(bool)
        perm_a   = np.where(flip, scores_b, scores_a)
        perm_b   = np.where(flip, scores_a, scores_b)
        perm_d   = roc_auc_score(y_true, perm_a) - roc_auc_score(y_true, perm_b)
        if abs(perm_d) >= abs(obs_delta):
            count += 1
    return count / n_perm


def _select_alpha_auc(
    O_tr: np.ndarray,
    y_tr: np.ndarray,
    O_va: np.ndarray,
    y_va: np.ndarray,
    alphas: list[float] = ALPHAS,
) -> float:
    """Selección de α por AUC en validación (clasificación ponderada)."""
    best_alpha, best_auc = alphas[0], -1.0
    for a in alphas:
        W   = train_ngrc_weighted(O_tr, y_tr, alpha=a)
        sc  = predict_ngrc(O_va, W)
        if y_va.sum() == 0:
            continue
        auc = float(roc_auc_score(y_va, sc))
        if auc > best_auc:
            best_auc, best_alpha = auc, a
    return best_alpha


# ── NG-RC por config ──────────────────────────────────────────────────────────

def _run_ngrc_config(
    cfg_name: str,
    cols: list[str],
    X_norm: pd.DataFrame,
    y_cls_full: pd.Series,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    valid_mask: pd.Series,
) -> dict:
    print(f"\n[ablation/ngrc] {cfg_name}  ({len(cols)} features)…")

    # Filtrar columnas disponibles
    cols_ok = [c for c in cols if c in X_norm.columns]
    if len(cols_ok) < len(cols):
        missing = set(cols) - set(cols_ok)
        print(f"  WARN: columnas no encontradas → {missing}")
    if not cols_ok:
        return {"error": "no columns available"}

    # Observation matrix con el subset de features
    O_full, dates_O = build_observation_matrix(
        X_norm, k=K_STEPS, s=S_STEP, feature_cols=cols_ok
    )

    # Splits por fecha
    tr_mask = dates_O <= train_end
    va_mask = (dates_O > train_end) & (dates_O <= val_end)
    te_mask = dates_O > val_end

    O_tr, O_va, O_te = O_full[tr_mask], O_full[va_mask], O_full[te_mask]
    d_tr, d_va, d_te = dates_O[tr_mask], dates_O[va_mask], dates_O[te_mask]

    # Targets alineados a las fechas de la observation matrix
    y_tr = y_cls_full.reindex(d_tr).fillna(0).astype(int).to_numpy()
    y_va = y_cls_full.reindex(d_va).fillna(0).astype(int).to_numpy()
    y_te = y_cls_full.reindex(d_te).fillna(0).astype(int).to_numpy()

    print(f"  Train={len(O_tr)} Val={len(O_va)} Test={len(O_te)}"
          f"  pos_test={y_te.sum()}")

    if y_va.sum() == 0 or y_te.sum() == 0:
        return {"error": "no positive events in val or test"}

    # Selección de α por AUC en val, entrenamiento sobre train
    best_alpha = _select_alpha_auc(O_tr, y_tr, O_va, y_va)
    W = train_ngrc_weighted(O_tr, y_tr, alpha=best_alpha)

    scores_va = predict_ngrc(O_va, W)
    scores_te = predict_ngrc(O_te, W)

    auc_val  = float(roc_auc_score(y_va, scores_va))
    auc_test = float(roc_auc_score(y_te, scores_te))
    ci_lo, ci_hi = _bootstrap_auc_ci(y_te, scores_te)

    print(f"  α={best_alpha:.0e}  AUC_val={auc_val:.4f}  "
          f"AUC_test={auc_test:.4f}  CI=[{ci_lo:.3f},{ci_hi:.3f}]")

    return {
        "auc_val":    auc_val,
        "auc_test":   auc_test,
        "ci_lo":      ci_lo,
        "ci_hi":      ci_hi,
        "alpha":      best_alpha,
        "n_features": len(cols_ok),
        "scores_te":  scores_te.tolist(),
        "y_te":       y_te.tolist(),
    }


# ── QRC por config ────────────────────────────────────────────────────────────

def _run_qrc_config(
    cfg_name: str,
    cols: list[str],
    X_norm: pd.DataFrame,
    y_cls_full: pd.Series,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    spearman_df: pd.DataFrame,
) -> dict:
    # Seleccionar top-QRC_N1 features del grupo por |Spearman| calculado en train
    cols_ok = [c for c in cols if c in X_norm.columns]
    if not cols_ok:
        return {"error": "no columns available"}

    ranked = (
        spearman_df[spearman_df["feature"].isin(cols_ok)]
        .sort_values("abs_rho", ascending=False)
        .head(QRC_N1)["feature"]
        .tolist()
    )
    if not ranked:
        return {"error": "no ranked features available"}

    selected_str = ", ".join(ranked)
    print(f"\n[ablation/qrc]  {cfg_name}  top-{QRC_N1} → [{selected_str}]")

    X_sub     = X_norm[ranked]
    all_dates = X_sub.index

    # Reservoir QRC directo sobre las features seleccionadas (sin PCA)
    qrc = QRCReservoir(n1=QRC_N1, tau=QRC_TAU, seed=RNG_SEED, n_total=QRC_N_TOTAL)
    R_matrix, valid_idx = qrc.transform(X_sub.to_numpy(dtype=float), k=K_STEPS, s=S_STEP)

    if len(R_matrix) == 0:
        return {"error": "empty reservoir output"}

    dates_R = all_dates[valid_idx]

    # Splits por fecha
    tr_mask = dates_R <= train_end
    va_mask = (dates_R > train_end) & (dates_R <= val_end)
    te_mask = dates_R > val_end

    R_tr, R_va, R_te = R_matrix[tr_mask], R_matrix[va_mask], R_matrix[te_mask]
    d_tr, d_va, d_te = dates_R[tr_mask], dates_R[va_mask], dates_R[te_mask]

    y_tr = y_cls_full.reindex(d_tr).fillna(0).astype(int).to_numpy()
    y_va = y_cls_full.reindex(d_va).fillna(0).astype(int).to_numpy()
    y_te = y_cls_full.reindex(d_te).fillna(0).astype(int).to_numpy()

    print(f"  Train={len(R_tr)} Val={len(R_va)} Test={len(R_te)}"
          f"  pos_test={y_te.sum()}"
          f"  dim_reservoir={R_matrix.shape[1]}")

    if y_va.sum() == 0 or y_te.sum() == 0:
        return {"error": "no positive events in val or test"}

    # Selección de C por AUC en val — LogisticRegression con class_weight='balanced'
    best_C, best_auc_va = QRC_C_GRID[0], -1.0
    for C in QRC_C_GRID:
        clf = LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000,
            solver="lbfgs", random_state=RNG_SEED,
        )
        clf.fit(R_tr, y_tr)
        sc_va = clf.predict_proba(R_va)[:, 1]
        if y_va.sum() == 0:
            continue
        auc_va = float(roc_auc_score(y_va, sc_va))
        if auc_va > best_auc_va:
            best_auc_va, best_C = auc_va, C

    clf_final = LogisticRegression(
        C=best_C, class_weight="balanced", max_iter=2000,
        solver="lbfgs", random_state=RNG_SEED,
    )
    clf_final.fit(R_tr, y_tr)

    scores_va = clf_final.predict_proba(R_va)[:, 1]
    scores_te = clf_final.predict_proba(R_te)[:, 1]

    auc_val  = float(roc_auc_score(y_va, scores_va))
    auc_test = float(roc_auc_score(y_te, scores_te))
    ci_lo, ci_hi = _bootstrap_auc_ci(y_te, scores_te)

    print(f"  C={best_C:.3g}  AUC_val={auc_val:.4f}  "
          f"AUC_test={auc_test:.4f}  CI=[{ci_lo:.3f},{ci_hi:.3f}]")

    return {
        "auc_val":       auc_val,
        "auc_test":      auc_test,
        "ci_lo":         ci_lo,
        "ci_hi":         ci_hi,
        "C":             best_C,
        "n_features":    QRC_N1,
        "selected_cols": ranked,
        "dim_reservoir": int(R_matrix.shape[1]),
        "scores_te":     scores_te.tolist(),
        "y_te":          y_te.tolist(),
    }


# ── Tests estadísticos entre pares ────────────────────────────────────────────

PAIRS = [
    ("qna",      "classical", "QNA captura algo que clásico no tiene"),
    ("qna_plus", "qna",       "RQA amplifica la señal cuántica"),
    ("qna_plus", "classical", "QNA+RQA > clásico puro"),
    ("full",     "classical", "Sistema completo > baseline"),
]


def _run_perm_tests(results: dict, model: str) -> list[dict]:
    rng = np.random.default_rng(RNG_SEED)
    tests = []
    for cfg_a, cfg_b, hypothesis in PAIRS:
        r_a = results[model].get(cfg_a, {})
        r_b = results[model].get(cfg_b, {})
        if "scores_te" not in r_a or "scores_te" not in r_b:
            tests.append({"pair": f"{cfg_a}_vs_{cfg_b}", "p_value": None,
                           "delta_auc": None, "hypothesis": hypothesis})
            continue

        y_te = np.array(r_a["y_te"])
        sc_a = np.array(r_a["scores_te"])
        sc_b = np.array(r_b["scores_te"])

        # Alinear: ambos modelos pueden tener longitudes distintas de test
        # Intersección de fechas no disponible aquí — si longitudes difieren, skip
        if len(sc_a) != len(sc_b) or len(sc_a) != len(y_te):
            tests.append({"pair": f"{cfg_a}_vs_{cfg_b}", "p_value": None,
                           "delta_auc": None, "hypothesis": hypothesis,
                           "note": "test sets have different lengths"})
            continue

        delta = float(roc_auc_score(y_te, sc_a) - roc_auc_score(y_te, sc_b))
        p_val = _paired_permutation_p(y_te, sc_a, sc_b, rng=rng)
        sig   = "✓ p<0.05" if p_val < 0.05 else ("~ p<0.10" if p_val < 0.10 else "✗ n.s.")
        print(f"  [{model}] {cfg_a} vs {cfg_b}:  ΔAUC={delta:+.4f}  p={p_val:.3f}  {sig}")
        tests.append({
            "pair":       f"{cfg_a}_vs_{cfg_b}",
            "hypothesis": hypothesis,
            "delta_auc":  delta,
            "p_value":    p_val,
            "significant_05": p_val < 0.05,
        })
    return tests


# ── Figura comparativa ────────────────────────────────────────────────────────

def _plot_results(results: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ablation] matplotlib no disponible — figura omitida")
        return

    configs = list(CONFIGS.keys())
    models  = ["ngrc", "qrc"]
    labels  = {"ngrc": "NG-RC", "qrc": "QRC"}
    colors  = {"ngrc": "#2196F3", "qrc": "#FF5722"}
    x       = np.arange(len(configs))
    width   = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, model in enumerate(models):
        aucs  = []
        ci_lo = []
        ci_hi = []
        for cfg in configs:
            r = results[model].get(cfg, {})
            aucs.append(r.get("auc_test", float("nan")))
            ci_lo.append(r.get("ci_lo", float("nan")))
            ci_hi.append(r.get("ci_hi", float("nan")))

        aucs   = np.array(aucs)
        ci_lo  = np.array(ci_lo)
        ci_hi  = np.array(ci_hi)
        yerr   = np.array([aucs - ci_lo, ci_hi - aucs])
        offset = (i - 0.5) * width

        ax.bar(x + offset, aucs, width, label=labels[model],
               color=colors[model], alpha=0.85, zorder=3)
        ax.errorbar(x + offset, aucs, yerr=yerr, fmt="none",
                    color="black", capsize=4, linewidth=1.2, zorder=4)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Azar (AUC=0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Classical\n(A+B+C)", "QNA\n(D)", "QNA+\n(D+F)", "Full\n(A+B+C+D+F)"])
    ax.set_ylabel("AUC test")
    ax.set_title("Ablation: QNA vs Clásico — NG-RC y QRC\n"
                 "QRC: top-5 por Spearman (train) | NG-RC: grupo completo | CI 95% bootstrap")
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"[ablation] Figura guardada: {OUT_PNG}")


# ── Tabla LaTeX ───────────────────────────────────────────────────────────────

def _write_latex(results: dict) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation study: AUC en test por configuración de features y modelo. "
        r"CI 95\% por bootstrap (1000 muestras).}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Modelo & Configuración & Features & AUC test & CI 95\% \\",
        r"\midrule",
    ]
    config_labels = {
        "classical": "Clásico (A+B+C)",
        "qna":       "QNA (D)",
        "qna_plus":  "QNA+ (D+F)",
        "full":      "Full (A+B+C+D+F)",
    }
    model_labels = {"ngrc": "NG-RC", "qrc": "QRC"}

    for model in ["ngrc", "qrc"]:
        first = True
        for cfg in CONFIGS:
            r   = results[model].get(cfg, {})
            auc = r.get("auc_test", float("nan"))
            lo  = r.get("ci_lo",   float("nan"))
            hi  = r.get("ci_hi",   float("nan"))
            n   = r.get("n_features", "–")
            mod_label = model_labels[model] if first else ""
            first = False
            auc_str = f"{auc:.3f}" if not np.isnan(auc) else "–"
            ci_str  = (f"[{lo:.3f}, {hi:.3f}]"
                       if not (np.isnan(lo) or np.isnan(hi)) else "–")
            lines.append(
                f"{mod_label} & {config_labels[cfg]} & {n} & {auc_str} & {ci_str} \\\\"
            )
        lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ablation] Tabla LaTeX guardada: {OUT_TEX}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "=" * 60)
    print("  ABLATION — QNA vs Clásico")
    print("=" * 60)

    # ── Cargar caché ──────────────────────────────────────────────────────────
    print(f"\n[ablation] Cargando caché: {CACHE_PATH}")
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)

    X_norm      = cache["X_norm"]
    valid_mask  = cache["valid_mask"]
    clusters    = cache["clusters"]
    dates       = cache["dates"]
    dates_O_tr  = cache["dates_O_train"]
    dates_O_va  = cache["dates_O_val"]

    train_end = pd.Timestamp(dates_O_tr.max())
    val_end   = pd.Timestamp(dates_O_va.max())
    print(f"  Train hasta: {train_end.date()}  |  Val hasta: {val_end.date()}")

    # Targets de clasificación (misma lógica que fase 3)
    y_cls_full = build_classification_targets(clusters, dates, lead_min=8, lead_max=12)

    print(f"\n[ablation] Columnas disponibles en X_norm: {list(X_norm.columns)}")

    # Spearman calculado en train (sin data leakage) — para selección QRC
    spearman_path = ROOT / "results" / "feature_spearman.csv"
    spearman_df   = pd.read_csv(spearman_path)
    print(f"[ablation] Spearman cargado: {len(spearman_df)} features")

    # ── Resultados por modelo y config ────────────────────────────────────────
    results: dict[str, dict] = {"ngrc": {}, "qrc": {}}

    for cfg_name, cols in CONFIGS.items():
        results["ngrc"][cfg_name] = _run_ngrc_config(
            cfg_name, cols, X_norm, y_cls_full,
            train_end, val_end, valid_mask,
        )

    for cfg_name, cols in CONFIGS.items():
        results["qrc"][cfg_name] = _run_qrc_config(
            cfg_name, cols, X_norm, y_cls_full,
            train_end, val_end, spearman_df,
        )

    # ── Tests estadísticos ────────────────────────────────────────────────────
    print("\n── Permutation tests ─────────────────────────────────────────────────")
    perm_results: dict[str, list] = {}
    for model in ["ngrc", "qrc"]:
        print(f"\n  Modelo: {model.upper()}")
        perm_results[model] = _run_perm_tests(results, model)

    # ── Resumen de criterio publicable ───────────────────────────────────────
    print("\n── Criterio de publicabilidad ────────────────────────────────────────")
    for model in ["ngrc", "qrc"]:
        qna_test = results[model].get("qna", {}).get("auc_test", float("nan"))
        cls_test = results[model].get("classical", {}).get("auc_test", float("nan"))
        perm     = next((t for t in perm_results[model]
                         if t["pair"] == "qna_vs_classical"), {})
        p        = perm.get("p_value")
        direction_ok  = (not np.isnan(qna_test)) and (not np.isnan(cls_test)) and (qna_test > cls_test)
        sig_ok        = (p is not None) and (p < 0.05)
        publishable   = direction_ok and sig_ok
        status = "PUBLICABLE ✓" if publishable else "No publicable ✗"
        print(f"  [{model.upper()}] QNA_AUC={qna_test:.4f} > Classical_AUC={cls_test:.4f}? "
              f"{direction_ok}  |  p={p}  |  → {status}")

    # ── Guardar JSON (sin scores crudos) ─────────────────────────────────────
    results_clean: dict = {}
    for model in ["ngrc", "qrc"]:
        results_clean[model] = {}
        for cfg, r in results[model].items():
            r_copy = {k: v for k, v in r.items() if k not in ("scores_te", "y_te")}
            results_clean[model][cfg] = r_copy

    output = {
        "results":      results_clean,
        "perm_tests":   perm_results,
        "config": {
            "n_bootstrap": N_BOOTSTRAP,
            "n_perm":      N_PERM,
            "qrc_tau":     QRC_TAU,
            "qrc_n_total": QRC_N_TOTAL,
            "qrc_c_grid":  QRC_C_GRID,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n[ablation] Resultados guardados: {OUT_JSON}")

    _plot_results(results)
    _write_latex(results_clean)

    print("\n✓ Ablación completa.")


if __name__ == "__main__":
    main()

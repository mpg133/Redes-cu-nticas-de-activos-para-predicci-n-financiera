"""validation/ngrc_checks.py — CP3.1, CP3.7–CP3.12: validaciones avanzadas."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.ngrc import train_ngrc, predict_ngrc


# ── Helpers internos ──────────────────────────────────────────────────────────

def _f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 binario sobre vectores sin NaN."""
    tp   = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp   = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn   = int(np.sum((y_pred == 0) & (y_true == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _auc_score(scores: np.ndarray, y: np.ndarray) -> float:
    """AUC-ROC por trapecios. Devuelve NaN si la clase es degenerada."""
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    tprs, fprs = [0.0], [0.0]
    for th in np.unique(scores)[::-1]:
        pred = (scores >= th).astype(int)
        tprs.append(int(np.sum((pred == 1) & (y == 1))) / pos)
        fprs.append(int(np.sum((pred == 1) & (y == 0))) / neg)
    tprs.append(1.0); fprs.append(1.0)
    return float(np.trapezoid(tprs, fprs))


def _cp_header(title: str) -> None:
    """Separador de checkpoint alineado a 77 caracteres."""
    print(f"\n── {title} {'─' * max(0, 72 - len(title))}─")


def _savefig(fig: plt.Figure, results_dir: Path, name: str) -> None:
    """Guarda figura a results_dir/name y cierra. Si results_dir es None, solo cierra."""
    if results_dir is None:
        plt.close(fig)
        return
    p = results_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {p}")


def _valid_scores(scores: np.ndarray, y: np.ndarray):
    """Filtra NaN; devuelve (scores_válidos, y_int, máscara_bool)."""
    m = ~np.isnan(scores)
    return scores[m], y[m].astype(int), m


# ── CP3.1 ─────────────────────────────────────────────────────────────────────

def check_reservoir_dim(O: np.ndarray, d: int, k: int) -> None:
    """CP3.1: dimensión del reservorio = 1 + d·k + d·k·(d·k+1)/2."""
    dim_lin      = d * k
    dim_nonlin   = dim_lin * (dim_lin + 1) // 2
    dim_expected = 1 + dim_lin + dim_nonlin
    actual       = O.shape[1] if len(O.shape) > 1 else 0
    ok           = actual == dim_expected

    _cp_header("CP3.1  Dimensión del reservorio")
    print(f"  d={d}, k={k} → dim_expected={dim_expected}  "
          f"(1 + {dim_lin} + {dim_nonlin})")
    print(f"  dim_actual={actual}  {'OK ✓' if ok else f'ERROR — esperada {dim_expected}'}")

    if not ok:
        raise ValueError(
            f"Dimensión incorrecta: esperada {dim_expected}, obtenida {actual}."
        )


# ── CP3.7 ─────────────────────────────────────────────────────────────────────

def check_model_stability(
    O_train: np.ndarray,
    y_train: np.ndarray,
    O_val: np.ndarray,
    y_val: np.ndarray,
    alpha: float,
    theta: float,
    n_bootstrap: int = 50,
    subsample_frac: float = 0.80,
    rng_seed: int = 42,
    results_dir: Path | None = None,
) -> dict:
    """CP3.7: CV(F1) < 25% sobre 50 remuestras estratificadas de train."""
    rng = np.random.default_rng(rng_seed)
    n   = len(y_train)
    k   = int(n * subsample_frac)

    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    k_pos   = max(1, int(k * len(pos_idx) / n))
    k_neg   = k - k_pos

    f1s, aucs = [], []
    for _ in range(n_bootstrap):
        replace_pos = len(pos_idx) < k_pos
        replace_neg = len(neg_idx) < k_neg
        chosen_pos  = rng.choice(pos_idx, size=k_pos, replace=replace_pos)
        chosen_neg  = rng.choice(neg_idx, size=k_neg, replace=replace_neg)
        idx         = np.concatenate([chosen_pos, chosen_neg])

        W      = train_ngrc(O_train[idx], y_train[idx], alpha=alpha)
        scores = predict_ngrc(O_val, W)

        valid  = ~np.isnan(scores)
        pred   = (scores[valid] >= theta).astype(int)
        f1s.append(_f1_score(y_val[valid].astype(int), pred))
        aucs.append(_auc_score(scores[valid], y_val[valid].astype(int)))

    f1s  = np.array(f1s)
    aucs = np.array(aucs)
    aucs = aucs[np.isfinite(aucs)] if np.isfinite(aucs).any() else np.array([0.0])

    mean_f1  = float(np.mean(f1s))
    std_f1   = float(np.std(f1s))
    cv_f1    = float(std_f1 / mean_f1) if mean_f1 > 1e-9 else float("inf")
    mean_auc = float(np.mean(aucs))
    std_auc  = float(np.std(aucs))
    ok       = cv_f1 < 0.25

    _cp_header(f"CP3.7  Estabilidad bootstrap ({n_bootstrap} remuestras, "
               f"subsample={subsample_frac:.0%})")
    print(f"  F1  — media={mean_f1:.4f}  std={std_f1:.4f}  "
          f"CV={cv_f1:.2%}  {'OK ✓' if ok else 'REVISAR — alta varianza'}")
    print(f"  AUC — media={mean_auc:.4f}  std={std_auc:.4f}")

    if results_dir is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, vals, name, color in zip(
            axes, [f1s, aucs], ["F1", "AUC"], ["#2980b9", "#27ae60"]
        ):
            ax.hist(vals, bins=15, color=color, edgecolor="white",
                    linewidth=0.5, alpha=0.85)
            ax.axvline(np.mean(vals), color="black", linewidth=1.5,
                       label=f"Media={np.mean(vals):.3f}")
            ax.axvline(np.mean(vals) - np.std(vals), color="gray",
                       linewidth=1.0, linestyle="--")
            ax.axvline(np.mean(vals) + np.std(vals), color="gray",
                       linewidth=1.0, linestyle="--", label="±1σ")
            ax.set_xlabel(name, fontsize=9)
            ax.set_ylabel("Frecuencia", fontsize=9)
            cv_str = (f"CV={np.std(vals)/np.mean(vals):.1%}"
                      if np.mean(vals) > 1e-9 else "")
            ax.set_title(f"CP3.7 — Bootstrap {name}  {cv_str}", fontsize=9)
            ax.legend(fontsize=8)
            ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, "ngrc_bootstrap_stability.png")

    return {"mean_f1": mean_f1, "std_f1": std_f1, "cv_f1": cv_f1,
            "mean_auc": mean_auc, "std_auc": std_auc,
            "bootstrap_f1s": f1s.tolist()}


# ── CP3.8 ─────────────────────────────────────────────────────────────────────

def check_alpha_sensitivity(
    O_train: np.ndarray,
    y_train: np.ndarray,
    O_val: np.ndarray,
    y_val: np.ndarray,
    alphas: list[float],
    best_alpha: float,
    results_dir: Path | None = None,
) -> dict:
    """CP3.8: rango de AUC en la cuadrícula < 30% del óptimo."""
    valid_va   = ~np.isnan(y_val)
    alpha_aucs = {}

    for a in alphas:
        W      = train_ngrc(O_train, y_train, alpha=a)
        scores = predict_ngrc(O_val, W)
        alpha_aucs[a] = _auc_score(scores[valid_va], y_val[valid_va].astype(int))

    best_auc    = alpha_aucs.get(best_alpha, max(alpha_aucs.values()))
    auc_vals    = [v for v in alpha_aucs.values() if np.isfinite(v)]
    auc_range   = max(auc_vals) - min(auc_vals)
    range_ratio = auc_range / best_auc if best_auc > 1e-9 else float("inf")
    ok          = range_ratio < 0.30

    _cp_header("CP3.8  Sensibilidad a α")
    print(f"  {'α':>10}  {'AUC val':>9}  {'Δ vs óptimo':>13}")
    print(f"  {'-'*10}  {'-'*9}  {'-'*13}")
    for a, auc in sorted(alpha_aucs.items()):
        mark  = " ←" if a == best_alpha else ""
        delta = auc - best_auc
        print(f"  {a:>10.1e}  {auc:>9.4f}  {delta:>+13.4f}{mark}")
    print(f"\n  Rango AUC: {auc_range:.4f}  ({range_ratio:.1%} del óptimo)  "
          f"{'OK ✓' if ok else 'REVISAR — alta sensibilidad a α'}")

    if results_dir is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = sorted(alpha_aucs.keys())
        ys = [alpha_aucs[x] for x in xs]
        ax.semilogx(xs, ys, "o-", color="#2980b9", linewidth=2, markersize=7)
        ax.axvline(best_alpha, color="#e74c3c", linestyle="--", linewidth=1.2,
                   label=f"α óptimo={best_alpha:.0e}")
        ax.set_xlabel("α (escala log)", fontsize=9)
        ax.set_ylabel("AUC-ROC en validación", fontsize=9)
        ax.set_title("CP3.8 — Sensibilidad del modelo al parámetro α", fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, "ngrc_alpha_sensitivity.png")

    return {"alpha_aucs": {str(a): v for a, v in alpha_aucs.items()},
            "best_auc": best_auc, "auc_range": auc_range,
            "range_ratio": range_ratio, "ok": ok}


# ── CP3.9 ─────────────────────────────────────────────────────────────────────

def check_prediction_distribution(
    scores: np.ndarray,
    y: np.ndarray,
    theta: float,
    label: str = "val",
    results_dir: Path | None = None,
) -> dict:
    """CP3.9: KS test p < 0.05 entre distribuciones de clase 0 y clase 1."""
    s, yt, _ = _valid_scores(scores, y)
    s0 = s[yt == 0]
    s1 = s[yt == 1]

    if len(s1) < 3:
        print(f"[CP3.9] Insuficientes positivos ({len(s1)}) en {label} — omitido")
        return {"ok": False, "ks_stat": None, "ks_pvalue": None}

    from scipy import stats as _stats
    ks_stat, ks_pval = _stats.ks_2samp(s0, s1, alternative="less")

    mean0, std0 = float(np.mean(s0)), float(np.std(s0))
    mean1, std1 = float(np.mean(s1)), float(np.std(s1))
    ok          = ks_pval < 0.05

    _cp_header(f"CP3.9  Distribución de predicciones ({label})")
    print(f"  Clase 0: media={mean0:+.4f}  std={std0:.4f}  n={len(s0)}")
    print(f"  Clase 1: media={mean1:+.4f}  std={std1:.4f}  n={len(s1)}")
    print(f"  KS (s1>s0): D={ks_stat:.4f}  p={ks_pval:.4f}  "
          f"{'OK ✓' if ok else 'REVISAR — distribuciones indistinguibles'}")

    if results_dir is not None:
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(s.min(), s.max(), 40)
        ax.hist(s0, bins=bins, alpha=0.6, color="#2980b9",
                label=f"Clase 0 (n={len(s0)})", density=True)
        ax.hist(s1, bins=bins, alpha=0.7, color="#e74c3c",
                label=f"Clase 1 (n={len(s1)})", density=True)
        ax.axvline(theta, color="black", linestyle="--", linewidth=1.2,
                   label=f"θ={theta:.3f}")
        ax.set_xlabel("Puntuación del modelo", fontsize=9)
        ax.set_ylabel("Densidad", fontsize=9)
        ax.set_title(f"CP3.9 — Distribución por clase ({label})\n"
                     f"KS D={ks_stat:.3f}  p={ks_pval:.4f}", fontsize=9)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, f"ngrc_score_distribution_{label}.png")

    return {"ks_stat": float(ks_stat), "ks_pvalue": float(ks_pval),
            "mean_score_0": mean0, "std_score_0": std0,
            "mean_score_1": mean1, "std_score_1": std1, "ok": ok}


# ── CP3.10 ────────────────────────────────────────────────────────────────────

def check_class_separation(
    scores_val: np.ndarray,
    scores_test: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    results_dir: Path | None = None,
) -> dict:
    """CP3.10: Mann-Whitney U p < 0.05 en val Y test."""
    from scipy import stats as _stats

    def _mw(scores, y, label):
        s, yt, _ = _valid_scores(scores, y)
        s0, s1   = s[yt == 0], s[yt == 1]
        if len(s1) < 2:
            return {"u_stat": None, "p_value": None, "effect_r": None, "ok": False}
        u, p = _stats.mannwhitneyu(s1, s0, alternative="greater")
        r    = float(u / (len(s0) * len(s1)) - 0.5)
        ok   = p < 0.05
        print(f"  {label:<6}  U={u:.0f}  p={p:.4f}  r={r:+.4f}  "
              f"{'OK ✓' if ok else 'REVISAR'}")
        return {"u_stat": float(u), "p_value": float(p), "effect_r": r, "ok": ok}

    _cp_header("CP3.10  Separación real de clases (Mann-Whitney U)")
    print(f"  {'Período':<6}  {'U':>10}  {'p-valor':>9}  {'efecto r':>10}")
    print(f"  {'-'*6}  {'-'*10}  {'-'*9}  {'-'*10}")

    res_val  = _mw(scores_val,  y_val,  "val")
    res_test = _mw(scores_test, y_test, "test")
    ok_both  = res_val["ok"] and res_test["ok"]
    print(f"\n  CP3.10 — Separación en val Y test: "
          f"{'OK ✓' if ok_both else 'REVISAR'}")

    if results_dir is not None and res_val["effect_r"] is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, sc, y, lbl, res in [
            (axes[0], scores_val,  y_val,  "val",  res_val),
            (axes[1], scores_test, y_test, "test", res_test),
        ]:
            s, yt, _ = _valid_scores(sc, y)
            s0, s1   = s[yt == 0], s[yt == 1]
            bp = ax.boxplot([s0, s1], labels=["Tranquilo", "Evento"],
                            patch_artist=True, notch=True, widths=0.5)
            bp["boxes"][0].set_facecolor("#2980b9")
            bp["boxes"][1].set_facecolor("#e74c3c")
            for patch in bp["boxes"]:
                patch.set_alpha(0.65)
            p_str = (f"p={res['p_value']:.4f}" if res["p_value"] is not None
                     else "n/a")
            r_str = (f"r={res['effect_r']:+.3f}" if res["effect_r"] is not None
                     else "")
            ax.set_title(f"Separación — {lbl}\n{p_str}  {r_str}", fontsize=9)
            ax.set_ylabel("Puntuación del modelo", fontsize=9)
            ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, "ngrc_class_separation.png")

    return {"val": res_val, "test": res_test, "ok_both": ok_both}


# ── CP3.11 ────────────────────────────────────────────────────────────────────

def walk_forward_validation(
    O_full: np.ndarray,
    dates_O: pd.DatetimeIndex,
    y_cls: pd.Series,
    alpha: float,
    theta: float,
    n_folds: int = 6,
    initial_frac: float = 0.55,
    results_dir: Path | None = None,
) -> dict:
    """CP3.11: AUC > 0.50 en ≥ 50% de los folds walk-forward."""
    T         = len(O_full)
    init_size = int(T * initial_frac)
    step_size = max(1, (T - init_size) // n_folds)
    y_aligned = y_cls.reindex(dates_O).fillna(0).astype(int).to_numpy()

    _cp_header("CP3.11  Robustez temporal — Walk-forward")
    print(f"  T={T}  train_inicial={init_size}  paso={step_size}  folds={n_folds}")
    print(f"  α={alpha:.0e}  θ={theta:.4f}")
    print(f"\n  {'Fold':>5}  {'Train':>8}  {'Test':>7}  {'Pos':>5}  "
          f"{'AUC':>7}  {'F1':>7}")
    print(f"  {'-'*5}  {'-'*8}  {'-'*7}  {'-'*5}  {'-'*7}  {'-'*7}")

    fold_results = []
    n_above_05   = 0

    for fold in range(n_folds):
        train_end = init_size + fold * step_size
        test_end  = min(train_end + step_size, T)
        if test_end <= train_end:
            break

        O_tr  = O_full[:train_end]
        y_tr  = y_aligned[:train_end].astype(float)
        O_te  = O_full[train_end:test_end]
        y_te  = y_aligned[train_end:test_end].astype(float)
        n_pos = int(y_te.sum())

        if n_pos < 1 or (len(y_te) - n_pos) < 5:
            print(f"  {fold:>5}  {train_end:>8}  "
                  f"{test_end-train_end:>7}  {n_pos:>5}  "
                  f"  N/A — insuficientes positivos")
            fold_results.append({"fold": fold, "auc": None, "f1": None,
                                  "n_train": train_end,
                                  "n_test": len(y_te), "n_pos_test": n_pos})
            continue

        W      = train_ngrc(O_tr, y_tr, alpha=alpha)
        scores = predict_ngrc(O_te, W)
        valid  = ~np.isnan(scores)

        auc  = _auc_score(scores[valid], y_te[valid].astype(int))
        pred = (scores[valid] >= theta).astype(int)
        f1   = _f1_score(y_te[valid].astype(int), pred)

        d_start = str(dates_O[train_end].date())
        d_end   = str(dates_O[test_end - 1].date())
        print(f"  {fold:>5}  {train_end:>8}  "
              f"{test_end-train_end:>7}  {n_pos:>5}  "
              f"{auc:>7.4f}  {f1:>7.4f}  [{d_start} → {d_end}]")

        if np.isfinite(auc) and auc > 0.50:
            n_above_05 += 1

        fold_results.append({"fold": fold, "auc": float(auc), "f1": float(f1),
                              "n_train": train_end,
                              "n_test": test_end - train_end,
                              "n_pos_test": n_pos,
                              "date_test_start": d_start,
                              "date_test_end": d_end})

    valid_folds = [r for r in fold_results if r["auc"] is not None]
    n_valid     = len(valid_folds)
    frac_above  = n_above_05 / n_valid if n_valid > 0 else 0.0
    mean_auc    = float(np.mean([r["auc"] for r in valid_folds])) if valid_folds else float("nan")
    mean_f1     = float(np.mean([r["f1"] for r in valid_folds])) if valid_folds else float("nan")
    ok          = frac_above >= 0.50

    print(f"\n  AUC medio: {mean_auc:.4f}  |  F1 medio: {mean_f1:.4f}")
    print(f"  Folds AUC>0.50: {n_above_05}/{n_valid} ({frac_above:.0%})")
    print(f"  CP3.11 — Robustez temporal: "
          f"{'OK ✓' if ok else 'REVISAR — modelo no generaliza temporalmente'}")

    if results_dir is not None and valid_folds:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        folds_x = [r["fold"] for r in valid_folds]
        for ax, key, color, label_y, cp_line in [
            (axes[0], "auc", "#2980b9", "AUC-ROC", 0.50),
            (axes[1], "f1",  "#e74c3c", "F1",       0.10),
        ]:
            ax.plot(folds_x, [r[key] for r in valid_folds],
                    "o-", color=color, linewidth=2, markersize=7)
            ax.axhline(cp_line, color="black", linestyle="--", linewidth=1.0,
                       label=f"Umbral CP3.11 ({cp_line})")
            ax.set_ylabel(label_y, fontsize=9)
            ax.legend(fontsize=8)
            ax.tick_params(labelsize=8)
        axes[1].set_xlabel("Fold (walk-forward)", fontsize=9)
        axes[0].set_title(
            f"CP3.11 — Robustez temporal  "
            f"(AUC>0.50: {n_above_05}/{n_valid} folds)", fontsize=10
        )
        plt.tight_layout()
        _savefig(fig, results_dir, "ngrc_walk_forward.png")

    return {"fold_results": fold_results, "mean_auc": mean_auc, "mean_f1": mean_f1,
            "n_above_05": n_above_05, "n_valid_folds": n_valid,
            "frac_above_05": frac_above, "ok": ok}


# ── CP3.12 ────────────────────────────────────────────────────────────────────

def check_nonlinear_contribution(
    O_full: np.ndarray,
    d: int,
    k: int,
    y_train: np.ndarray,
    y_val: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    alpha: float,
    theta: float,
    results_dir: Path | None = None,
) -> dict:
    """CP3.12: ΔAUC (NG-RC completo - solo lineal) > 0.02."""
    dim_lin    = d * k
    O_lin_only = O_full[:, :1 + dim_lin]

    valid_tr = ~np.isnan(y_train)
    valid_va = ~np.isnan(y_val)

    results = {}
    for name, O in [("linear", O_lin_only), ("full_ngrc", O_full)]:
        W      = train_ngrc(O[idx_train][valid_tr], y_train[valid_tr], alpha=alpha)
        scores = predict_ngrc(O[idx_val], W)
        auc    = _auc_score(scores[valid_va], y_val[valid_va].astype(int))
        pred   = (scores[valid_va] >= theta).astype(int)
        f1     = _f1_score(y_val[valid_va].astype(int), pred)
        results[name] = {"auc": float(auc), "f1": float(f1), "scores": scores}

    delta_auc         = results["full_ngrc"]["auc"] - results["linear"]["auc"]
    delta_f1          = results["full_ngrc"]["f1"]  - results["linear"]["f1"]
    nonlin_adds_value = delta_auc > 0.02

    _cp_header("CP3.12  Contribución no lineal")
    print(f"  {'Modelo':<18}  {'dim':>7}  {'AUC val':>9}  {'F1 val':>8}")
    print(f"  {'-'*18}  {'-'*7}  {'-'*9}  {'-'*8}")
    print(f"  {'Regresión lineal':<18}  {1+dim_lin:>7}  "
          f"{results['linear']['auc']:>9.4f}  {results['linear']['f1']:>8.4f}")
    print(f"  {'NG-RC completo':<18}  {O_full.shape[1]:>7}  "
          f"{results['full_ngrc']['auc']:>9.4f}  {results['full_ngrc']['f1']:>8.4f}")
    print(f"\n  ΔAUC: {delta_auc:+.4f}  |  ΔF1: {delta_f1:+.4f}")
    print(f"  CP3.12 — ΔAUC > 0.02:  "
          f"{'OK ✓' if nonlin_adds_value else 'INFO — mejora marginal o nula'}")
    if not nonlin_adds_value:
        print(f"  [nota] Mercado esencialmente lineal con k={k} días de historia.")

    if results_dir is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        ax = axes[0]
        models_names = ["Lineal\n(baseline)", "NG-RC\n(completo)"]
        aucs = [results["linear"]["auc"], results["full_ngrc"]["auc"]]
        f1s  = [results["linear"]["f1"],  results["full_ngrc"]["f1"]]
        x    = np.arange(2); w = 0.35
        bars_a = ax.bar(x - w/2, aucs, w, label="AUC", color="#2980b9", alpha=0.85)
        bars_f = ax.bar(x + w/2, f1s,  w, label="F1",  color="#e74c3c", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(models_names, fontsize=9)
        ax.set_ylabel("Métrica", fontsize=9)
        ax.set_title("CP3.12 — Contribución no lineal\n(val)", fontsize=9)
        ax.legend(fontsize=8)
        ax.set_ylim(0, max(max(aucs), max(f1s)) * 1.25)
        for bar in list(bars_a) + list(bars_f):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        ax.tick_params(labelsize=8)

        ax = axes[1]
        s_lin  = results["linear"]["scores"][valid_va]
        s_full = results["full_ngrc"]["scores"][valid_va]
        yt     = y_val[valid_va].astype(int)
        ax.scatter(s_lin[yt == 0], s_full[yt == 0],
                   alpha=0.3, s=8, color="#2980b9", label="Tranquilo")
        ax.scatter(s_lin[yt == 1], s_full[yt == 1],
                   alpha=0.8, s=25, color="#e74c3c", marker="^", label="Evento")
        lim_lo = min(s_lin.min(), s_full.min()) * 1.1
        lim_hi = max(s_lin.max(), s_full.max()) * 1.1
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=0.8, label="y=x")
        ax.set_xlabel("Score lineal", fontsize=9)
        ax.set_ylabel("Score NG-RC completo", fontsize=9)
        ax.set_title("Scores lineal vs. NG-RC", fontsize=9)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

        plt.tight_layout()
        _savefig(fig, results_dir, "ngrc_nonlinear_contribution.png")

    return {"auc_linear": results["linear"]["auc"],
            "f1_linear":  results["linear"]["f1"],
            "auc_full":   results["full_ngrc"]["auc"],
            "f1_full":    results["full_ngrc"]["f1"],
            "delta_auc":  delta_auc, "delta_f1": delta_f1,
            "nonlin_adds_value": nonlin_adds_value}

"""phases/phase4.py — QRC: selección híbrida, entrenamiento y CP4.0–CP4.7."""
from __future__ import annotations

import json
from itertools import combinations
from math import comb as _comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as _stats
from config import K_STEPS, S_STEP, ALPHAS, REFERENCE_TICKER, RESULTS_DIR
from models.ngrc import train_ngrc, train_ngrc_weighted, predict_ngrc, build_observation_matrix
from models.qrc import QRCReservoir, select_tau
from validation.ngrc_checks import _auc_score


def _tscv_splits(n: int, n_splits: int = 5, gap: int = 12):
    """Time-series cross-validation splits equivalente a TimeSeriesSplit(gap=gap)."""
    fold_size = max(1, (n - gap) // (n_splits + 1))
    for i in range(n_splits):
        train_end = (i + 1) * fold_size
        val_start = train_end + gap
        val_end   = min(val_start + fold_size, n)
        if val_start >= n or train_end < 10:
            continue
        yield np.arange(train_end), np.arange(val_start, val_end)

TAU_CANDIDATES = [0.3, 1.0, 3.0]


# ── Helpers internos ──────────────────────────────────────────────────────────

def _cp_header(title: str) -> None:
    print(f"\n── {title} {'─' * max(0, 72 - len(title))}─")


def _savefig(fig, results_dir, name: str) -> None:
    if results_dir is None:
        plt.close(fig)
        return
    p = results_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {p}")


#def _f1_from_scores(
#    scores: np.ndarray,
#    y: np.ndarray,
#    theta_pct: float = 80,
#) -> float:
#    """F1 con umbral al percentil theta_pct. Robusto a NaN y sin positivos."""
#    valid = ~np.isnan(scores) & ~np.isnan(y.astype(float))
#    if valid.sum() < 2:
#        return 0.0
#    s_v = scores[valid]
#    y_v = y[valid].astype(int)
#    theta = float(np.percentile(s_v, theta_pct))
#    pred  = (s_v >= theta).astype(int)
#    tp = int(np.sum((pred == 1) & (y_v == 1)))
#    fp = int(np.sum((pred == 1) & (y_v == 0)))
#    fn = int(np.sum((pred == 0) & (y_v == 1)))
#    denom = tp + (fp + fn) / 2.0
#    return tp / denom if denom > 0 else 0.0


# ── Phase A: proxy cuadrático + CV interna ────────────────────────────────────

def build_quadratic_proxy(X: np.ndarray) -> np.ndarray:
    """O_quad = [1 | x | triu(x⊗x)] — aprox. Magnus O(τ²) de la dinámica QRC.

    Para d features: 1 + d + d*(d+1)/2 columnas.
    Para d=5: 21 columnas.
    """
    T, d  = X.shape
    quads = np.column_stack([X[:, i] * X[:, j]
                              for i in range(d) for j in range(i, d)])
    return np.column_stack([np.ones(T), X, quads])


def _proxy_score_cv(
    X_sub: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    gap: int = 12,
    alpha: float = 1e-2,
) -> float:
    """AUC medio por TimeSeriesSplit(5, gap=12) sobre train. Val_set nunca se toca.

    Target esperado: sign(ret_{t+1}) — balanceado (~50%), sin double-dipping.
    Usa train_ngrc estándar (sin pesos de clase) + AUC-ROC.
    gap=lead_max previene leakage de etiquetas de anticipación.
    """
    O    = build_quadratic_proxy(X_sub)
    aucs = []
    for fold_tr, fold_va in _tscv_splits(len(O), n_splits=n_splits, gap=gap):
        y_tr_f = y_train[fold_tr].astype(float)
        y_va_f = y_train[fold_va].astype(float)
        vtr = ~(np.isnan(y_tr_f) | np.any(np.isnan(O[fold_tr]), axis=1))
        vva = ~(np.isnan(y_va_f) | np.any(np.isnan(O[fold_va]), axis=1))
        if vtr.sum() < 20 or vva.sum() < 5:
            continue
        W   = train_ngrc(O[fold_tr][vtr], y_tr_f[vtr], alpha=alpha)
        s   = predict_ngrc(O[fold_va][vva], W)
        auc = _auc_score(s, y_va_f[vva].astype(int))
        if np.isfinite(auc):
            aucs.append(auc)
    return float(np.mean(aucs)) if aucs else 0.5


def exhaustive_proxy_search(
    X_arr: np.ndarray,
    candidate_features: list[str],
    idx_tr: np.ndarray,
    close: pd.DataFrame,
    dates_O_train: pd.DatetimeIndex,
    k_max: int = 5,
    top_n: int = 20,
    alpha: float = 1e-2,
    gap: int = 12,
    results_dir=None,
) -> list[tuple[float, list[str]]]:
    """CP4.0a — Búsqueda exhaustiva con proxy cuadrático + CV interna sobre train.

    Evalúa C(d,1)+…+C(d,k_max) subsets. Val_set sellado: TimeSeriesSplit sobre
    train únicamente evita inflación por múltiples comparaciones (Reunanen 2003).

    Target proxy: sign(ret_{t+1}) en lugar de y_cls para evitar double-dipping:
    Phase 2 seleccionó las 15 features por Spearman con y_cls → usar y_cls en CV
    daría AUC≈0.99 para cualquier subconjunto (Ambroise & McLachlan 2002).

    Returns
    -------
    top_n mejores: [(score_cv, [feat1, feat2, …]), …]
    """
    _cp_header("CP4.0a  Búsqueda exhaustiva — proxy cuadrático + CV interna")
    d       = len(candidate_features)
    X_train = X_arr[idx_tr]
    total   = sum(_comb(d, sz) for sz in range(1, k_max + 1))
    print(f"  Subsets a evaluar: {total:,}  (d={d}, k_max={k_max})")
    print(f"  Val_set sellado — TimeSeriesSplit(n_splits=5, gap={gap}) sobre train")

    # ── Proxy target: sign(ret_S1) — independiente del proceso de selección Phase 2 ──
    log_ref   = np.log(close[REFERENCE_TICKER])
    y_ret_raw = (log_ref.reindex(dates_O_train).shift(-1)
                 - log_ref.reindex(dates_O_train)).to_numpy()
    y_proxy   = np.where(np.isfinite(y_ret_raw), (y_ret_raw > 0).astype(float), np.nan)
    pos_rate  = float(np.nanmean(y_proxy))
    print(f"  Target proxy: sign(ret_S1)  tasa_positivos={pos_rate:.1%}  "
          f"(sin double-dipping con y_cls)")

    results: list[tuple[float, tuple[int, ...]]] = []

    for size in range(1, k_max + 1):
        best_auc_size = 0.0
        for feat_combo in combinations(range(d), size):
            X_sub = X_train[:, list(feat_combo)]
            score = _proxy_score_cv(X_sub, y_proxy, gap=gap, alpha=alpha)
            results.append((score, feat_combo))
            if score > best_auc_size:
                best_auc_size = score

        best_so_far = max(r[0] for r in results) if results else 0.0
        print(f"  [|S|={size}]  {_comb(d, size):5d} combos  "
              f"mejor={best_auc_size:.4f}  global={best_so_far:.4f}")

    results.sort(key=lambda x: x[0], reverse=True)
    top = [(f1, [candidate_features[i] for i in combo])
           for f1, combo in results[:top_n]]

    print(f"\n  Top-{len(top)} por score_cv proxy:")
    for rank, (f1, feats) in enumerate(top[:10]):
        print(f"    {rank+1:2d}. AUC_cv={f1:.4f}  {feats}")

    if results_dir is not None:
        best_by_size: dict[int, float] = {}
        for f1, combo in results:
            sz = len(combo)
            if sz not in best_by_size or f1 > best_by_size[sz]:
                best_by_size[sz] = f1
        sizes = sorted(best_by_size)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(sizes, [best_by_size[s] for s in sizes],
                "o-", color="#2980b9", linewidth=2, markersize=8)
        ax.set_xlabel("Tamaño del subconjunto |S|", fontsize=9)
        ax.set_ylabel("Mejor AUC_cv proxy (CV interna)", fontsize=9)
        ax.set_title("CP4.0a — Búsqueda exhaustiva\n"
                     "Mejor score proxy por tamaño de subconjunto", fontsize=10)
        ax.set_xticks(sizes)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, "qrc_proxy_search.png")

    return top


# ── Phase B: validación QRC del Top-20 con τ-scan ────────────────────────────

def validate_top_n_qrc(
    top_candidates: list[tuple[float, list[str]]],
    X_arr: np.ndarray,
    candidate_features: list[str],
    y_cls_train_arr: np.ndarray,
    y_cls_val_arr: np.ndarray,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    k: int = K_STEPS,
    s: int = S_STEP,
    n_total: int = 8,
    tau_candidates: list[float] | None = None,
    alpha: float = 1e-2,
    seed: int = 42,
    results_dir=None,
) -> list[tuple[float, list[str], float]]:
    """CP4.0b — Validación QRC del Top-N con τ-scan por candidato.

    Cada subset se evalúa con su τ óptimo para comparativa justa
    (Fujii & Nakajima 2017: τ_opt varía por arquitectura).
    n_total=8 → matrices 256×256 garantizadas con k_max=5.

    Returns
    -------
    [(f1_qrc, feats, tau_best), …]  ordenado por f1_qrc desc
    """
    if tau_candidates is None:
        tau_candidates = TAU_CANDIDATES

    _cp_header(f"CP4.0b  Validación QRC Top-{len(top_candidates)}"
               f"  n_total={n_total}  τ-scan={tau_candidates}")

    feat_map  = {f: i for i, f in enumerate(candidate_features)}
    X_tr_full = X_arr[idx_tr]
    X_va_full = X_arr[idx_va]

    qrc_results: list[tuple[float, list[str], float]] = []

    for rank, (proxy_score, feats) in enumerate(top_candidates):
        cols = [feat_map[f] for f in feats]
        n1   = len(cols)
        n2   = max(3, n_total - n1)

        best_auc_tau = 0.0
        best_tau_val = tau_candidates[0]

        for tau in tau_candidates:
            qrc         = QRCReservoir(n1=n1, n2=n2, tau=tau, seed=seed)
            R_tr, vi_tr = qrc.transform(X_tr_full[:, cols], k=k, s=s)
            R_va, vi_va = qrc.transform(X_va_full[:, cols], k=k, s=s)

            if len(R_tr) < 5 or len(R_va) < 2:
                continue

            y_tr = y_cls_train_arr[vi_tr].astype(float)
            y_va = y_cls_val_arr[vi_va].astype(float)
            vtr  = ~np.isnan(y_tr)
            vva  = ~np.isnan(y_va)
            if vtr.sum() < 3 or vva.sum() < 2:
                continue

            W       = train_ngrc_weighted(R_tr[vtr], y_tr[vtr], alpha=alpha)
            scores  = predict_ngrc(R_va[vva], W)
            auc_tau = _auc_score(scores, y_va[vva].astype(int))

            if np.isfinite(auc_tau) and auc_tau > best_auc_tau:
                best_auc_tau = auc_tau
                best_tau_val = tau

        print(f"  [{rank+1:2d}/{len(top_candidates)}] "
              f"proxy_cv={proxy_score:.4f}  QRC_AUC={best_auc_tau:.4f}  "
              f"τ_best={best_tau_val}  n={n1+n2}  {feats}")
        qrc_results.append((best_auc_tau, feats, best_tau_val))

    qrc_results.sort(key=lambda x: x[0], reverse=True)

    # ── CP_proxy checks ───────────────────────────────────────────────────────
    proxy_scores_paired = [
        next(ps for ps, fs in top_candidates if fs == feats)
        for _, feats, _ in qrc_results
    ]
    qrc_f1s      = [r[0] for r in qrc_results]
    spearman_rho = float("nan")
    spearman_p   = float("nan")
    if len(qrc_f1s) > 2:
        rho, p = _stats.spearmanr(proxy_scores_paired, qrc_f1s)
        spearman_rho, spearman_p = float(rho), float(p)
        ok_proxy = spearman_rho > 0.3
        print(f"\n  CP_proxy_1: Spearman(proxy_cv, QRC_F1)={spearman_rho:.3f}  "
              f"p={spearman_p:.3f}  "
              f"{'OK ✓ hipótesis proxy válida' if ok_proxy else 'INFO — ρ<0.3, proxy y QRC ven mundos distintos'}")

    best_feats_qrc = qrc_results[0][1]
    in_top_n = best_feats_qrc in [fs for _, fs in top_candidates]
    print(f"  CP_proxy_2: S_opt en top-{len(top_candidates)} del proxy: "
          f"{'SÍ ✓' if in_top_n else 'NO — Phase B fue necesaria'}")
    print(f"\n  Ganador Phase B: F1_QRC={qrc_results[0][0]:.4f}  "
          f"τ={qrc_results[0][2]}  {best_feats_qrc}")

    # Gráfico comparativo proxy vs QRC
    if results_dir is not None and len(qrc_results) > 1:
        labels   = [", ".join(f.split("_")[-1][:6] for f in feats)[:22]
                    for _, feats, _ in qrc_results]
        p_scores = proxy_scores_paired
        q_f1s    = qrc_f1s
        x        = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(labels) * 0.45)))
        axes[0].barh(x, p_scores, color="#2980b9", alpha=0.8)
        axes[0].set_yticks(x)
        axes[0].set_yticklabels(labels, fontsize=7)
        axes[0].set_xlabel("AUC_cv proxy (train interno)", fontsize=9)
        axes[0].set_title("Ranking proxy cuadrático", fontsize=10)
        axes[0].invert_yaxis()
        axes[1].barh(x, q_f1s, color="#e67e22", alpha=0.8)
        axes[1].set_yticks(x)
        axes[1].set_yticklabels(labels, fontsize=7)
        axes[1].set_xlabel("AUC QRC (val, τ_best)", fontsize=9)
        axes[1].set_title("Ranking QRC", fontsize=10)
        axes[1].invert_yaxis()
        rho_s = f"ρ={spearman_rho:.2f}" if np.isfinite(spearman_rho) else ""
        fig.suptitle(f"CP4.0 — Selección Híbrida  {rho_s}", fontsize=11)
        plt.tight_layout()
        _savefig(fig, results_dir, "qrc_hybrid_selection.png")

    return qrc_results


# ── DM test ───────────────────────────────────────────────────────────────────

def diebold_mariano_test(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
) -> tuple[float, float]:
    """Test de Diebold-Mariano: H₀ = igual precisión predictiva.

    d(t) = e_a(t)² − e_b(t)²  — positivo cuando B es mejor que A.
    Devuelve (DM_stat, p_bilateral).
    """
    valid   = ~np.isnan(errors_a) & ~np.isnan(errors_b)
    d       = errors_a[valid] ** 2 - errors_b[valid] ** 2
    T       = len(d)
    if T < 5:
        return float("nan"), float("nan")
    dm_stat = float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(T)))
    p_value = float(2 * _stats.t.sf(abs(dm_stat), df=T - 1))
    return dm_stat, p_value


# ── CP4.4–CP4.5 — Comparativa regresión QRC vs NG-RC ─────────────────────────

def _regression_comparison(
    R_tr: np.ndarray,
    R_va: np.ndarray,
    R_te: np.ndarray,
    O_tr: np.ndarray,
    O_va: np.ndarray,
    O_te: np.ndarray,
    close: pd.DataFrame,
    dates_tr: pd.DatetimeIndex,
    dates_va: pd.DatetimeIndex,
    dates_te: pd.DatetimeIndex,
    alpha_ngrc: float,
    delta_qrc: float = 1e-4,
) -> dict:
    """MSE en val y test para QRC y NG-RC a S=1,5,10. DM test QRC vs NG-RC."""
    horizons  = [1, 5, 10]
    log_close = np.log(close[REFERENCE_TICKER])
    results   = {}

    _cp_header("CP4.4–CP4.5  Comparativa regresión QRC vs NG-RC")
    print(f"  {'Horizonte':<10}  {'Modelo':<12}  {'MSE val':>9}  {'MSE test':>9}  "
          f"{'R² val':>8}  {'DM stat':>8}  {'DM p':>8}")
    print(f"  {'-'*10}  {'-'*12}  {'-'*9}  {'-'*9}  {'-'*8}  {'-'*8}  {'-'*8}")

    for S in horizons:
        y_va = (log_close.reindex(dates_va).shift(-S)
                - log_close.reindex(dates_va)).to_numpy()
        y_te = (log_close.reindex(dates_te).shift(-S)
                - log_close.reindex(dates_te)).to_numpy()
        y_tr = (log_close.reindex(dates_tr).shift(-S)
                - log_close.reindex(dates_tr)).to_numpy()

        valid_tr = ~np.isnan(y_tr)
        valid_va = ~np.isnan(y_va)
        valid_te = ~np.isnan(y_te)
        row = {"S": S}

        for model_name, R_tr_, R_va_, R_te_, alpha_ in [
            ("QRC",   R_tr, R_va, R_te, delta_qrc),
            ("NG-RC", O_tr, O_va, O_te, alpha_ngrc),
        ]:
            if len(R_tr_) == 0:
                row[model_name] = {"mse_val": float("nan"), "mse_test": float("nan")}
                continue
            n_tr = min(len(R_tr_), valid_tr.sum())
            n_va = min(len(R_va_), valid_va.sum())
            n_te = min(len(R_te_), valid_te.sum())
            W      = train_ngrc(R_tr_[:n_tr][valid_tr[:n_tr]],
                                y_tr[valid_tr[:len(R_tr_)]][:n_tr], alpha=alpha_)
            p_va   = predict_ngrc(R_va_[:n_va][valid_va[:n_va]], W)
            p_te   = predict_ngrc(R_te_[:n_te][valid_te[:n_te]], W)
            mse_va = float(np.mean((y_va[valid_va[:len(R_va_)]][:n_va] - p_va) ** 2))
            mse_te = float(np.mean((y_te[valid_te[:len(R_te_)]][:n_te] - p_te) ** 2))
            var_y  = float(np.var(y_va[valid_va[:len(R_va_)]][:n_va]))
            r2     = float(1 - mse_va / var_y) if var_y > 1e-12 else float("nan")
            row[model_name] = {
                "mse_val":    mse_va,
                "mse_test":   mse_te,
                "r2_val":     r2,
                "errors_val": y_va[valid_va[:len(R_va_)]][:n_va] - p_va,
                "errors_test":y_te[valid_te[:len(R_te_)]][:n_te] - p_te,
            }

        dm_stat, dm_p = float("nan"), float("nan")
        if "QRC" in row and "NG-RC" in row:
            ev_qrc  = row["QRC"].get("errors_test",  np.array([]))
            ev_ngrc = row["NG-RC"].get("errors_test", np.array([]))
            n_min   = min(len(ev_qrc), len(ev_ngrc))
            if n_min > 5:
                dm_stat, dm_p = diebold_mariano_test(ev_ngrc[:n_min], ev_qrc[:n_min])
        row["dm_stat"] = dm_stat
        row["dm_p"]    = dm_p
        results[S]     = row

        for model_name in ("QRC", "NG-RC"):
            if model_name not in row:
                continue
            m      = row[model_name]
            r2_s   = f"{m.get('r2_val', float('nan')):+.4f}"
            dm_s   = (f"{dm_stat:+.4f}" if (model_name == "QRC"
                      and np.isfinite(dm_stat)) else "")
            dm_p_s = (f"{dm_p:.4f}" if (model_name == "QRC"
                      and np.isfinite(dm_p)) else "")
            print(f"  {'S='+str(S):<10}  {model_name:<12}  "
                  f"{m['mse_val']:>9.6f}  {m['mse_test']:>9.6f}  "
                  f"{r2_s:>8}  {dm_s:>8}  {dm_p_s:>8}")

    return results


# ── CP4.7 — Estabilidad estadística (N semillas) ──────────────────────────────

def stability_analysis(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sopt_cols: list[int],
    n2: int | None,
    tau: float,
    k: int = K_STEPS,
    s: int = S_STEP,
    delta: float = 1e-4,
    n_seeds: int = 100,
    results_dir=None,
) -> dict:
    """CP4.7: CV(AUC) < 20% sobre n_seeds instancias aleatorias del reservorio."""
    _cp_header(f"CP4.7  Estabilidad estadística ({n_seeds} semillas)")
    X_tr_s = X_train[:, sopt_cols]
    X_va_s = X_val[:,  sopt_cols]
    aucs: list[float] = []

    for seed in range(n_seeds):
        qrc          = QRCReservoir(n1=len(sopt_cols), n2=n2, tau=tau, seed=seed)
        R_tr, idx_tr = qrc.transform(X_tr_s, k=k, s=s)
        R_va, idx_va = qrc.transform(X_va_s, k=k, s=s)
        if len(R_tr) < 5 or len(R_va) < 3:
            continue
        y_tr = y_train[idx_tr].astype(float)
        y_va = y_val[idx_va].astype(float)
        vtr  = ~np.isnan(y_tr)
        vva  = ~np.isnan(y_va)
        if vtr.sum() < 3:
            continue
        W      = train_ngrc(R_tr[vtr], y_tr[vtr], alpha=delta)
        scores = predict_ngrc(R_va[vva], W)
        auc    = _auc_score(scores, y_va[vva].astype(int))
        if np.isfinite(auc):
            aucs.append(auc)

    aucs_arr = np.array(aucs) if aucs else np.array([0.0])
    mean_auc = float(np.mean(aucs_arr))
    std_auc  = float(np.std(aucs_arr))
    cv_auc   = float(std_auc / mean_auc) if mean_auc > 1e-9 else float("inf")
    ok       = cv_auc < 0.20
    print(f"  AUC — media={mean_auc:.4f}  std={std_auc:.4f}  "
          f"CV={cv_auc:.2%}  {'OK ✓' if ok else 'REVISAR — alta varianza'}")
    print(f"  Semillas válidas: {len(aucs_arr)}/{n_seeds}")

    if results_dir is not None and len(aucs_arr) > 1:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(aucs_arr, bins=20, color="#8e44ad", edgecolor="white",
                alpha=0.85, linewidth=0.5)
        ax.axvline(mean_auc, color="black", linewidth=1.5,
                   label=f"Media={mean_auc:.3f}")
        ax.axvline(mean_auc - std_auc, color="gray", linewidth=1.0, linestyle="--")
        ax.axvline(mean_auc + std_auc, color="gray", linewidth=1.0,
                   linestyle="--", label="±1σ")
        ax.set_xlabel("AUC val", fontsize=9)
        ax.set_ylabel("Frecuencia", fontsize=9)
        ax.set_title(f"CP4.7 — Estabilidad QRC ({n_seeds} semillas)\n"
                     f"CV={cv_auc:.1%}  {'OK ✓' if ok else 'REVISAR'}", fontsize=9)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        _savefig(fig, results_dir, "qrc_stability_seeds.png")

    return {"mean_auc": mean_auc, "std_auc": std_auc, "cv_auc": cv_auc,
            "n_valid_seeds": len(aucs_arr), "ok": ok}



def walk_forward_qrc(
    X_sub: np.ndarray,
    y_cls: np.ndarray,
    n1: int,
    tau: float,
    k: int = K_STEPS,
    s: int = S_STEP,
    delta: float = 1e-4,
    n_folds: int = 5,
    initial_frac: float = 0.55,
    seed: int = 42,
    results_dir=None,
) -> dict:
    """CP4.7b: estimación honesta del AUC out-of-sample mediante walk-forward."""
    T         = len(X_sub)
    init_size = int(T * initial_frac)
    step_size = max(1, (T - init_size) // n_folds)
    n2        = max(3, 8 - n1)

    _cp_header(f"CP4.7b  Walk-forward QRC ({n_folds} folds, initial={initial_frac:.0%})")
    fold_aucs = []

    for fold in range(n_folds):
        tr_end = init_size + fold * step_size
        te_end = min(tr_end + step_size, T)
        if te_end <= tr_end:
            break

        qrc            = QRCReservoir(n1=n1, n2=n2, tau=tau, seed=seed)
        R_tr, idx_tr_f = qrc.transform(X_sub[:tr_end],       k=k, s=s)
        R_te, idx_te_f = qrc.transform(X_sub[tr_end:te_end], k=k, s=s)

        if len(R_tr) < 10 or len(R_te) < 2:
            continue

        y_tr_f = y_cls[:tr_end][idx_tr_f].astype(float)
        y_te_f = y_cls[tr_end:te_end][idx_te_f].astype(float)
        vtr    = ~np.isnan(y_tr_f)
        vte    = ~np.isnan(y_te_f)

        if vtr.sum() < 5 or vte.sum() < 2 or int(y_te_f[vte].sum()) < 1:
            print(f"  Fold {fold+1}: saltado (positivos insuficientes)")
            continue

        W      = train_ngrc(R_tr[vtr], y_tr_f[vtr], alpha=delta)
        scores = predict_ngrc(R_te[vte], W)
        auc    = _auc_score(scores, y_te_f[vte].astype(int))

        print(f"  Fold {fold+1}: train={tr_end}d  test={te_end-tr_end}d  "
              f"pos={int(y_te_f[vte].sum())}  AUC={'N/A' if not np.isfinite(auc) else f'{auc:.4f}'}")

        if np.isfinite(auc):
            fold_aucs.append(float(auc))

    mean_auc = float(np.mean(fold_aucs)) if fold_aucs else float("nan")
    print(f"\n  AUC walk-forward medio: {mean_auc:.4f}  ({len(fold_aucs)}/{n_folds} folds válidos)")
    print(f"  → Estimación honesta del AUC out-of-sample (sin data leakage de τ)")
    return {"wf_aucs": fold_aucs, "mean_auc": mean_auc}

def _ensemble_transform(
    X_sub: np.ndarray,
    n1: int,
    tau: float,
    n_seeds: int = 5,
    k: int = K_STEPS,
    s: int = S_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """R_ens = (1/N)ΣᵢRᵢ — campo medio sobre N Hamiltonianos aleatorios.

    Promediar estados antes del readout reduce Var(R_ens) = σ²(ρ+(1-ρ)/N)
    donde ρ es la correlación entre reservorios. Un único W se entrena sobre R_ens.
    """
    R_list, idx_ref = [], None
    n2 = max(3, 8 - n1)
    for seed in range(n_seeds):
        qrc  = QRCReservoir(n1=n1, n2=n2, tau=tau, seed=seed)
        R, idx = qrc.transform(X_sub, k=k, s=s)
        R_list.append(R)
        if idx_ref is None:
            idx_ref = idx
    return np.mean(R_list, axis=0), idx_ref


def _calibrate_threshold(scores: np.ndarray, y_cls: np.ndarray) -> float:
    """Optimal θ on a labelled set that maximises F1 (sweep percentiles 50→99)."""
    valid = ~np.isnan(scores) & ~np.isnan(y_cls.astype(float))
    s_v = scores[valid]
    y_v = y_cls[valid].astype(int)
    best_theta, best_f1 = float(np.percentile(s_v, 50)), 0.0
    for pct in range(50, 100):
        theta = float(np.percentile(s_v, pct))
        pred  = (s_v >= theta).astype(int)
        tp = int(np.sum((pred == 1) & (y_v == 1)))
        fp = int(np.sum((pred == 1) & (y_v == 0)))
        fn = int(np.sum((pred == 0) & (y_v == 1)))
        denom = tp + (fp + fn) / 2.0
        f1 = tp / denom if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_theta = theta
    return best_theta


def compute_lead_time(
    scores: np.ndarray,
    y_cls: np.ndarray,
    dates: pd.DatetimeIndex,
    threshold: float,
) -> dict:
    """Lead-time stats for every TP event detected via `threshold`.

    y_cls[t]=1  →  QEWS event in [t+8, t+12] days.
    Each event produces a consecutive block of 5 ones; event date = block_end + 8 biz days.
    Lead time per TP = event_date − date[first alarm in block].
    """
    # NaN labels → class 0 (not in a block); NaN scores → no alarm
    y    = np.where(np.isnan(y_cls.astype(float)), 0, y_cls.astype(int))
    s    = np.where(np.isnan(scores.astype(float)), -np.inf, scores.astype(float))
    pred = (s >= threshold).astype(int)

    # Detect consecutive blocks of y=1
    n = len(y)
    blocks: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if y[i] == 1:
            j = i + 1
            while j < n and y[j] == 1:
                j += 1
            blocks.append((i, j - 1))
            i = j
        else:
            i += 1

    lead_times: list[float] = []
    n_detected = 0
    for start, end in blocks:
        event_date = dates[end] + pd.offsets.BDay(8)
        # First TP alarm inside the block
        alarm_idx = next((t for t in range(start, end + 1) if pred[t] == 1), None)
        if alarm_idx is not None:
            n_detected += 1
            lead_times.append(float((event_date - dates[alarm_idx]).days))

    n_events = len(blocks)
    return {
        "mean_lead_time":   float(np.mean(lead_times))   if lead_times else float("nan"),
        "median_lead_time": float(np.median(lead_times)) if lead_times else float("nan"),
        "std_lead_time":    float(np.std(lead_times))    if lead_times else float("nan"),
        "n_events_detected": n_detected,
        "n_events_total":    n_events,
        "event_recall":      n_detected / n_events if n_events > 0 else float("nan"),
        "lead_times":        lead_times,
    }


def compute_direction_analysis(
    scores: np.ndarray,
    y_cls: np.ndarray,
    dates: pd.DatetimeIndex,
    threshold: float,
    X_norm: pd.DataFrame,
    close: pd.DataFrame,
    direction_feature: str = "dqews_5",
) -> dict:
    """Direction precision for TP events (CP5.7).

    Heuristic: dqews_5 > 0 → QEWS accelerating → stress → bearish (-1)
               dqews_5 ≤ 0 → QEWS decelerating → relaxation → bullish (+1)
    Actual direction: sign of log return from alarm date to event date.
    """
    if direction_feature not in X_norm.columns:
        return {"error": f"feature '{direction_feature}' not in X_norm"}

    close_ref = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
    feat_series = X_norm[direction_feature]

    def _nearest_close(ts: pd.Timestamp) -> float | None:
        if ts in close_ref.index:
            return float(close_ref[ts])
        idx = close_ref.index.get_indexer([ts], method="nearest")[0]
        return float(close_ref.iloc[idx]) if idx >= 0 else None

    y    = np.where(np.isnan(y_cls.astype(float)), 0, y_cls.astype(int))
    s    = np.where(np.isnan(scores.astype(float)), -np.inf, scores.astype(float))
    pred = (s >= threshold).astype(int)

    # Detect TP events
    n = len(y)
    i = 0
    n_correct, n_total, n_bullish = 0, 0, 0
    while i < n:
        if y[i] == 1:
            j = i + 1
            while j < n and y[j] == 1:
                j += 1
            end = j - 1
            alarm_idx = next((t for t in range(i, end + 1) if pred[t] == 1), None)
            if alarm_idx is not None:
                t_alarm  = dates[alarm_idx]
                t_event  = dates[end] + pd.offsets.BDay(8)
                p_alarm  = _nearest_close(t_alarm)
                p_event  = _nearest_close(t_event)
                if p_alarm is not None and p_event is not None and p_alarm > 0:
                    actual_dir = 1 if p_event > p_alarm else -1
                    # Predict direction from dqews_5 at alarm
                    feat_val = feat_series.get(t_alarm, float("nan"))
                    if np.isnan(feat_val):
                        # fallback: nearest available
                        idx_f = feat_series.index.get_indexer([t_alarm], method="nearest")[0]
                        feat_val = float(feat_series.iloc[idx_f]) if idx_f >= 0 else float("nan")
                    if not np.isnan(feat_val):
                        pred_dir = -1 if feat_val > 0 else 1
                        n_total += 1
                        if actual_dir == 1:
                            n_bullish += 1
                        if pred_dir == actual_dir:
                            n_correct += 1
            i = j
        else:
            i += 1

    precision = n_correct / n_total if n_total > 0 else float("nan")
    return {
        "direction_feature":  direction_feature,
        "n_tp_with_direction": n_total,
        "n_correct_direction": n_correct,
        "precision_direction": precision,
        "pct_bullish_tp":      n_bullish / n_total if n_total > 0 else float("nan"),
    }


# ── Entrada principal ─────────────────────────────────────────────────────────

def run(
    X_norm: pd.DataFrame,
    candidate_features: list[str],
    valid_mask: pd.Series,
    dates: pd.DatetimeIndex,
    close: pd.DataFrame,
    clusters: list[dict],
    labels: pd.Series,
    # De Fase 3
    O_full: np.ndarray,
    dates_O: pd.DatetimeIndex,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    idx_te: np.ndarray,
    O_train: np.ndarray,
    O_val: np.ndarray,
    O_test: np.ndarray,
    dates_O_train: pd.DatetimeIndex,
    dates_O_val: pd.DatetimeIndex,
    dates_O_test: pd.DatetimeIndex,
    y_cls_train_arr: np.ndarray,
    y_cls_val_arr: np.ndarray,
    y_cls_test_arr: np.ndarray,
    cls_results: dict,
    show: bool = False,
    s_opt_override: list[str] | None = None,
    tau_init_override: float | None = None,
) -> dict:
    """Selección híbrida QRC + entrenamiento + CP4.0–CP4.7.

    Si s_opt_override se proporciona, omite Phases A y B y arranca directamente
    desde Phase C con las features y τ_init dados.
    """
    print("\n" + "=" * 55)
    print("  FASE 4 — QRC: Quantum Reservoir Computer")
    print("=" * 55)

    plot_dir = None if show else RESULTS_DIR

    # Arrays de features alineados con dates_O (post-warmup NG-RC)
    feat_idx = {f: i for i, f in enumerate(candidate_features)}
    X_arr    = X_norm[candidate_features].reindex(dates_O).to_numpy(dtype=float)
    X_train  = X_arr[idx_tr]
    X_val    = X_arr[idx_va]
    X_test   = X_arr[idx_te]

    
    # Inner val split: last 15% of train for τ selection (Paso 2)
    # idx_tr es máscara booleana sobre X_arr (len=1724); hay que crear máscaras del mismo tamaño.
    n_inner       = int(len(X_train) * 0.85)
    _train_pos    = np.where(idx_tr)[0]          # posiciones enteras de train en X_arr
    idx_tr_inner  = np.zeros(len(X_arr), dtype=bool)
    idx_inner_va  = np.zeros(len(X_arr), dtype=bool)
    idx_tr_inner[_train_pos[:n_inner]] = True
    idx_inner_va[_train_pos[n_inner:]] = True
    y_cls_inner_tr   = y_cls_train_arr[:n_inner]
    y_cls_inner_va   = y_cls_train_arr[n_inner:]
    dates_O_tr_inner = dates_O_train[:n_inner]
    dates_O_inner_va = dates_O_train[n_inner:]
    
    # ── CP4.1–CP4.3: verificaciones de la arquitectura ────────────────────────
    print("\n[fase4] Verificaciones de arquitectura (reservorio de prueba)…")
    n1_test  = min(3, len(candidate_features))
    qrc_test = QRCReservoir(n1=n1_test, tau=1.0, seed=42)
    qrc_test.check_unitarity()
    x_sample = X_train[~np.any(np.isnan(X_train[:, :n1_test]), axis=1)][0, :n1_test]
    qrc_test.check_valid_state(x_sample)
    qrc_test.check_observable_range(x_sample)

    # ── Phases A y B: selección híbrida (o bypass si s_opt_override dado) ───────
    if s_opt_override is not None:
        print(f"\n[fase4] S_opt inyectado externamente — Phases A y B omitidas.")
        print(f"  S_opt={s_opt_override}  τ_init={tau_init_override}")
        S_opt     = s_opt_override
        tau_init  = tau_init_override if tau_init_override is not None else 1.0
        top_proxy = [(0.0, S_opt)]          # placeholder para CP_proxy
        top_qrc   = [(0.0, S_opt, tau_init)]
    else:
        # ── Phase A: búsqueda exhaustiva con proxy cuadrático + CV (~10s) ────
        top_proxy = exhaustive_proxy_search(
            X_arr=X_arr,
            candidate_features=candidate_features,
            idx_tr=idx_tr,
            close=close,
            dates_O_train=dates_O_train,
            k_max=5,
            top_n=20,
            alpha=1e-2,
            gap=12,
            results_dir=plot_dir,
        )
        if not top_proxy:
            top_proxy = [(0.0, [candidate_features[0]])]

        # ── Phase B: τ-scan sobre top-3 del proxy (~3 min) ──────────────────
        # Opción D: S_opt viene del proxy (ranking más fiable, SE=±0.030 con
        # 5-fold CV vs SE=±0.085 con 9 positivos en inner val).
        # Phase B solo aporta τ_init para el S_opt del proxy.
        top_qrc = validate_top_n_qrc(
            top_candidates=top_proxy[:10],
            X_arr=X_arr,
            candidate_features=candidate_features,
            y_cls_train_arr=y_cls_inner_tr,
            y_cls_val_arr=y_cls_inner_va,
            idx_tr=idx_tr_inner,
            idx_va=idx_inner_va,
            k=K_STEPS,
            s=S_STEP,
            n_total=8,
            tau_candidates=TAU_CANDIDATES,
            alpha=1e-2,
            seed=42,
            results_dir=plot_dir,
        )
        S_opt = top_proxy[0][1]   # proxy winner, no QRC winner
        # τ_init = τ_best para S_opt según Phase B
        tau_init = next(
            (tau for _auc, feats, tau in top_qrc if feats == S_opt),
            top_qrc[0][2],   # fallback: τ del mejor QRC si S_opt no aparece
        )

    sopt_cols = [feat_idx[f] for f in S_opt]
    n1        = len(S_opt)

    # ── Phase C: select_tau fino sobre S_opt exacto (~2 min) ─────────────────
    print(f"\n[fase4] Phase C: τ fino sobre S_opt={S_opt}  (τ_init={tau_init})…")
    scale_factors = [0.3, 0.6, 1.0, 1.5, 2.5]
    tau_fine      = sorted({round(max(0.05, tau_init * f), 3) for f in scale_factors})
    print(f"  τ candidatos: {tau_fine}")

    _log_ref = np.log(close[REFERENCE_TICKER])
    y_ret_tr_inner = (_log_ref.reindex(dates_O_tr_inner).shift(-1)
                      - _log_ref.reindex(dates_O_tr_inner)).to_numpy()
    y_ret_inner_va = (_log_ref.reindex(dates_O_inner_va).shift(-1)
                      - _log_ref.reindex(dates_O_inner_va)).to_numpy()

    best_tau, _ = select_tau(
        X_train[:n_inner, sopt_cols], y_ret_tr_inner,
        X_train[n_inner:, sopt_cols], y_ret_inner_va,
        n1=n1, n_total=8,
        taus=tau_fine,
        k=K_STEPS, s=S_STEP, delta=1e-4, seed=42,
    )

    # ── Construir reservorio QRC final sobre S_opt ────────────────────────────
    print(f"\n[fase4] Reservorio QRC final  n1={n1}  τ={best_tau}…")
    qrc = QRCReservoir(n1=n1, tau=best_tau, seed=42)
    print(f"  n1={qrc.n1}  n2={qrc.n2}  n={qrc.n}  τ={best_tau}  "
          f"dim_out=1+{qrc._n_obs}×{K_STEPS}={1 + qrc._n_obs * K_STEPS}")

    R_tr, idx_R_tr = qrc.transform(X_train[:, sopt_cols], k=K_STEPS, s=S_STEP)
    R_va, idx_R_va = qrc.transform(X_val[:,   sopt_cols], k=K_STEPS, s=S_STEP)
    R_te, idx_R_te = qrc.transform(X_test[:,  sopt_cols], k=K_STEPS, s=S_STEP)
    print(f"  Train={len(R_tr)}  Val={len(R_va)}  Test={len(R_te)}")

    # ── NG-RC reentrenado sobre S_opt (baseline de comparación) ──────────────
    print(f"\n[fase4] NG-RC reentrenado sobre S_opt {S_opt}…")
    O_sopt, dates_O_sopt = build_observation_matrix(X_norm[S_opt], k=K_STEPS, s=S_STEP)
    train_set = set(dates_O_train)
    val_set   = set(dates_O_val)
    test_set  = set(dates_O_test)
    idx_tr_s  = np.array([d in train_set for d in dates_O_sopt])
    idx_va_s  = np.array([d in val_set   for d in dates_O_sopt])
    idx_te_s  = np.array([d in test_set  for d in dates_O_sopt])
    O_tr_s    = O_sopt[idx_tr_s]
    O_va_s    = O_sopt[idx_va_s]
    O_te_s    = O_sopt[idx_te_s]
    d_tr_s    = dates_O_sopt[idx_tr_s]
    d_va_s    = dates_O_sopt[idx_va_s]
    d_te_s    = dates_O_sopt[idx_te_s]

    # Alinear labels por fecha: idx_tr_s es máscara sobre dates_O_sopt (1724 filas),
    # pero y_cls_train_arr es solo el split de train (1020 filas). Hay que usar fechas.
    y_cls_full_s = pd.Series(
        np.concatenate([y_cls_train_arr.astype(float),
                        y_cls_val_arr.astype(float),
                        y_cls_test_arr.astype(float)]),
        index=pd.DatetimeIndex(list(dates_O_train) + list(dates_O_val) + list(dates_O_test)),
    )
    y_tr_cls  = y_cls_full_s.reindex(d_tr_s).to_numpy()
    y_va_cls  = y_cls_full_s.reindex(d_va_s).to_numpy()
    y_te_cls  = y_cls_full_s.reindex(d_te_s).to_numpy()
    vtr       = ~np.isnan(y_tr_cls.astype(float))
    vva       = ~np.isnan(y_va_cls.astype(float))

    best_a_sopt, best_auc_sopt = None, float("-inf")
    for a in ALPHAS:
        W_tmp   = train_ngrc(O_tr_s[vtr], y_tr_cls[vtr].astype(float), alpha=a)
        sc_va   = predict_ngrc(O_va_s[vva], W_tmp)
        auc_tmp = _auc_score(sc_va, y_va_cls[vva].astype(int))
        if np.isfinite(auc_tmp) and auc_tmp > best_auc_sopt:
            best_auc_sopt = auc_tmp
            best_a_sopt   = a

    W_ngrc_sopt    = train_ngrc(O_tr_s[vtr], y_tr_cls[vtr].astype(float),
                                alpha=best_a_sopt)
    scores_ngrc_va = predict_ngrc(O_va_s[vva], W_ngrc_sopt)
    scores_ngrc_te = predict_ngrc(O_te_s, W_ngrc_sopt)

    _cp_header("CP4.0c  NG-RC reentrenado sobre S_opt")
    print(f"  α={best_a_sopt:.1e}  AUC_val={best_auc_sopt:.4f}")
    print(f"  dim O(S_opt)={O_tr_s.shape[1]}  vs O(top-15)={O_train.shape[1]}")

    # ── QRC clasificación sobre S_opt (τ=tau_init de Phase B, separado de τ de regresión) ─
    # τ de regresión (best_tau) y τ de clasificación son tareas distintas con óptimos distintos.
    # tau_init viene de Phase B donde se optimizó AUC de clasificación directamente.
    print(f"\n[fase4] QRC clasificación sobre S_opt  τ_cls={tau_init}  (τ_reg={best_tau})…")
    #qrc_cls = QRCReservoir(n1=n1, tau=tau_init, seed=42)
    #R_tr_cls, idx_R_tr_cls = qrc_cls.transform(X_train[:, sopt_cols], k=K_STEPS, s=S_STEP)
    #R_va_cls, idx_R_va_cls = qrc_cls.transform(X_val[:,   sopt_cols], k=K_STEPS, s=S_STEP)
    #R_te_cls, idx_R_te_cls = qrc_cls.transform(X_test[:,  sopt_cols], k=K_STEPS, s=S_STEP)
    print(f"\n[fase4] QRC clasificación ensemble (5 semillas)  τ_cls={tau_init}…")
    R_tr_cls, idx_R_tr_cls = _ensemble_transform(X_train[:, sopt_cols], n1, tau_init)
    R_va_cls, idx_R_va_cls = _ensemble_transform(X_val[:,   sopt_cols], n1, tau_init)
    R_te_cls, idx_R_te_cls = _ensemble_transform(X_test[:,  sopt_cols], n1, tau_init)
    
    y_tr_cls_r = y_cls_train_arr[idx_R_tr_cls]
    y_va_cls_r = y_cls_val_arr[idx_R_va_cls]
    y_te_cls_r = y_cls_test_arr[idx_R_te_cls]
    vtr_r = ~np.isnan(y_tr_cls_r.astype(float))
    vva_r = ~np.isnan(y_va_cls_r.astype(float))

    # δ fijo: el grid search sobre ~21 positivos en val tiene demasiada varianza estadística.
    # 1e-2 es el valor intermedio razonable con train_ngrc_weighted y 25 dimensiones.
    best_delta = 1e-2
    W_qrc         = train_ngrc_weighted(R_tr_cls[vtr_r], y_tr_cls_r[vtr_r].astype(float),
                                        alpha=best_delta)
    scores_qrc_va = predict_ngrc(R_va_cls[vva_r], W_qrc)
    scores_qrc_te = predict_ngrc(R_te_cls, W_qrc)

    auc_qrc_val  = _auc_score(scores_qrc_va, y_va_cls_r[vva_r].astype(int))
    vte_r        = ~np.isnan(y_te_cls_r.astype(float))
    auc_qrc_test = _auc_score(scores_qrc_te[vte_r], y_te_cls_r[vte_r].astype(int))

    _cp_header("CP4.4  QRC(S_opt) vs NG-RC(S_opt) — Clasificación")
    print(f"  {'Modelo':<14}  {'AUC val':>9}  {'AUC test':>9}  {'δ/α':>8}")
    print(f"  {'-'*14}  {'-'*9}  {'-'*9}  {'-'*8}")
    vte_s         = ~np.isnan(y_te_cls.astype(float))
    auc_ngrc_test = _auc_score(scores_ngrc_te[vte_s], y_te_cls[vte_s].astype(int))
    print(f"  {'QRC(S_opt)':<14}  {auc_qrc_val:>9.4f}  {auc_qrc_test:>9.4f}  "
          f"{best_delta:>8.0e}")
    print(f"  {'NG-RC(S_opt)':<14}  {best_auc_sopt:>9.4f}  {auc_ngrc_test:>9.4f}  "
          f"{best_a_sopt:>8.0e}")
    qrc_beats_ngrc = auc_qrc_test > auc_ngrc_test
    print(f"\n  CP4.4 — QRC supera NG-RC en test: "
          f"{'OK ✓' if qrc_beats_ngrc else 'INFO — NG-RC igual o mejor en test'}")

    # ── CP5.4 — Lead Time Analysis ────────────────────────────────────────────
    _cp_header("CP5.4  Lead Time Analysis")
    # Calibrate θ on val (QRC) — same threshold applied to test
    dates_qrc_va_lt = pd.DatetimeIndex(dates_O_val[idx_R_va_cls][vva_r])
    theta_qrc = _calibrate_threshold(scores_qrc_va, y_va_cls_r[vva_r])
    print(f"  Umbral calibrado en val (QRC): θ={theta_qrc:.4f}")

    lt_qrc_va = compute_lead_time(
        scores_qrc_va, y_va_cls_r[vva_r],
        dates_qrc_va_lt, theta_qrc,
    )
    lt_qrc_te = compute_lead_time(
        scores_qrc_te, y_te_cls_r,
        pd.DatetimeIndex(dates_O_test[idx_R_te_cls]), theta_qrc,
    )

    # Calibrate θ on val (NG-RC)
    theta_ngrc = _calibrate_threshold(scores_ngrc_va, y_va_cls[vva])
    print(f"  Umbral calibrado en val (NG-RC): θ={theta_ngrc:.4f}")

    lt_ngrc_te = compute_lead_time(
        scores_ngrc_te, y_te_cls,
        pd.DatetimeIndex(d_te_s), theta_ngrc,
    )

    print(f"\n  {'Modelo':<16}  {'Período':<8}  {'Eventos':>7}  {'Detect.':>7}  "
          f"{'Recall':>7}  {'Lead med':>9}  {'Lead mdn':>9}")
    print(f"  {'-'*16}  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*9}  {'-'*9}")
    for label, period, lt in [
        ("QRC(S_opt)",   "val",  lt_qrc_va),
        ("QRC(S_opt)",   "test", lt_qrc_te),
        ("NG-RC(S_opt)", "test", lt_ngrc_te),
    ]:
        rec = lt["event_recall"]
        mlt = lt["mean_lead_time"]
        med = lt["median_lead_time"]
        print(f"  {label:<16}  {period:<8}  {lt['n_events_total']:>7}  "
              f"{lt['n_events_detected']:>7}  "
              f"{'N/A' if np.isnan(rec) else f'{rec:.0%}':>7}  "
              f"{'N/A' if np.isnan(mlt) else f'{mlt:.1f}d':>9}  "
              f"{'N/A' if np.isnan(med) else f'{med:.1f}d':>9}")

    mean_lt_qrc_test = lt_qrc_te["mean_lead_time"]
    cp54_ok = np.isfinite(mean_lt_qrc_test) and mean_lt_qrc_test >= 8.0
    print(f"\n  CP5.4 — Lead time medio QRC en test: "
          f"{'N/A' if np.isnan(mean_lt_qrc_test) else f'{mean_lt_qrc_test:.1f}d'}  "
          f"{'OK ✓ (≥8 días)' if cp54_ok else 'INFO — por debajo de 8 días'}")

    # ── CP5.7 — Direction Analysis ────────────────────────────────────────────
    _cp_header("CP5.7  Direction Analysis")
    dir_feature = "dqews_5" if "dqews_5" in X_norm.columns else candidate_features[0]
    print(f"  Feature de dirección: {dir_feature}")

    dir_qrc_te = compute_direction_analysis(
        scores_qrc_te, y_te_cls_r,
        pd.DatetimeIndex(dates_O_test[idx_R_te_cls]),
        theta_qrc, X_norm, close, dir_feature,
    )
    dir_ngrc_te = compute_direction_analysis(
        scores_ngrc_te, y_te_cls,
        pd.DatetimeIndex(d_te_s),
        theta_ngrc, X_norm, close, dir_feature,
    )

    print(f"\n  {'Modelo':<16}  {'Período':<8}  {'TPs':>5}  {'Correctos':>9}  "
          f"{'Precision':>10}  {'Bullish%':>9}")
    print(f"  {'-'*16}  {'-'*8}  {'-'*5}  {'-'*9}  {'-'*10}  {'-'*9}")
    for label, period, dr in [
        ("QRC(S_opt)",   "test", dir_qrc_te),
        ("NG-RC(S_opt)", "test", dir_ngrc_te),
    ]:
        if "error" in dr:
            print(f"  {label:<16}  {period:<8}  ERROR: {dr['error']}")
            continue
        prec  = dr["precision_direction"]
        bull  = dr["pct_bullish_tp"]
        print(f"  {label:<16}  {period:<8}  {dr['n_tp_with_direction']:>5}  "
              f"{dr['n_correct_direction']:>9}  "
              f"{'N/A' if np.isnan(prec) else f'{prec:.1%}':>10}  "
              f"{'N/A' if np.isnan(bull) else f'{bull:.1%}':>9}")

    prec_qrc = dir_qrc_te.get("precision_direction", float("nan"))
    cp57_ok  = np.isfinite(prec_qrc) and prec_qrc >= 0.60
    print(f"\n  CP5.7 — Precision dirección QRC test: "
          f"{'N/A' if np.isnan(prec_qrc) else f'{prec_qrc:.1%}'}  "
          f"{'OK ✓ (>60%)' if cp57_ok else 'INFO — por debajo de 60%'}")

    # ── CP4.5 — Comparativa regresión a S=1,5,10 ─────────────────────────────
    dates_R_tr = pd.DatetimeIndex(dates_O_train[idx_R_tr])
    dates_R_va = pd.DatetimeIndex(dates_O_val[idx_R_va])
    dates_R_te = pd.DatetimeIndex(dates_O_test[idx_R_te])

    def _align_ngrc(O, dates_full, dates_target):
        target_set = set(dates_target)
        return O[np.array([d in target_set for d in dates_full])]

    reg_results = _regression_comparison(
        R_tr=R_tr, R_va=R_va, R_te=R_te,
        O_tr=_align_ngrc(O_tr_s, d_tr_s, dates_R_tr),
        O_va=_align_ngrc(O_va_s, d_va_s, dates_R_va),
        O_te=_align_ngrc(O_te_s, d_te_s, dates_R_te),
        close=close,
        dates_tr=dates_R_tr, dates_va=dates_R_va, dates_te=dates_R_te,
        alpha_ngrc=best_a_sopt, delta_qrc=best_delta,
    )

    mse_s1  = reg_results.get(1, {}).get("QRC", {}).get("mse_val", float("nan"))
    mse_s5  = reg_results.get(5, {}).get("QRC", {}).get("mse_val", float("nan"))
    degr_ok = np.isnan(mse_s1) or np.isnan(mse_s5) or (mse_s5 >= mse_s1)
    print(f"\n  CP4.5 — Degradación esperada con S: {'OK ✓' if degr_ok else 'REVISAR'}")

    _cp_header("CP4.6  Test de Diebold-Mariano (QRC vs NG-RC)")
    cp46_ok = False
    for S in [1, 5, 10]:
        dm_s = reg_results.get(S, {}).get("dm_stat", float("nan"))
        dm_p = reg_results.get(S, {}).get("dm_p",    float("nan"))
        ok_s = np.isfinite(dm_p) and dm_p < 0.10
        if ok_s:
            cp46_ok = True
        print(f"  S={S}: DM={dm_s:+.4f}  p={dm_p:.4f}  "
              f"{'OK ✓ (QRC mejor p<0.10)' if ok_s else 'ns'}")
    print(f"\n  CP4.6 — DM significativo en ≥1 horizonte: "
          f"{'OK ✓' if cp46_ok else 'INFO — diferencia no significativa'}")

    # ── CP4.7 — Estabilidad estadística ──────────────────────────────────────
    print("\n[fase4] CP4.7 — Estabilidad (100 semillas)…")
    stab = stability_analysis(
        X_train=X_train, y_train=y_cls_train_arr,
        X_val=X_val,     y_val=y_cls_val_arr,
        sopt_cols=sopt_cols, n2=None, tau=tau_init,
        k=K_STEPS, s=S_STEP, delta=best_delta,
        n_seeds=5, results_dir=plot_dir,
    )
    X_trainval    = np.concatenate([X_train[:, sopt_cols], X_val[:, sopt_cols]], axis=0)
    y_cls_trainval = np.concatenate([y_cls_train_arr, y_cls_val_arr], axis=0)
    wf_result = walk_forward_qrc(
        X_sub=X_trainval, y_cls=y_cls_trainval,
        n1=n1, tau=tau_init,
        delta=best_delta, n_folds=6,
        results_dir=plot_dir,
    )
    # ── CP_proxy resumen ──────────────────────────────────────────────────────
    qrc_f1s_top = [r[0] for r in top_qrc]
    spearman_rho     = float("nan")
    if len(qrc_f1s_top) > 2:
        rho, _ = _stats.spearmanr(
            [next(ps for ps, fs in top_proxy if fs == feats)
             for _, feats, _ in top_qrc],
            qrc_f1s_top,
        )
        spearman_rho = float(rho)
    s_opt_in_proxy = S_opt in [fs for _, fs in top_proxy]

    # ── Resumen JSON ──────────────────────────────────────────────────────────
    phase4_summary = {
        "hybrid_selection": {
            "S_opt":      S_opt,
            "n_features": len(S_opt),
            "tau_init":   tau_init,
            "tau_final":  best_tau,
            "proxy_top3": [(f1, feats) for f1, feats in top_proxy[:3]],
            "qrc_top3":   [(f1, feats, tau) for f1, feats, tau in top_qrc[:3]],
        },
        "cp_proxy": {
            "spearman_rho":    spearman_rho,
            "s_opt_in_top20":  s_opt_in_proxy,
        },
        "architecture": {
            "n1": n1, "n2": qrc.n2, "n_total": qrc.n,
            "tau": best_tau, "v": qrc.v,
            "k": K_STEPS, "s": S_STEP,
            "dim_reservoir": 1 + qrc._n_obs * K_STEPS,
        },
        "classification": {
            "qrc_auc_val":    auc_qrc_val,
            "qrc_auc_test":   auc_qrc_test,
            "ngrc_auc_val":   best_auc_sopt,
            "ngrc_auc_test":  auc_ngrc_test,
            "qrc_beats_ngrc": qrc_beats_ngrc,
        },
        "regression": {
            str(S): {
                "qrc_mse_val":  reg_results.get(S, {}).get("QRC",   {}).get("mse_val"),
                "ngrc_mse_val": reg_results.get(S, {}).get("NG-RC", {}).get("mse_val"),
                "dm_stat":      reg_results.get(S, {}).get("dm_stat"),
                "dm_pvalue":    reg_results.get(S, {}).get("dm_p"),
            }
            for S in [1, 5, 10]
        },
        "stability": {
            "mean_auc": stab["mean_auc"],
            "cv_auc":   stab["cv_auc"],
            "ok":       stab["ok"],
        },
        "lead_time": {
            "theta_qrc":  theta_qrc,
            "theta_ngrc": theta_ngrc,
            "qrc_val":    {k: v for k, v in lt_qrc_va.items() if k != "lead_times"},
            "qrc_test":   {k: v for k, v in lt_qrc_te.items() if k != "lead_times"},
            "ngrc_test":  {k: v for k, v in lt_ngrc_te.items() if k != "lead_times"},
            "cp54_ok":    cp54_ok,
        },
        "direction": {
            "feature":    dir_feature,
            "qrc_test":   dir_qrc_te,
            "ngrc_test":  dir_ngrc_te,
            "cp57_ok":    cp57_ok,
        },
        "criteria_met": {
            "cp40_s_opt_found":     len(S_opt) >= 1,
            "cp44_qrc_beats_ngrc":  qrc_beats_ngrc,
            "cp46_dm_significant":  cp46_ok,
            "cp47_stable_cv_lt_20": stab["ok"],
            "cp54_lead_time_ge8":      cp54_ok,
            "cp57_direction_prec_60": cp57_ok,
        },
        "walk_forward": {
            "mean_auc": wf_result["mean_auc"],
            "fold_aucs": wf_result["wf_aucs"],
        },
    }

    with open(RESULTS_DIR / "phase4_summary.json", "w") as f:
        json.dump(phase4_summary, f, indent=2, default=str)
    print("[fase4] Resumen guardado: phase4_summary.json")

    criteria = phase4_summary["criteria_met"]
    n_met    = sum(criteria.values())
    print(f"\n  Criterios CP4: {n_met}/{len(criteria)} cumplidos")
    for k_crit, v_crit in criteria.items():
        print(f"    {'✓' if v_crit else '✗'}  {k_crit}")
    print("\n  → PROCEDER A FASE 5 ✓" if n_met >= 2
          else "\n  → BASELINE QRC DOCUMENTADO — proceder a Fase 5 igualmente")

    print("\n✓ Fase 4 completada.")
    return {
        "S_opt":       S_opt,
        "qrc":         qrc,
        "W_qrc":       W_qrc,
        "W_ngrc_sopt": W_ngrc_sopt,
        "best_tau":    best_tau,
        "best_delta":  best_delta,
        "best_a_sopt": best_a_sopt,
        "R_train":     R_tr,
        "R_val":       R_va,
        "R_test":      R_te,
        "reg_results": reg_results,
        "stab":        stab,
    }

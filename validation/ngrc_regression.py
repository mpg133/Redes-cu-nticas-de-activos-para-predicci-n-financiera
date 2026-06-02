"""validation/ngrc_regression.py — CP3.2, CP3.3, CP3.4: regresión NG-RC."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.ngrc import build_observation_matrix, train_ngrc, predict_ngrc, select_alpha
from models.baselines import naive_forecast


def build_regression_targets(
    close: pd.DataFrame,
    dates: pd.DatetimeIndex,
    reference_ticker: str = "QQQ",
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """Retorno logarítmico log(P(t+S)/P(t)) para cada horizonte S."""
    if horizons is None:
        horizons = [1, 5, 10]

    log_p = np.log(close[reference_ticker]).reindex(dates)
    targets = {f"ret_S{s}": log_p.shift(-s) - log_p for s in horizons}
    df = pd.DataFrame(targets, index=dates)
    n_valid = df.dropna().shape[0]
    print(f"[ngrc] Targets regresión: {len(horizons)} horizontes, "
          f"{n_valid}/{len(df)} filas válidas")
    return df


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray | None = None,
    label: str = "",
) -> dict:
    """MSE y R² para las predicciones de regresión."""
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[valid]
    yp = y_pred[valid]

    mse   = float(np.mean((yt - yp) ** 2))
    var_y = float(np.var(yt))
    r2    = float(1.0 - mse / var_y) if var_y > 1e-12 else float("nan")

    result = {"mse": mse, "r2": r2, "mse_naive": None, "mse_ratio": None}

    if y_naive is not None:
        valid_n   = ~np.isnan(y_true) & ~np.isnan(y_naive)
        mse_naive = float(np.mean((y_true[valid_n] - y_naive[valid_n]) ** 2))
        ratio     = mse / mse_naive if mse_naive > 0 else float("nan")
        result["mse_naive"] = mse_naive
        result["mse_ratio"] = ratio

    if label:
        ratio_str = (f"  ratio vs naive={result['mse_ratio']:.3f}"
                     if result["mse_ratio"] is not None else "")
        print(f"  {label:<14}  MSE={mse:.6f}  R²={r2:+.4f}{ratio_str}")

    return result


def run_regression_phase(
    O_train: np.ndarray,
    O_val: np.ndarray,
    targets_train: pd.DataFrame,
    targets_val: pd.DataFrame,
    dates_train: pd.DatetimeIndex,
    dates_val: pd.DatetimeIndex,
    close: pd.DataFrame,
    reference_ticker: str = "QQQ",
    alphas: list[float] | None = None,
) -> dict:
    """Selección α → train → evaluación CP3.2 (R²>0) y CP3.3 (MSE<naive)."""
    print(f"\n── CP3.2 / CP3.3  Regresión NG-RC ─────────────────────────────────────")
    print(f"  Train: {len(dates_train)} días  |  Val: {len(dates_val)} días")

    horizons = [1, 5, 10]
    results  = {}
    models   = {}

    print(f"  {'Horizonte':<14}  {'MSE':>10}  {'R²':>8}  "
          f"{'MSE naive':>10}  {'ratio':>7}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*7}")

    any_r2_positive = False
    any_mse_better  = False

    for s in horizons:
        col  = f"ret_S{s}"
        y_tr = targets_train[col].reindex(dates_train).to_numpy()
        y_va = targets_val[col].reindex(dates_val).to_numpy()

        valid_tr = ~np.isnan(y_tr)
        valid_va = ~np.isnan(y_va)

        if valid_tr.sum() < 30 or valid_va.sum() < 10:
            print(f"  ret_S{s}: datos insuficientes, saltando")
            continue

        best_a, _ = select_alpha(
            O_train[valid_tr], y_tr[valid_tr],
            O_val[valid_va],   y_va[valid_va],
            alphas=alphas, metric="mse",
        )
        W = train_ngrc(O_train[valid_tr], y_tr[valid_tr], alpha=best_a)
        models[col] = {"W_out": W, "alpha": best_a}

        y_pred_va  = predict_ngrc(O_val, W)
        y_naive_va = naive_forecast(targets_val[col].reindex(dates_val).to_numpy())

        metrics = evaluate_regression(y_va, y_pred_va, y_naive=y_naive_va,
                                      label=f"ret_S{s}")
        results[col] = {**metrics, "alpha": best_a}

        if metrics["r2"] is not None and metrics["r2"] > 0:
            any_r2_positive = True
        if metrics["mse_ratio"] is not None and metrics["mse_ratio"] < 1.0:
            any_mse_better = True

    print(f"\n  CP3.2 — R² > 0 en algún horizonte: "
          f"{'OK ✓' if any_r2_positive else 'REVISAR — ningún R² positivo'}")
    print(f"  CP3.3 — MSE < naive en algún horizonte: "
          f"{'OK ✓' if any_mse_better else 'REVISAR — NG-RC no mejora el naive'}")

    results["_models"] = models
    return results


def check_train_loss_vs_k(
    X_norm: pd.DataFrame,
    feature_cols: list[str],
    targets: pd.DataFrame,
    train_mask: pd.Series,
    alpha: float = 1e-4,
    k_values: list[int] | None = None,
    results_dir: Path | None = None,
) -> dict:
    """CP3.4: train loss (S=5) debe decrecer al aumentar k."""
    if k_values is None:
        k_values = [1, 2, 3, 4, 5]

    print(f"\n── CP3.4  Train loss vs k ───────────────────────────────────────────────")
    print(f"  {'k':>4}  {'dim_total':>12}  {'MSE train (S=5)':>18}")
    print(f"  {'-'*4}  {'-'*12}  {'-'*18}")

    results_k   = {}
    prev_mse    = float("inf")
    monotone    = True
    train_dates = set(X_norm[train_mask].index)

    for k in k_values:
        O, dates_O = build_observation_matrix(X_norm, k=k, s=1,
                                               feature_cols=feature_cols)
        if len(O) < 10:
            continue

        y_full   = targets["ret_S5"].reindex(dates_O).to_numpy()
        in_train = np.array([d in train_dates for d in dates_O])
        mask     = ~np.isnan(y_full) & in_train

        if mask.sum() < 10:
            continue

        W   = train_ngrc(O[mask], y_full[mask], alpha=alpha)
        mse = float(np.mean((y_full[mask] - predict_ngrc(O[mask], W)) ** 2))
        results_k[k] = mse

        print(f"  {k:>4}  {O.shape[1]:>12}  {mse:>18.6f}")

        if mse > prev_mse * 1.05:   # 5% de tolerancia para variaciones menores
            monotone = False
        prev_mse = mse

    print(f"\n  CP3.4 — Train loss decae con k:  "
          f"{'OK ✓' if monotone else 'REVISAR — loss no monótona con k'}")

    if results_dir is not None:
        _plot_train_loss_vs_k(results_k, results_dir)

    return results_k


def _plot_train_loss_vs_k(results_k: dict, results_dir: Path) -> None:
    """Gráfica de train loss vs k (CP3.4)."""
    ks   = sorted(results_k.keys())
    mses = [results_k[k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, mses, "o-", color="#2980b9", linewidth=2, markersize=7)
    ax.set_xlabel("Pasos de historia k", fontsize=9)
    ax.set_ylabel("MSE train (horizonte S=5)", fontsize=9)
    ax.set_title("CP3.4 — Train loss vs k en NG-RC", fontsize=10)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    fname = results_dir / "ngrc_train_loss_vs_k.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")


def plot_ngrc_regression(
    dates_val: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon: int,
    results_dir: Path,
) -> None:
    """Gráfica de regresión: serie temporal y scatter real vs predicho."""
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    x     = y_true[valid]
    y     = y_pred[valid]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    t_valid = np.array(dates_val)[valid]
    ax.plot(t_valid, x, label="Real",  color="#2c3e50", linewidth=0.8, alpha=0.8)
    ax.plot(t_valid, y, label="NG-RC", color="#e74c3c", linewidth=0.8, alpha=0.8)
    ax.set_title(f"Regresión S={horizon} — Validación", fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=7)

    ax = axes[1]
    ax.scatter(x, y, alpha=0.3, s=10, color="#2980b9")
    lim = max(abs(x).max(), abs(y).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.8, label="y=x")
    r2 = float(1 - np.mean((x - y) ** 2) / np.var(x)) if np.var(x) > 0 else float("nan")
    ax.set_title(f"Scatter real vs predicho  (R²={r2:.3f})", fontsize=10)
    ax.set_xlabel("Real", fontsize=8)
    ax.set_ylabel("Predicho", fontsize=8)
    ax.tick_params(labelsize=7)

    plt.tight_layout()
    fname = results_dir / f"ngrc_regression_S{horizon}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")

"""validation/ngrc_classification.py — CP3.5, CP3.6: clasificación NG-RC."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.ngrc import train_ngrc, predict_ngrc, select_alpha


def build_classification_targets(
    clusters: list[dict],
    dates: pd.DatetimeIndex,
    lead_min: int = 8,
    lead_max: int = 12,
) -> pd.Series:
    """Etiqueta binaria: evento en [t+lead_min, t+lead_max] días."""
    y_cls = pd.Series(0, index=dates, dtype=int)

    for cluster in clusters:
        peak     = pd.Timestamp(cluster["peak_date"])
        peak_loc = dates.searchsorted(peak)
        if peak_loc >= len(dates):
            continue
        for offset in range(lead_min, lead_max + 1):
            t_idx = peak_loc - offset
            if 0 <= t_idx < len(dates):
                y_cls.iloc[t_idx] = 1

    n_pos   = int(y_cls.sum())
    n_total = len(y_cls)
    print(f"[ngrc] Targets clasificación: {n_pos}/{n_total} positivos "
          f"({n_pos/n_total:.1%})  [lead {lead_min}–{lead_max} d]")
    return y_cls


def calibrate_threshold(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Umbral θ que maximiza F1 en validación."""
    valid  = ~np.isnan(scores_val)
    scores = scores_val[valid]
    y      = y_val[valid]

    if thresholds is None:
        lo         = float(np.percentile(scores, 50))
        hi         = float(np.percentile(scores, 99))
        thresholds = np.linspace(lo, hi, 50)

    records = []
    for theta in thresholds:
        pred = (scores >= theta).astype(int)
        tp   = int(np.sum((pred == 1) & (y == 1)))
        fp   = int(np.sum((pred == 1) & (y == 0)))
        fn   = int(np.sum((pred == 0) & (y == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        records.append({"theta": float(theta), "precision": prec,
                         "recall": rec, "f1": f1})

    results_df = pd.DataFrame(records)
    best_idx   = results_df["f1"].idxmax()
    best_theta = float(results_df.loc[best_idx, "theta"])
    best       = results_df.loc[best_idx]

    print(f"\n[ngrc] Calibración umbral (val):  "
          f"θ={best_theta:.4f}  F1={best['f1']:.4f}  "
          f"P={best['precision']:.4f}  R={best['recall']:.4f}")

    return best_theta, results_df


def compute_lead_times(
    scores: np.ndarray,
    dates: pd.DatetimeIndex,
    clusters: list[dict],
    theta: float,
) -> list[int]:
    """Lead time (días hábiles) entre primera alarma y pico del evento."""
    lead_times  = []
    date_to_idx = {d: i for i, d in enumerate(dates)}

    for cluster in clusters:
        peak = pd.Timestamp(cluster["peak_date"])
        if peak not in date_to_idx:
            locs = dates.searchsorted(peak)
            if locs >= len(dates):
                continue
            peak = dates[locs]

        peak_idx     = date_to_idx[peak]
        window_start = max(0, peak_idx - 20)
        first_alarm  = None

        for t in range(window_start, peak_idx):
            if not np.isnan(scores[t]) and scores[t] >= theta:
                first_alarm = t
                break

        if first_alarm is not None:
            lead_times.append(peak_idx - first_alarm)

    return lead_times


def evaluate_classification(
    scores_val: np.ndarray,
    scores_test: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    dates_val: pd.DatetimeIndex,
    dates_test: pd.DatetimeIndex,
    clusters: list[dict],
    baseline_metrics: dict,
    theta: float | None = None,
) -> dict:
    """F1, AUC-ROC, lead times + CP3.5 (F1>baseline) y CP3.6 (lead>5 d)."""
    if theta is None:
        theta, _ = calibrate_threshold(scores_val, y_val)

    def _binary_metrics(scores, y):
        valid = ~np.isnan(scores)
        s  = scores[valid]
        yt = y[valid]
        pred = (s >= theta).astype(int)
        tp   = int(np.sum((pred == 1) & (yt == 1)))
        fp   = int(np.sum((pred == 1) & (yt == 0)))
        fn   = int(np.sum((pred == 0) & (yt == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1,
                "accuracy": float(np.mean(pred == yt)),
                "tp": tp, "fp": fp, "fn": fn}

    # AUC por trapecios — función local para no depender de _auc_score de checks
    def _auc_roc(scores, y):
        valid = ~np.isnan(scores)
        s  = scores[valid]
        yt = y[valid]
        pos = yt.sum(); neg = len(yt) - pos
        if pos == 0 or neg == 0:
            return float("nan")
        tprs, fprs = [0.0], [0.0]
        for th in np.unique(s)[::-1]:
            pred = (s >= th).astype(int)
            tprs.append(int(np.sum((pred == 1) & (yt == 1))) / pos)
            fprs.append(int(np.sum((pred == 1) & (yt == 0))) / neg)
        tprs.append(1.0); fprs.append(1.0)
        return float(np.trapezoid(tprs, fprs))

    val_metrics  = _binary_metrics(scores_val,  y_val)
    test_metrics = _binary_metrics(scores_test, y_test)
    auc_val      = _auc_roc(scores_val,  y_val)
    auc_test     = _auc_roc(scores_test, y_test)

    all_dates    = pd.DatetimeIndex(list(dates_val) + list(dates_test))
    all_scores   = np.concatenate([scores_val, scores_test])
    test_clusters = [c for c in clusters
                     if pd.Timestamp(c["peak_date"]) in set(dates_test)]
    lead_times   = compute_lead_times(all_scores, all_dates, test_clusters, theta)
    mean_lead    = float(np.mean(lead_times)) if lead_times else 0.0

    print(f"\n── CP3.5 / CP3.6  Clasificación NG-RC ──────────────────────────────────")
    print(f"  Umbral θ={theta:.4f}  (calibrado en val)")
    print(f"\n  {'Período':<10}  {'F1':>7}  {'Prec':>7}  {'Rec':>7}  {'AUC':>7}")
    print(f"  {'-'*10}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}")
    print(f"  {'Val':<10}  {val_metrics['f1']:>7.4f}  "
          f"{val_metrics['precision']:>7.4f}  {val_metrics['recall']:>7.4f}  "
          f"{auc_val:>7.4f}")
    print(f"  {'Test':<10}  {test_metrics['f1']:>7.4f}  "
          f"{test_metrics['precision']:>7.4f}  {test_metrics['recall']:>7.4f}  "
          f"{auc_test:>7.4f}")

    f1_base  = baseline_metrics.get("f1_base", 0.0)
    cp35_ok  = val_metrics["f1"] > f1_base
    cp36_ok  = mean_lead > 5.0
    print(f"\n  CP3.5 — F1_val={val_metrics['f1']:.4f} > baseline={f1_base:.4f}:  "
          f"{'OK ✓' if cp35_ok else 'REVISAR'}")
    print(f"  CP3.6 — Lead time medio: {mean_lead:.1f} d  "
          f"(detectados: {len(lead_times)})  "
          f"{'OK ✓' if cp36_ok else 'REVISAR — objetivo >5 días'}")

    return {
        "val": val_metrics, "test": test_metrics,
        "auc_val": auc_val, "auc_test": auc_test,
        "theta": theta, "lead_times": lead_times, "mean_lead": mean_lead,
    }


def run_classification_phase(
    O_train: np.ndarray,
    O_val: np.ndarray,
    O_test: np.ndarray,
    y_cls_train: np.ndarray,
    y_cls_val: np.ndarray,
    y_cls_test: np.ndarray,
    dates_train: pd.DatetimeIndex,
    dates_val: pd.DatetimeIndex,
    dates_test: pd.DatetimeIndex,
    clusters: list[dict],
    baseline_metrics: dict,
    alphas: list[float] | None = None,
) -> dict:
    """α → train → calibrar θ → evaluar clasificación completa."""
    print(f"\n── Clasificación NG-RC ─────────────────────────────────────────────────")
    print(f"  Train: {len(dates_train)} d  |  Val: {len(dates_val)} d  |  "
          f"Test: {len(dates_test)} d")

    valid_tr = ~np.isnan(y_cls_train.astype(float))
    valid_va = ~np.isnan(y_cls_val.astype(float))
    valid_te = ~np.isnan(y_cls_test.astype(float))

    best_a, _ = select_alpha(
        O_train[valid_tr], y_cls_train[valid_tr].astype(float),
        O_val[valid_va],   y_cls_val[valid_va].astype(float),
        alphas=alphas, metric="f1",
    )
    W = train_ngrc(O_train[valid_tr], y_cls_train[valid_tr].astype(float),
                   alpha=best_a)

    scores_val  = predict_ngrc(O_val,  W)
    scores_test = predict_ngrc(O_test, W)

    cls_metrics = evaluate_classification(
        scores_val=scores_val,
        scores_test=scores_test,
        y_val=y_cls_val[valid_va].astype(float),
        y_test=y_cls_test[valid_te].astype(float),
        dates_val=dates_val[valid_va],
        dates_test=dates_test[valid_te],
        clusters=clusters,
        baseline_metrics=baseline_metrics,
    )

    cls_metrics["W_out"]       = W
    cls_metrics["alpha"]       = best_a
    cls_metrics["scores_val"]  = scores_val
    cls_metrics["scores_test"] = scores_test
    return cls_metrics


def plot_classification_scores(
    dates_val: pd.DatetimeIndex,
    dates_test: pd.DatetimeIndex,
    scores_val: np.ndarray,
    scores_test: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    theta: float,
    clusters: list[dict],
    results_dir: Path,
) -> None:
    """Puntuaciones de clasificación con eventos marcados."""
    all_dates  = list(dates_val) + list(dates_test)
    all_scores = np.concatenate([scores_val, scores_test])

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot([all_dates[i] for i in range(len(dates_val))],
            all_scores[:len(dates_val)],
            color="#2980b9", linewidth=0.8, alpha=0.8, label="Val score")
    ax.plot([all_dates[i] for i in range(len(dates_val), len(all_dates))],
            all_scores[len(dates_val):],
            color="#e74c3c", linewidth=0.8, alpha=0.8, label="Test score")
    ax.axhline(theta, color="black", linestyle="--", linewidth=1.0,
               label=f"θ={theta:.3f}")
    for cluster in clusters:
        peak      = pd.Timestamp(cluster["peak_date"])
        direction = cluster.get("direction", 0)
        ax.axvline(peak, color="#27ae60" if direction > 0 else "#c0392b",
                   alpha=0.5, linewidth=1.5)
    ax.set_title("NG-RC — Puntuaciones clasificación (val + test)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.tick_params(labelsize=7)
    plt.tight_layout()

    fname = results_dir / "ngrc_classification_scores.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")


def plot_lead_time_histogram(
    lead_times: list[int],
    results_dir: Path,
) -> None:
    """Histograma de lead times en test."""
    if not lead_times:
        print("[plot] Sin eventos detectados en test — histograma omitido")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = range(0, max(lead_times) + 3)
    ax.hist(lead_times, bins=bins, color="#2980b9", edgecolor="white",
            linewidth=0.5, alpha=0.85)
    ax.axvline(5, color="#c0392b", linestyle="--", linewidth=1.2,
               label="Mínimo CP3.6 (5 días)")
    ax.axvline(np.mean(lead_times), color="#27ae60", linestyle="-",
               linewidth=1.5, label=f"Media = {np.mean(lead_times):.1f} días")
    ax.set_xlabel("Lead time (días hábiles)", fontsize=9)
    ax.set_ylabel("Número de eventos", fontsize=9)
    ax.set_title("CP3.6 — Lead time de detección (test)", fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    fname = results_dir / "ngrc_lead_times.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Guardado: {fname}")

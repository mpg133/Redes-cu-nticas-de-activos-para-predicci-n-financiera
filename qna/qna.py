"""
qna/qna.py — Sistema QNA: matriz de densidad, ERI y QEWS.

Formalismo (Gong, Sharma, Medda 2025):

    ρ(t) = (1/M) Σ_{i,τ} |ψᵢ(τ)⟩⟨ψᵢ(τ)|    [4×4]
        donde la suma recorre N activos × 60 días de la ventana
        M = N × window

    ERI(t) = 1 - Tr(ρ(t)²)    ∈ (0, 1 - 1/d)  con d=4

    QEWS(t) = (ERI(t) - μ_ERI(t)) / σ_ERI(t)
        μ, σ calculados sobre la ventana de 252 días que PRECEDE a t (sin look-ahead)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Bloque de construcción: una sola matriz de densidad ──────────────────────

def _density_matrix(psi_window: np.ndarray) -> np.ndarray:
    """ρ para una ventana de estados.

    Parameters
    ----------
    psi_window : np.ndarray, shape [W, N, 4]
        Estados normalizados de W días × N activos.

    Returns
    -------
    rho : np.ndarray, shape [4, 4]
    """
    W, N, d = psi_window.shape
    M = W * N
    psi_flat = psi_window.reshape(M, d)    # [M, 4]

    # Excluir estados con norma cero (vectores nulos por falta de datos)
    norms_sq = (psi_flat ** 2).sum(axis=1)
    mask = norms_sq > 1e-24
    psi_valid = psi_flat[mask]
    M_eff = len(psi_valid)

    if M_eff == 0:
        return np.full((d, d), np.nan)

    rho = (psi_valid.T @ psi_valid) / M_eff   # [4, 4]
    return rho


# ── Serie temporal de ERI ─────────────────────────────────────────────────────

def compute_eri(psi: np.ndarray, window: int = 60) -> np.ndarray:
    """Calcula ERI(t) para cada fecha.

    Parameters
    ----------
    psi    : np.ndarray, shape [T, N, 4]
    window : int   Ventana rodante en días. Default: 60.

    Returns
    -------
    eri : np.ndarray, shape [T]   — NaN para t < window
    """
    T = psi.shape[0]
    eri = np.full(T, np.nan)

    for t in range(window, T):
        rho = _density_matrix(psi[t - window : t])
        if np.isnan(rho).any():
            continue
        # Tr(ρ²) = ||ρ||²_F  para ρ simétrica real = Σᵢⱼ ρᵢⱼ²
        purity = (rho ** 2).sum()
        eri[t] = 1.0 - purity

    return eri


# ── QEWS ─────────────────────────────────────────────────────────────────────

def compute_qews(eri: np.ndarray, norm_window: int = 252) -> np.ndarray:
    """QEWS(t) = (ERI(t) - μ) / σ   con μ, σ sobre la ventana de norm_window días
    ANTERIORES a t (sin look-ahead).

    Parameters
    ----------
    eri         : np.ndarray, shape [T]
    norm_window : int   Ventana de normalización. Default: 252 (≈1 año hábil).

    Returns
    -------
    qews : np.ndarray, shape [T]   — NaN durante el warm-up
    """
    s = pd.Series(eri)

    # rolling(n).mean() en t incluye t; .shift(1) lo desplaza un paso atrás
    # → la ventana queda [t-norm_window, t-1] (252 valores anteriores a t)
    mu  = s.rolling(norm_window, min_periods=norm_window).mean().shift(1).to_numpy()
    sigma = s.rolling(norm_window, min_periods=norm_window).std(ddof=1).shift(1).to_numpy()

    qews = np.where(
        np.isfinite(sigma) & (sigma > 1e-12),
        (eri - mu) / sigma,
        np.nan,
    )
    return qews


# ── Eigenvalores de ρ(t) ─────────────────────────────────────────────────────

def compute_rho_eigenvalues(psi: np.ndarray, window: int = 60,
                             k: int = 3) -> np.ndarray:
    """Devuelve los k eigenvalores más grandes de ρ(t) para cada fecha.

    Parameters
    ----------
    psi    : np.ndarray, shape [T, N, 4]
    window : int   Ventana rodante. Default: 60.
    k      : int   Número de eigenvalores a devolver. Default: 3.

    Returns
    -------
    eigvals : np.ndarray, shape [T, k]  — NaN para t < window.
              Ordenados de mayor a menor (λ₁ ≥ λ₂ ≥ λ₃).
    """
    T = psi.shape[0]
    eigvals = np.full((T, k), np.nan)

    for t in range(window, T):
        rho = _density_matrix(psi[t - window : t])
        if np.isnan(rho).any():
            continue
        lam = np.linalg.eigvalsh(rho)        # ordenados ascendente
        lam_desc = lam[::-1]                 # mayor primero
        eigvals[t, :] = lam_desc[:k]

    return eigvals


# ── Detección de eventos ──────────────────────────────────────────────────────

def detect_events(qews: np.ndarray, threshold: float = 2.15) -> np.ndarray:
    """Máscara booleana: True en días donde QEWS supera el umbral.

    Con threshold=2.15 sobre el NASDAQ-100 (2015-2026) se detectan ~55 días.
    """
    return np.asarray(
        np.where(np.isfinite(qews), qews > threshold, False),
        dtype=bool,
    )


# ── Utilidades de verificación (CP1.1 – CP1.6) ───────────────────────────────

def verify_density_matrix(psi: np.ndarray, window: int = 60,
                           sample_dates: int = 10) -> dict:
    """Comprueba propiedades de ρ en una muestra de fechas aleatorias.

    Returns dict con claves 'trace_ok', 'eigenvalues_ok', 'symmetric_ok'.
    """
    T = psi.shape[0]
    rng = np.random.default_rng(42)
    indices = rng.choice(range(window, T), size=min(sample_dates, T - window),
                         replace=False)

    results = {"trace_ok": True, "eigenvalues_ok": True, "symmetric_ok": True,
               "details": []}

    for idx in sorted(indices):
        rho = _density_matrix(psi[idx - window : idx])
        trace = np.trace(rho)
        eigvals = np.linalg.eigvalsh(rho)
        is_symmetric = np.allclose(rho, rho.T, atol=1e-10)

        trace_ok    = abs(trace - 1.0) < 1e-8
        eigvals_ok  = bool((eigvals >= -1e-10).all())

        results["details"].append({
            "t": idx, "trace": float(trace),
            "min_eigval": float(eigvals.min()),
            "symmetric": is_symmetric,
        })

        if not trace_ok:
            results["trace_ok"] = False
        if not eigvals_ok:
            results["eigenvalues_ok"] = False
        if not is_symmetric:
            results["symmetric_ok"] = False

    return results
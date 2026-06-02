"""models/qrc.py — Fase 4: Quantum Reservoir Computer (QRC).

Arquitectura basada en Li, Mukhopadhyay, Bayat, Habibnia (2026).

    H = Σᵢ<ⱼ Jᵢⱼ XᵢXⱼ + v Σᵢ Zᵢ   (Hamiltoniano de Ising, all-to-all)
    U(τ) = exp(-i H τ)              (operador de evolución unitario)
    R_Y(θ) = [[cos(θ/2), -sin(θ/2)],
              [sin(θ/2),  cos(θ/2)]]  (codificación de entrada)

Flujo para cada paso de tiempo t (k iteraciones de historia):
    ρ_hidden = |0⟩⟨0|^⊗n₂             (estado oculto inicial)
    Para j = 1,...,k  (usando x(t-(k-j)·s) como entrada en el paso j):
        ρ_full    = ρ_hidden ⊗ |0⟩⟨0|^⊗n₁
        R         = ⊗ₘ R_Y(π·xₘ/5)  en qubits de entrada (últimos n₁)  [rescalado a [-π,π]]
        ρ         = R ρ_full R†
        ρ         = U ρ U†
        m_j       = [⟨Z₁⟩,...,⟨Zₙ⟩, ⟨Z₁Z₂⟩,...,⟨Zₙ₋₁Zₙ⟩]  (n + C(n,2) observables)
        ρ_hidden  = Tr_input(ρ)          (traza parcial, preserva memoria)
    r(t) = [1, m_1, ..., m_k]           (vector reservorio, dim = 1 + (n+C(n,2))·k)

La capa de salida es una ridge regression estándar sobre r(t).

Parámetros típicos (Li et al. 2026):
    n₁ = |S_opt| ≤ 7,  n₂ = 10 - n₁ ≥ 3  (total n = 10 qubits)
    Jᵢⱼ ~ U[0, 1] all-to-all,  v = 1.0,  τ ∈ {0.5, 1.0, 2.0}
    k = 3 (pasos de historia)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import expm


# ── Operadores de Pauli (globales, reutilizables) ─────────────────────────────

_I2 = np.eye(2, dtype=complex)
_X  = np.array([[0, 1],  [1,  0]], dtype=complex)
_Z  = np.array([[1, 0],  [0, -1]], dtype=complex)


def _kron_op(op: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Operador `op` actuando en el qubit `qubit` dentro de un sistema de n qubits.

    Devuelve: I⊗...⊗op⊗...⊗I  (op en posición `qubit`, 0-indexado desde la izquierda).
    Dimensión de salida: 2^n × 2^n.
    """
    result = np.array([[1.0 + 0j]])
    for i in range(n):
        result = np.kron(result, op if i == qubit else _I2)
    return result


def build_hamiltonian(n: int, J: np.ndarray, v: float = 1.0) -> np.ndarray:
    """Construye el Hamiltoniano de Ising.

    H = Σᵢ<ⱼ Jᵢⱼ XᵢXⱼ + v Σᵢ Zᵢ

    Parameters
    ----------
    n : número total de qubits
    J : matriz [n, n] de acoplamientos; solo se usa el triángulo superior
    v : campo transversal (escalar)

    Returns
    -------
    H : np.ndarray [2^n, 2^n], complejo, hermítico
    """
    dim = 2 ** n
    H   = np.zeros((dim, dim), dtype=complex)

    # Término de campo transversal: v Σᵢ Zᵢ
    for i in range(n):
        H += v * _kron_op(_Z, i, n)

    # Término de interacción: Σᵢ<ⱼ Jᵢⱼ XᵢXⱼ
    Xi_ops = [_kron_op(_X, i, n) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            H += J[i, j] * (Xi_ops[i] @ Xi_ops[j])

    return H


def _ry(theta: float) -> np.ndarray:
    """Puerta R_Y(θ) = [[cos(θ/2), -sin(θ/2)], [sin(θ/2), cos(θ/2)]]."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _encode_operator(x: np.ndarray, n1: int, n2: int) -> np.ndarray:
    """Operador de codificación R = ⊗ₘ R_Y(π·xₘ) actuando en los n₁ qubits de entrada.

    Los qubits de entrada son los últimos n₁ (índices n₂ a n-1).
    Los n₂ qubits ocultos reciben identidad.

    Parameters
    ----------
    x  : np.ndarray [n1] — vector de features del paso actual
    n1 : número de qubits de entrada
    n2 : número de qubits ocultos

    Returns
    -------
    R : np.ndarray [2^(n1+n2), 2^(n1+n2)], unitario
    """
    result = np.array([[1.0 + 0j]])
    n = n1 + n2
    for i in range(n):
        if i >= n2:           # qubit de entrada
            m    = i - n2
            # /5.0: lleva features z-score ∈ [-5,5] → θ ∈ [-π,π], encoding inyectivo
            gate = _ry(np.pi * float(x[m]) / 5.0)
        else:                 # qubit oculto → identidad
            gate = _I2
        result = np.kron(result, gate)
    return result


def _partial_trace_input(rho: np.ndarray, n1: int, n2: int) -> np.ndarray:
    """Traza parcial sobre los n₁ qubits de entrada (últimos); conserva los n₂ ocultos.

    ρ_hidden = Tr_input(ρ_full)

    Parameters
    ----------
    rho : np.ndarray [2^(n1+n2), 2^(n1+n2)] — estado conjunto
    n1  : qubits a trazar (sistema B)
    n2  : qubits a conservar (sistema A)

    Returns
    -------
    rho_hidden : np.ndarray [2^n2, 2^n2]
    """
    dim_a = 2 ** n2
    dim_b = 2 ** n1
    # ρ[i·dim_b + k, j·dim_b + l] = ρ_{iA,kB; jA,lB}
    # Tr_B(ρ)_{ij} = Σₖ ρ_{iA,kB; jA,kB}
    rho_r = rho.reshape(dim_a, dim_b, dim_a, dim_b)
    return np.einsum("ikjk->ij", rho_r)


# ── Clase principal ────────────────────────────────────────────────────────────

class QRCReservoir:
    """Reservorio cuántico (Ising).

    Parameters
    ----------
    n1   : qubits de entrada (= |S_opt| ≤ 7)
    n2   : qubits ocultos (≥ 3, default 10 - n1)
    tau  : tiempo de evolución τ
    v    : campo transversal v
    J    : acoplamientos [n, n]; si None, se muestrean de U[0,1]
    seed : semilla para J aleatorio
    """

    def __init__(
        self,
        n1: int,
        n2: int | None = None,
        tau: float = 1.0,
        v: float = 1.0,
        J: np.ndarray | None = None,
        seed: int = 42,
        n_total: int = 8,
    ) -> None:
        self.n1  = n1
        self.n2  = (max(3, n_total - n1) if n2 is None else n2)
        self.n   = self.n1 + self.n2
        self.tau = tau
        self.v   = v
        # Acoplamientos aleatorios (fijos — no son parámetros entrenables)
        rng = np.random.default_rng(seed)
        if J is None:
            self._J = np.zeros((self.n, self.n))
            idx = np.triu_indices(self.n, k=1)
            self._J[idx] = rng.uniform(0.0, 1.0, size=len(idx[0]))
        else:
            self._J = np.asarray(J, dtype=float)

        # Operador de evolución U(τ) = exp(-i H τ)  [precomputado, fijo]
        H        = build_hamiltonian(self.n, self._J, v=self.v)
        self._U  = expm(-1j * H * self.tau)           # [2^n, 2^n]
        self._Uh = self._U.conj().T                   # U†

        # Operadores Z para medición (precomputados)
        self._Zops = np.stack(
            [_kron_op(_Z, l, self.n) for l in range(self.n)]
        )  # [n, 2^n, 2^n]

        # Correladores ZZ de dos qubits (precomputados) — expanden el readout
        self._ZZops = np.stack([
            _kron_op(_Z, i, self.n) @ _kron_op(_Z, j, self.n)
            for i in range(self.n)
            for j in range(i + 1, self.n)
        ])  # [C(n,2), 2^n, 2^n]

        # Total de observables por paso: n (Z) + C(n,2) (ZZ)
        self._n_obs = self.n + self.n * (self.n - 1) // 2
   
    # ── Estado inicial ─────────────────────────────────────────────────────

    def _rho0_hidden(self) -> np.ndarray:
        """Estado inicial de los qubits ocultos: |0⟩⟨0|^⊗n₂."""
        rho = np.zeros((2 ** self.n2, 2 ** self.n2), dtype=complex)
        rho[0, 0] = 1.0
        return rho

    def _rho0_input(self) -> np.ndarray:
        """Estado inicial de los qubits de entrada: |0⟩⟨0|^⊗n₁."""
        rho = np.zeros((2 ** self.n1, 2 ** self.n1), dtype=complex)
        rho[0, 0] = 1.0
        return rho

    # ── Un paso del reservorio ─────────────────────────────────────────────

    def _step(
        self,
        rho_hidden: np.ndarray,
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Codificar x, evolucionar, medir ⟨Zₗ⟩ y devolver estado oculto actualizado.

        Parameters
        ----------
        rho_hidden : [2^n2, 2^n2] — estado oculto actual
        x          : [n1]          — vector de features en este paso

        Returns
        -------
        rho_hidden_new : [2^n2, 2^n2]
        measurements   : [n]         — ⟨Zₗ⟩ para l = 0,...,n-1
        """
        # Estado conjunto: ρ_hidden ⊗ |0⟩⟨0|^n1
        rho_full = np.kron(rho_hidden, self._rho0_input())

        # Codificación de entrada
        R           = _encode_operator(x, self.n1, self.n2)
        rho_encoded = R @ rho_full @ R.conj().T

        # Evolución cuántica: ρ → U ρ U†
        rho_evolved = self._U @ rho_encoded @ self._Uh

        # Medición: ⟨Zₗ⟩ y ⟨ZᵢZⱼ⟩ = Tr(ρ O) para todos los observables
        z_meas  = np.real(np.einsum("lij,ji->l", self._Zops,  rho_evolved))
        zz_meas = np.real(np.einsum("lij,ji->l", self._ZZops, rho_evolved))
        measurements = np.concatenate([z_meas, zz_meas])  # [n_obs]

        # Traza parcial sobre qubits de entrada → nuevo estado oculto
        rho_hidden_new = _partial_trace_input(rho_evolved, self.n1, self.n2)

        return rho_hidden_new, measurements

    # ── Construir matriz de reservorio ─────────────────────────────────────

    def transform(
        self,
        X: np.ndarray,
        k: int = 3,
        s: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construye la matriz de estados del reservorio para todos los pasos t.

        Parameters
        ----------
        X : np.ndarray [T, n1] — features (solo las columnas de S_opt)
        k : pasos de historia
        s : espaciado entre pasos

        Returns
        -------
        R_matrix  : np.ndarray [T_valid, 1 + n·k] — estados con bias
        valid_idx : np.ndarray [T_valid, dtype=int] — índices válidos en X
        """
        T      = len(X)
        warmup = (k - 1) * s

        rows      : list[np.ndarray] = []
        valid_idx : list[int]        = []

        rho0_h = self._rho0_hidden()

        for t in range(warmup, T):
            # Verificar que los k pasos de historia son válidos
            xs = [X[t - i * s] for i in range(k)]
            if any(np.any(np.isnan(xj)) for xj in xs):
                continue

            # k iteraciones del reservorio (orden cronológico: más antiguo primero)
            rho_h        = rho0_h.copy()
            measurements = []
            for j in range(k):
                xj     = xs[k - 1 - j]          # j=0 → x(t-(k-1)s), j=k-1 → x(t)
                rho_h, meas_j = self._step(rho_h, xj)
                measurements.append(meas_j)

            # r(t) = [1, m_1, ..., m_k]
            r = np.concatenate([[1.0], *measurements])
            rows.append(r)
            valid_idx.append(t)

        if not rows:
            dim_out = 1 + self._n_obs * k
            return np.empty((0, dim_out)), np.array([], dtype=int)

        return np.array(rows, dtype=float), np.array(valid_idx, dtype=int)

    # ── Verificaciones (CP4.1–CP4.3) ──────────────────────────────────────

    def check_unitarity(self, tol: float = 1e-10) -> bool:
        """CP4.1: U U† ≈ I (tolerancia numérica ≤ 1e-10)."""
        dim  = 2 ** self.n
        err  = np.max(np.abs(self._U @ self._Uh - np.eye(dim, dtype=complex)))
        ok   = err < tol
        print(f"[CP4.1] U U† - I  max|err|={err:.2e}  {'OK ✓' if ok else 'ERROR'}")
        return ok

    def check_valid_state(self, x_sample: np.ndarray) -> bool:
        """CP4.2: Tr(ρ)=1 y ρ ≥ 0 después de un paso de evolución."""
        rho_h        = self._rho0_hidden()
        rho_h, _     = self._step(rho_h, x_sample)
        trace        = float(np.real(np.trace(rho_h)))
        eigenvalues  = np.linalg.eigvalsh(rho_h)
        ok_trace     = abs(trace - 1.0) < 1e-10
        ok_psd       = float(eigenvalues.min()) >= -1e-10
        ok           = ok_trace and ok_psd
        print(f"[CP4.2] Tr(ρ)={trace:.8f}  min_eig={eigenvalues.min():.2e}  "
              f"{'OK ✓' if ok else 'ERROR'}")
        return ok

    def check_observable_range(self, x_sample: np.ndarray) -> bool:
        """CP4.3: todos los observables (Z y ZZ) ∈ [-1, 1]."""
        rho_h       = self._rho0_hidden()
        _, meas     = self._step(rho_h, x_sample)
        ok          = bool(np.all(np.abs(meas) <= 1.0 + 1e-10))
        print(f"[CP4.3] observables ({len(meas)}) ∈ [{meas.min():+.4f}, {meas.max():+.4f}]  "
              f"{'OK ✓' if ok else 'ERROR — fuera de [-1,1]'}")
        return ok


# ── Selección de τ (grid search sobre validación) ─────────────────────────────

def select_tau(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n1: int,
    n2: int | None = None,
    taus: list[float] | None = None,
    k: int = 3,
    s: int = 1,
    delta: float = 1e-4,
    seed: int = 42,
    n_total: int = 8,
) -> tuple[float, dict]:
    """Grid search de τ minimizando MSE en validación.

    Returns
    -------
    best_tau : float
    results  : dict {tau: mse}
    """
    from .ngrc import train_ngrc, predict_ngrc

    if taus is None:
        taus = [0.1, 0.5, 1.0, 2.0, 5.0]

    best_tau, best_mse = taus[0], float("inf")
    results: dict[float, float] = {}
    for tau in taus:
        qrc = QRCReservoir(n1=n1, n2=n2, tau=tau, seed=seed, n_total=n_total)
        R_tr, idx_tr = qrc.transform(X_train, k=k, s=s)
        R_va, idx_va = qrc.transform(X_val,   k=k, s=s)

        if len(R_tr) == 0 or len(R_va) == 0:
            results[tau] = float("nan")
            continue

        y_tr = y_train[idx_tr]
        y_va = y_val[idx_va]

        valid_tr = ~np.isnan(y_tr)
        valid_va = ~np.isnan(y_va)
        if valid_tr.sum() < 10 or valid_va.sum() < 3:
            results[tau] = float("nan")
            continue

        W      = train_ngrc(R_tr[valid_tr], y_tr[valid_tr], alpha=delta)
        y_pred = predict_ngrc(R_va[valid_va], W)
        mse    = float(np.mean((y_va[valid_va] - y_pred) ** 2))
        results[tau] = mse

        if mse < best_mse:
            best_mse = mse
            best_tau = tau

    print(f"[qrc] Grid τ:")
    for tau, mse in results.items():
        mark = " ←" if tau == best_tau else ""
        print(f"  τ={tau:.1f}  MSE_val={mse:.6f}{mark}")
    print(f"[qrc] Mejor τ: {best_tau:.1f}  (MSE={best_mse:.6f})")
    return best_tau, results

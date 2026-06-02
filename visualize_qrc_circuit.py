"""visualize_qrc_circuit.py — Dibuja el circuito QRC usando Qiskit.

Construye el circuito a partir de los parametros reales de la implementacion
(models/qrc.py) y lo visualiza con qiskit.draw("mpl").

Uso:
    python visualize_qrc_circuit.py                        # k=3 pasos (default)
    python visualize_qrc_circuit.py --style highlevel      # 1 paso, caja U(tau)
    python visualize_qrc_circuit.py --n1 5 --n2 3 --tau 1.0
    python visualize_qrc_circuit.py --style kstep --n1 2 --n2 2  # version compacta

Estilos:
    kstep      : k pasos con encoding / U(tau) / observables / reset  [DEFAULT]
    highlevel  : 1 paso, encoding + caja U(tau) + medidas
    decomposed : 1 paso, capas Ising explicitas (Rz + RZZ)
"""

import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Gate, Parameter, ParameterVector
from qiskit.circuit.library import UnitaryGate
from scipy.linalg import expm

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from models.qrc import build_hamiltonian


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_coupling_matrix(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    J = np.zeros((n, n))
    idx = np.triu_indices(n, k=1)
    J[idx] = rng.uniform(0.0, 1.0, size=len(idx[0]))
    return J


def _make_ising_gate(n: int, n1: int, n2: int, tau: float, v: float, seed: int) -> UnitaryGate:
    """Construye el operador de evolucion U(tau)=exp(-iHtau) como UnitaryGate."""
    J = get_coupling_matrix(n, seed)
    H = build_hamiltonian(n, J, v=v)
    U = expm(-1j * H * tau)
    # Espacios laterales para que el label no toque el borde de la caja
    return UnitaryGate(U, label=f"  U(t={tau})  \n  exp(-iHt)  ")


class ObservableGate(Gate):
    """Puerta simbolica: extraccion de <Z_l> y <ZZ_ij> como vector m_j."""
    def __init__(self, num_q: int, step_name: str):
        super().__init__(f"  m_{step_name}", num_q, [])


class RyEncoding(Gate):
    """Gate de encoding con label con margen lateral para que no se corte."""
    def __init__(self, theta: Parameter):
        super().__init__(f"  Ry  ", 1, [theta])


# ── Estilo 1: k pasos (protocolo completo) ─────────────────────────────────────

def build_kstep_circuit(
    n1: int, n2: int, tau: float, v: float, seed: int, k: int = 3
) -> QuantumCircuit:
    """
    Circuito de k pasos que representa el protocolo QRC completo.

    Cada paso j en {I, II, III}:
      1. (si j>1) Reset de qubits input -> |0>  [traza parcial: input fresco]
      2. Encoding: Ry(pi*x_m) en cada qubit input
      3. Evolucion: U(tau) = exp(-iHtau) sobre todos los qubits
      4. Extraccion de observables <Z_l> y <ZZ_ij>  [anotacion simbolica]
    Los qubits hidden transportan el estado entre pasos (sin colapso).
    """
    n = n1 + n2
    ising = _make_ising_gate(n, n1, n2, tau, v, seed)

    qr_h = QuantumRegister(n2, name="q_h")
    qr_i = QuantumRegister(n1, name="q_x")
    cr    = ClassicalRegister(n, name="obs")
    qc    = QuantumCircuit(qr_h, qr_i, cr)

    all_q = list(qr_h) + list(qr_i)

    step_names  = ["I", "II", "III", "IV", "V"][:k]
    t_offsets   = list(range(k - 1, -1, -1))  # [k-1, ..., 1, 0]

    for s, (name, t_off) in enumerate(zip(step_names, t_offsets)):
        t_str = f"t-{t_off}" if t_off > 0 else "t"

        # Paso 1: reset de input (traza parcial representada como reinicio)
        if s > 0:
            for m in range(n1):
                qc.reset(qr_i[m])
            qc.barrier(label="")

        # Paso 2: encoding — Ry con angulo simbolico, margen interno en el label
        qc.barrier(label=f"Step {name}: x({t_str})")
        for m in range(n1):
            theta = Parameter(f"th{s}{m}")
            qc.append(RyEncoding(theta), [qr_i[m]])
        qc.barrier(label="")

        # Paso 3: evolucion Ising
        qc.append(ising, all_q)
        qc.barrier(label="")

        # Paso 4: extraccion simbolica de observables
        obs = ObservableGate(n, name)
        qc.append(obs, all_q)

    # Medidas formales al final del ultimo paso
    qc.barrier(label="")
    qc.measure(all_q, list(range(n)))

    qc.name = f"QRC k={k} (n={n}, n1={n1}, n2={n2}, tau={tau})"
    return qc


# ── Estilo 2: 1 paso alto nivel ────────────────────────────────────────────────

def build_highlevel_circuit(
    n1: int, n2: int, tau: float, v: float, seed: int
) -> QuantumCircuit:
    """Encoding | U(tau) | medidas — version de un unico paso."""
    n = n1 + n2
    ising = _make_ising_gate(n, n1, n2, tau, v, seed)

    qr_h = QuantumRegister(n2, name="q_h")
    qr_i = QuantumRegister(n1, name="q_x")
    cr    = ClassicalRegister(n, name="obs")
    qc    = QuantumCircuit(qr_h, qr_i, cr)

    all_q = list(qr_h) + list(qr_i)

    for m in range(n1):
        theta = Parameter(f"th{m}")
        qc.append(RyEncoding(theta), [qr_i[m]])
    qc.barrier(label="encode")
    qc.append(ising, all_q)
    qc.barrier(label="")
    qc.measure(all_q, list(range(n)))

    qc.name = f"QRC highlevel (n={n}, n1={n1}, n2={n2}, tau={tau})"
    return qc


# ── Estilo 3: 1 paso descompuesto en capas Ising ──────────────────────────────

def build_decomposed_circuit(
    n1: int, n2: int, tau: float, v: float, seed: int
) -> QuantumCircuit:
    """
    Descomposicion de primer orden (Trotter):
        exp(-iHtau) ~ [prod_i Rz(2vtau)] * [prod_i<j H_i H_j RZZ(2J_ij*tau) H_j H_i]
    """
    n = n1 + n2
    J = get_coupling_matrix(n, seed)

    qr_h = QuantumRegister(n2, name="q_h")
    qr_i = QuantumRegister(n1, name="q_x")
    cr    = ClassicalRegister(n, name="obs")
    qc    = QuantumCircuit(qr_h, qr_i, cr)

    all_q = list(qr_h) + list(qr_i)
    thetas = ParameterVector("pi*x~", n1)

    # Encoding
    for m in range(n1):
        theta = Parameter(f"th{m}")
        qc.append(RyEncoding(theta), [qr_i[m]])
    qc.barrier(label="encode")

    # Campo transversal: exp(-i v tau Z_i) = Rz(2 v tau)
    for i in range(n):
        qc.rz(2 * v * tau, all_q[i])
    qc.barrier(label="Z field")

    # Interaccion XX: exp(-i J_ij tau X_i X_j) = H H RZZ(2 J_ij tau) H H
    for i in range(n):
        for j in range(i + 1, n):
            angle = 2 * J[i, j] * tau
            qc.h(all_q[i])
            qc.h(all_q[j])
            qc.rzz(angle, all_q[i], all_q[j])
            qc.h(all_q[i])
            qc.h(all_q[j])
    qc.barrier(label="XX Ising")

    qc.measure(all_q, list(range(n)))
    qc.name = f"QRC decomposed (n={n}, n1={n1}, n2={n2}, tau={tau})"
    return qc


# ── Main ───────────────────────────────────────────────────────────────────────

STYLE_DEFAULTS = {
    "kstep":      dict(n1=5, n2=3),
    "highlevel":  dict(n1=2, n2=2),
    "decomposed": dict(n1=2, n2=2),
}

def main():
    parser = argparse.ArgumentParser(description="Dibuja el circuito QRC")
    parser.add_argument("--style", choices=["kstep", "highlevel", "decomposed"],
                        default="kstep")
    parser.add_argument("--n1",   type=int,   default=None)
    parser.add_argument("--n2",   type=int,   default=None)
    parser.add_argument("--tau",  type=float, default=1.0)
    parser.add_argument("--v",    type=float, default=1.0)
    parser.add_argument("--seed", type=int,   default=42)
    parser.add_argument("--k",    type=int,   default=3)
    parser.add_argument("--out",  type=str,   default=None)
    args = parser.parse_args()

    # Defaults de n1/n2 segun el estilo
    n1 = args.n1 if args.n1 is not None else STYLE_DEFAULTS[args.style]["n1"]
    n2 = args.n2 if args.n2 is not None else STYLE_DEFAULTS[args.style]["n2"]

    if args.style == "kstep":
        qc = build_kstep_circuit(n1, n2, args.tau, args.v, args.seed, k=args.k)
        fig_w = max(16, args.k * 6)
    elif args.style == "highlevel":
        qc = build_highlevel_circuit(n1, n2, args.tau, args.v, args.seed)
        fig_w = 12
    else:
        qc = build_decomposed_circuit(n1, n2, args.tau, args.v, args.seed)
        fig_w = 20

    print(f"Circuit: {qc.name}")
    print(f"Depth: {qc.depth()} | Gates: {qc.size()}")

    draw_style = {
        "backgroundcolor": "#FFFFFF",
        "fontsize":    14,   # labels de puertas (Ry, U, m_I, etc.)
        "subfontsize": 11,   # texto secundario dentro de cajas
    }
    n = n1 + n2
    fig_h = max(5, n * 0.9 + 2.5)

    fig = qc.draw(
        "mpl",
        style=draw_style,
        fold=-1,
        idle_wires=True,
        initial_state=True,
        plot_barriers=True,
    )
    fig.set_size_inches(fig_w, fig_h)
    # Margen superior para que las etiquetas de Step I/II/III no toquen h_0
    fig.subplots_adjust(top=20, bottom=0.08, left=0.04, right=0.99)

    out = args.out or f"qrc_circuit_{args.style}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved to: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""
preprocessing/group_c.py — Grupo C: entropía estructural de la red.

Features:
    s_struct       — entropía estructural de la red de correlación
    ds_struct_5    — diferencia de 5 días de s_struct
    n_communities  — número de comunidades detectadas por Louvain

Total: 3 features.

Requiere: python-louvain (community), networkx.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _try_import_louvain() -> tuple:
    """Importa community y networkx con mensaje informativo si faltan."""
    try:
        import community as community_louvain   # python-louvain
        import networkx as nx
        return community_louvain, nx
    except ImportError:
        raise ImportError(
            "Grupo C requiere 'python-louvain' y 'networkx'.\n"
            "Instalar con:  pip install python-louvain networkx"
        )


def _structural_entropy(adj: np.ndarray, partition: dict) -> float:
    """Entropía estructural  H = -Σ_c (vol_c / vol) * log(vol_c / vol).
    suma de la incertidumbre sobre en qué comunidad cae la conectividad del sistema
    vol_c = suma de grados de los nodos en la comunidad c.
    vol   = suma total de grados (= 2 * número de aristas).
    """
    degrees = adj.sum(axis=1)
    vol = degrees.sum()
    if vol < 1e-12:
        return float("nan")

    communities: dict[int, float] = {}
    #suma de grados de todos los nodos dentro de la comunidad c
    for node, comm in partition.items():
        communities[comm] = communities.get(comm, 0.0) + degrees[node]

    entropy = 0.0
    for vol_c in communities.values():
        if vol_c > 0:
            p = vol_c / vol #“fracción de la conectividad total que pertenece a la comunidad c”
            entropy -= p * np.log(p)
   
    return float(entropy)


def build_group_c(
    corr_matrices: np.ndarray,
    dates: pd.DatetimeIndex,
    theta: float = 0.6,
    random_state: int = 42,
) -> pd.DataFrame:
    """Construye el DataFrame de features del Grupo C.

    Parameters
    ----------
    corr_matrices : np.ndarray [T, N, N] — de compute_rolling_corr_matrices.
    dates         : pd.DatetimeIndex, shape [T].
    theta         : umbral de correlación para construir la red binaria.
    random_state  : semilla para Louvain.

    Returns
    -------
    pd.DataFrame indexado por dates, columnas = features del grupo C.
    """
    community_louvain, nx = _try_import_louvain()

    T, N, _ = corr_matrices.shape
    s_struct_arr     = np.full(T, np.nan)
    n_communities_arr = np.full(T, np.nan)

    for t in range(T):
        C = corr_matrices[t]
        if np.isnan(C).any():
            continue

        abs_C = np.abs(C)
        np.fill_diagonal(abs_C, 0.0)
        adj = (abs_C > theta).astype(float)

        # Construir grafo no dirigido ponderado (pesos = |C_ij|)
        G = nx.Graph()
        G.add_nodes_from(range(N))
        rows, cols = np.where(adj > 0)
        for i, j in zip(rows, cols):
            if i < j:
                G.add_edge(i, j, weight=float(abs_C[i, j]))

        if G.number_of_edges() == 0:
            s_struct_arr[t]      = 0.0
            n_communities_arr[t] = N   # cada nodo es su propia comunidad
            continue

        partition = community_louvain.best_partition(
            G, weight="weight", random_state=random_state
        )

        s_struct_arr[t]      = _structural_entropy(adj, partition)
        n_communities_arr[t] = len(set(partition.values()))

    s_series = pd.Series(s_struct_arr, index=dates)
    df = pd.DataFrame({
        "s_struct":      s_struct_arr,
        "ds_struct_5":   (s_series - s_series.shift(5)).to_numpy(), #cuánto ha cambiado la estructura en 5 días
        "n_communities": n_communities_arr,
    }, index=dates)

    n_valid = df.dropna().shape[0]
    print(f"[group_c] Features: {df.shape[1]}  |  filas válidas: {n_valid} / {len(df)}")
    return df

"""P0 M-step backend: strict-order float64 Numba (matches pure-Python sum order).

Does not change scientific defaults: no fastmath, no BLAS reordering, no float32.
Uses Neumaier compensation so scores match CPython 3.12+ ``sum`` bit-for-bit.

Roadmap P0–P6: M-step C1, array-only summary E-step, Numba weight means.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def column_means_ltr(z: np.ndarray) -> np.ndarray:
    """Per-column means with Neumaier sums (match CPython 3.12+ ``sum`` order).

    Loop order is column-major outer, molecule ascending — same as
    ``update_weights`` nested-tuple path: ``sum(row[j] for row in z) / N``.
    """
    n, cols = z.shape
    out = np.empty(cols, dtype=np.float64)
    for j in range(cols):
        total = 0.0
        c = 0.0
        for i in range(n):
            x = z[i, j]
            t = total + x
            if abs(total) >= abs(x):
                c = c + ((total - t) + x)
            else:
                c = c + ((x - t) + total)
            total = t
        out[j] = (total + c) / n
    return out


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def weighted_column_means_ltr(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted per-column means with Neumaier sums over ascending rows."""
    n, cols = z.shape
    total_w = 0.0
    cw = 0.0
    for i in range(n):
        wi = weights[i]
        t = total_w + wi
        if abs(total_w) >= abs(wi):
            cw = cw + ((total_w - t) + wi)
        else:
            cw = cw + ((wi - t) + total_w)
        total_w = t
    denom = total_w + cw
    out = np.empty(cols, dtype=np.float64)
    for j in range(cols):
        total = 0.0
        c = 0.0
        for i in range(n):
            x = weights[i] * z[i, j]
            t = total + x
            if abs(total) >= abs(x):
                c = c + ((total - t) + x)
            else:
                c = c + ((x - t) + total)
            total = t
        out[j] = (total + c) / denom
    return out


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _argmax_strict(values: np.ndarray) -> int:
    """Match em._argmax: first NaN wins; otherwise first maximum index."""
    n = values.shape[0]
    for i in range(n):
        if math.isnan(values[i]):
            return i
    best = 0
    best_v = values[0]
    for i in range(1, n):
        v = values[i]
        if v > best_v:
            best = i
            best_v = v
    return best


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def scores_for_beta(
    z_k: np.ndarray,
    loglik: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    """scores[j] = sum_i z_k[i] * loglik[i, eligible[j]] for z_k[i] > 0.

    Molecule loop is ascending ``i`` with the same ``zk > 0`` skip as
    ``em.m_step_reference``. Accumulation uses Neumaier compensation to match
    CPython 3.12+ ``math.fsum``-style ``sum`` on floats (naive ``+=`` diverges
    by ~1 ULP and can desync objectives under Python 3.13).
    """
    n = z_k.shape[0]
    n_elig = eligible.shape[0]
    # Traverse each contiguous likelihood row once. Each candidate still sees
    # molecules in ascending order with the identical Neumaier operations.
    totals = np.zeros(n_elig, dtype=np.float64)
    corrections = np.zeros(n_elig, dtype=np.float64)
    for i in range(n):
        zk = z_k[i]
        if zk > 0.0:
            for j_idx in range(n_elig):
                x = zk * loglik[i, eligible[j_idx]]
                total = totals[j_idx]
                t = total + x
                if abs(total) >= abs(x):
                    corrections[j_idx] = corrections[j_idx] + ((total - t) + x)
                else:
                    corrections[j_idx] = corrections[j_idx] + ((x - t) + total)
                totals[j_idx] = t
    return totals + corrections

@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def select_alpha_beta(
    z_k: np.ndarray,
    cube: np.ndarray,
    eligible: np.ndarray,
    theta: np.ndarray,
    beta_grid: np.ndarray,
) -> tuple:
    """For each beta, pick best eligible theta; then pick best beta.

    ``cube`` shape: (n_beta, n_mol, n_theta) float64 log-likelihoods.
    Returns (winner_beta_index, selected_alpha, selected_beta, objectives).
    """
    n_beta = cube.shape[0]
    objectives = np.empty(n_beta, dtype=np.float64)
    positions = np.empty(n_beta, dtype=np.float64)
    for b in range(n_beta):
        scores = scores_for_beta(z_k, cube[b], eligible)
        idx = _argmax_strict(scores)
        objectives[b] = scores[idx]
        positions[b] = theta[eligible[idx]]
    winner = _argmax_strict(objectives)
    return winner, positions[winner], beta_grid[winner], objectives

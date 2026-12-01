"""P1: contiguous float64 likelihood prep (strict-order Numba, no fastmath).

Fills raw[N,G] and cube[n_beta,N,G] matching ``low_level.fragment_likelihood``
(log=False) and ``_likelihood_prep.smooth`` (P3C geometry + left-to-right
weighted sum + scalar libm log).

Roadmap P0–P5 landed (array-only summary prepare); re-benchmark `new42_p5`.
"""
from __future__ import annotations

import math
import sys

import numpy as np
from numba import njit

from scape2.likelihood.low_level import polya_prior

from ._likelihood_prep import _plan


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _divide(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a * math.copysign(1.0, b))
    return a / b


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _length_likelihood(x: float, length: float, theta: float) -> float:
    d = theta - x + 1.0
    if length <= d:
        return _divide(1.0, d)
    return 0.0


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _tail_likelihood(r: float, s: float) -> float:
    indicator = 1.0 if r <= s else 0.0
    return _divide(indicator, s)


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _fragment_density(x: float, s: float, theta: float, mu: float, sigma: float) -> float:
    center = theta + s + 1.0 - mu
    if sigma <= 0.0 or math.isnan(sigma):
        return math.nan
    z = (x - center) / sigma
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / sigma


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _fragment_likelihood(
    x: float,
    length: float,
    r: float,
    s: float,
    theta: float,
    mu: float,
    sigma: float,
    prior_lengths: np.ndarray,
    prior_weights: np.ndarray,
) -> float:
    q = _length_likelihood(x, length, theta)
    if not math.isnan(s):
        return _fragment_density(x, s, theta, mu, sigma) * q
    value = 0.0
    n_prior = prior_lengths.shape[0]
    for t in range(n_prior):
        tail = prior_lengths[t]
        weight = prior_weights[t]
        value = value + (
            _tail_likelihood(r, tail)
            * _fragment_density(x, tail, theta, mu, sigma)
            * q
            * weight
        )
    return value


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _known_pa_likelihood(
    x: float,
    length: float,
    r: float,
    s: float,
    theta: float,
    prior_lengths: np.ndarray,
    prior_weights: np.ndarray,
) -> float:
    if not math.isnan(s):
        return _length_likelihood(x, length, theta)
    q = _length_likelihood(x, length, theta)
    value = 0.0
    n_prior = prior_lengths.shape[0]
    for t in range(n_prior):
        value = value + _tail_likelihood(r, prior_lengths[t]) * q * prior_weights[t]
    return value


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _nearest_theta(theta: np.ndarray, known_pa: float) -> int:
    """First minimum of abs(theta[j]-known_pa), matching Python min(..., key=abs)."""
    best = 0
    best_d = abs(theta[0] - known_pa)
    for j in range(1, theta.shape[0]):
        d = abs(theta[j] - known_pa)
        if d < best_d:
            best = j
            best_d = d
    return best


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def fill_raw_likelihoods(
    x: np.ndarray,
    length: np.ndarray,
    r: np.ndarray,
    s: np.ndarray,
    known_pa: np.ndarray,
    theta: np.ndarray,
    mu: float,
    sigma: float,
    prior_lengths: np.ndarray,
    prior_weights: np.ndarray,
) -> np.ndarray:
    """raw[i,j] = fragment/known_pa likelihood (probability scale, not log)."""
    n = x.shape[0]
    g = theta.shape[0]
    out = np.empty((n, g), dtype=np.float64)
    for i in range(n):
        kp = known_pa[i]
        if math.isnan(kp):
            for j in range(g):
                out[i, j] = _fragment_likelihood(
                    x[i], length[i], r[i], s[i], theta[j], mu, sigma,
                    prior_lengths, prior_weights,
                )
        else:
            nearest = _nearest_theta(theta, kp)
            for j in range(g):
                if j == nearest:
                    out[i, j] = _known_pa_likelihood(
                        x[i], length[i], r[i], s[i], theta[j],
                        prior_lengths, prior_weights,
                    )
                else:
                    out[i, j] = 0.0
    return out


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def smooth_raw_to_log(
    raw: np.ndarray,
    offsets: np.ndarray,
    flat_indices: np.ndarray,
    flat_weights: np.ndarray,
    tiny: float,
) -> np.ndarray:
    """Apply P3C column geometry; log(max(sum, tiny)) with scalar libm log.

    Weighted sum is left-to-right ``+=`` matching ``np.cumsum(...)[:, -1]`` in
    ``_likelihood_prep._smooth_batch`` (not CPython Neumaier ``sum``).
    """
    n, g = raw.shape
    out = np.empty((n, g), dtype=np.float64)
    # Keep the per-cell weighted reduction order unchanged, but traverse
    # contiguous rows rather than revisiting every row for each column.
    for i in range(n):
        for j in range(g):
            start = offsets[j]
            end = offsets[j + 1]
            width = end - start
            total = 0.0
            for t in range(width):
                idx = flat_indices[start + t]
                total = total + raw[i, idx] * flat_weights[start + t]
            # max(total, tiny) with total-first argument order (legacy)
            if math.isnan(total):
                clipped = total
            elif total >= tiny:
                clipped = total
            else:
                clipped = tiny
            if clipped > 0.0:
                out[i, j] = math.log(clipped)
            elif clipped == 0.0:
                out[i, j] = -math.inf
            else:
                out[i, j] = math.nan
    return out


def _geometry_csr(width: int, beta: float, step: float):
    """Flatten ``_plan`` into CSR offsets / indices / weights."""
    plan = _plan(width, beta, step)
    offsets = np.empty(width + 1, dtype=np.int64)
    offsets[0] = 0
    indices = []
    weights = []
    for j, (idxs, wts) in enumerate(plan):
        indices.extend(idxs)
        weights.extend(wts)
        offsets[j + 1] = len(indices)
    return (
        offsets,
        np.asarray(indices, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
    )


def _pack_molecules(molecules) -> tuple[np.ndarray, ...]:
    n = len(molecules)
    x = np.empty(n, dtype=np.float64)
    length = np.empty(n, dtype=np.float64)
    r = np.empty(n, dtype=np.float64)
    s = np.empty(n, dtype=np.float64)
    known = np.empty(n, dtype=np.float64)
    for i, m in enumerate(molecules):
        x[i] = math.nan if m.x is None else float(m.x)
        length[i] = math.nan if m.l is None else float(m.l)
        r[i] = math.nan if m.r is None else float(m.r)
        s[i] = math.nan if m.s is None else float(m.s)
        known[i] = math.nan if m.known_pa is None else float(m.known_pa)
    return x, length, r, s, known


def _matrix_tuples(arr: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(map(tuple, arr.tolist()))


def prepare_likelihood_arrays(fixed) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``raw[N,G]`` (prob), ``cube[n_beta,N,G]`` (log), ``noise_log``."""
    from scape2.likelihood.low_level import noise_likelihood

    prior = polya_prior(fixed.tail_lengths, fixed.tail_weights)
    prior_lengths = np.asarray(prior.lengths, dtype=np.float64)
    prior_weights = np.asarray(prior.weights, dtype=np.float64)
    theta = np.asarray(fixed.theta, dtype=np.float64)
    x, length, r, s, known = _pack_molecules(fixed.molecules)
    raw = fill_raw_likelihoods(
        x, length, r, s, known, theta, float(fixed.mu), float(fixed.sigma),
        prior_lengths, prior_weights,
    )
    tiny = sys.float_info.min
    n_beta = len(fixed.beta_grid)
    n, g = raw.shape
    cube = np.empty((n_beta, n, g), dtype=np.float64)
    for b, beta in enumerate(fixed.beta_grid):
        offsets, idxs, wts = _geometry_csr(g, float(beta), float(fixed.theta_step))
        loglik = smooth_raw_to_log(raw, offsets, idxs, wts, tiny)
        # smooth_raw_to_log already returns float64 and applies the floor.
        # The removed Python post-pass only assigned floor_log to entries
        # already equal to that same floor_log (a numerical no-op).
        cube[b] = loglik
    noise = noise_likelihood(fixed.L, fixed.max_tail, log=True)
    return np.ascontiguousarray(raw), np.ascontiguousarray(cube), float(noise)


def arrays_to_prepared(
    raw: np.ndarray,
    cube: np.ndarray,
    noise_log: float,
    *,
    materialize_tuples: bool = True,
):
    """Build PreparedLikelihoods.

    ``materialize_tuples=False`` (production summary): keep only contiguous
    ``raw_array`` / ``cube_array`` and leave nested ``raw``/``cube`` empty.
    """
    from .em import PreparedLikelihoods

    cube_c = np.ascontiguousarray(cube)
    raw_c = np.ascontiguousarray(raw)
    if not materialize_tuples:
        return PreparedLikelihoods(
            raw=(),
            cube=(),
            noise_log=noise_log,
            cube_array=cube_c,
            raw_array=raw_c,
        )
    raw_t = _matrix_tuples(raw_c)
    cube_t = tuple(_matrix_tuples(cube_c[b]) for b in range(cube_c.shape[0]))
    return PreparedLikelihoods(
        raw_t, cube_t, noise_log, cube_array=cube_c, raw_array=raw_c,
    )

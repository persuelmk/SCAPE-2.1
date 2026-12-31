"""EM primitives: likelihood preparation, E-step, M-step, and weight updates.

Preserves SCAPE's supplied component order, float64 floors, beta-grid boundary
smoothing, and pre-update bookkeeping.
"""
from dataclasses import dataclass, replace
import math
import os

import numpy as np
from scape2.evidence.r2_junction import apply_endpoint_factor

from scape2.likelihood.low_level import (fragment_likelihood, known_pa_likelihood,
                                        polya_prior, noise_likelihood)

Matrix = tuple[tuple[float, ...], ...]


def _argmax(values: list[float]) -> int:
    if not values:
        raise ValueError('empty parameter support')
    for i, value in enumerate(values):
        if math.isnan(value):
            return i
    return max(range(len(values)), key=values.__getitem__)


@dataclass(frozen=True)
class Molecule:
    id: str
    x: float | None
    l: float | None
    r: float | None
    s: float | None
    known_pa: float | None
    r2_junction: float | None = None


@dataclass(frozen=True)
class FixedInputs:
    molecules: tuple[Molecule, ...]
    theta: tuple[float, ...]
    beta_grid: tuple[float, ...]
    theta_step: float
    min_theta: float
    L: float
    mu: float = 300.
    sigma: float = 50.
    max_tail: float = 150.
    tail_lengths: tuple[float, ...] | None = None
    tail_weights: tuple[float, ...] | None = None
    protected: tuple[float, ...] | None = None
    molecule_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.molecules or not self.theta or not self.beta_grid:
            raise ValueError('nonempty molecules and grids required')
        if any(not math.isfinite(t) for t in self.theta) or any(b <= a for a, b in zip(self.theta, self.theta[1:])):
            raise ValueError('theta grid must be finite, unique and increasing')
        if self.theta_step <= 0 or any(not math.isfinite(b) or b <= 0 for b in self.beta_grid) or len(set(self.beta_grid)) != len(self.beta_grid):
            raise ValueError('invalid beta grid or theta step')
        if len(self.theta) < 2 * math.ceil(3 * max(self.beta_grid) / self.theta_step):
            raise ValueError('grid too short for legacy smoothing boundary contract')
        if self.molecule_weights is not None:
            if len(self.molecule_weights) != len(self.molecules):
                raise ValueError('molecule_weights length must match molecules')
            if any(not math.isfinite(w) or w <= 0.0 for w in self.molecule_weights):
                raise ValueError('molecule_weights must be finite and strictly positive')


@dataclass(frozen=True)
class EMState:
    ids: tuple[str, ...]
    alpha: tuple[float, ...]
    beta: tuple[float, ...]
    weights: tuple[float, ...]
    fixed: FixedInputs

    def __post_init__(self):
        k = len(self.alpha)
        if k == 0 or len(self.beta) != k or len(self.ids) != k or len(self.weights) != k + 1 or len(set(self.ids)) != k:
            raise ValueError('K PAS IDs/parameters and K+1 weights required')
        if any(a not in self.fixed.theta for a in self.alpha) or any(b not in self.fixed.beta_grid for b in self.beta):
            raise ValueError('PAS parameters require exact grid membership')

    def parameters(self) -> dict:
        return {'ids': self.ids, 'alpha': self.alpha, 'beta': self.beta, 'weights': self.weights}


@dataclass(frozen=True)
class PreparedLikelihoods:
    raw: Matrix
    cube: tuple[Matrix, ...]
    noise_log: float
    cube_array: np.ndarray | None = None  # (n_beta, N, G) log-likelihood
    raw_array: np.ndarray | None = None   # (N, G) probability scale


def _cube_ndarray(prepared: PreparedLikelihoods) -> np.ndarray:
    """Return contiguous float64 cube, building once when missing."""
    if prepared.cube_array is not None:
        return prepared.cube_array
    if not prepared.cube:
        raise ValueError('PreparedLikelihoods requires cube_array or nested cube')
    return np.ascontiguousarray(np.asarray(prepared.cube, dtype=np.float64))


def _selected_loglik_columns(
    prepared: PreparedLikelihoods,
    lookup: list[tuple[int, int]],
    noise_log: float,
    start: int = 0,
    end: int | None = None,
) -> np.ndarray:
    """Gather N×(K+1) selected log-likelihoods from cube (+ noise column)."""
    cube = _cube_ndarray(prepared)
    if end is None:
        end = cube.shape[1]
    rows = end - start
    k = len(lookup)
    out = np.empty((rows, k + 1), dtype=np.float64)
    for j, (bi, ti) in enumerate(lookup):
        out[:, j] = cube[bi, start:end, ti]
    out[:, k] = noise_log
    return out


def _attach_cube_array(raw: Matrix, cube: tuple[Matrix, ...], noise_log: float) -> PreparedLikelihoods:
    n_beta = len(cube)
    n = len(raw)
    g = len(raw[0]) if n else 0
    arr = np.empty((n_beta, n, g), dtype=np.float64)
    for b, matrix in enumerate(cube):
        arr[b] = np.asarray(matrix, dtype=np.float64)
    raw_arr = np.ascontiguousarray(np.asarray(raw, dtype=np.float64))
    return PreparedLikelihoods(
        raw, cube, noise_log,
        cube_array=np.ascontiguousarray(arr),
        raw_array=raw_arr,
    )


@dataclass(frozen=True)
class Bookkeeping:
    expected_complete_log: float
    entropy: float
    pre_update_elbo: float | None
    elbo_error: str | None


@dataclass(frozen=True)
class EStepResult:
    component_likelihood: Matrix
    noise_likelihood: tuple[float, ...]
    log_joint: Matrix
    unnormalized: Matrix
    shifted_unnormalized: Matrix
    normalization_denominator: tuple[float, ...]
    scaled_denominator: tuple[float, ...]
    log_normalization: tuple[float, ...]
    log_likelihood_contribution: tuple[float, ...]
    responsibility: Matrix
    bookkeeping: Bookkeeping
    component_ids: tuple[str, ...]
    component_present: tuple[bool, ...]


@dataclass(frozen=True)
class MStepResult:
    state: EMState
    eligible_indices: tuple[int, ...]
    objective_by_beta: tuple[float, ...]
    selected_beta_index: int
    selected_objective: float


def state_from_case(case: dict) -> EMState:
    f = case['fixed']
    fixed = FixedInputs(
        molecules=tuple(Molecule(**m) for m in f['molecules']),
        theta=tuple(float(v) for v in f['theta']),
        beta_grid=tuple(float(v) for v in f['beta_grid']),
        theta_step=float(f['theta_step']),
        min_theta=float(f['min_theta']),
        L=float(f['L']),
        mu=float(f['mu']),
        sigma=float(f['sigma']),
        max_tail=float(f['max_tail']),
        tail_lengths=None if f['tail_lengths'] is None else tuple(f['tail_lengths']),
        tail_weights=None if f['tail_weights'] is None else tuple(f['tail_weights']),
        protected=None if f['protected'] is None else tuple(f['protected']),
        molecule_weights=None if f.get('molecule_weights') is None else tuple(float(w) for w in f['molecule_weights']),
    )
    s = case['state']
    return EMState(tuple(s['ids']), tuple(map(float, s['alpha'])),
                   tuple(map(float, s['beta'])), tuple(map(float, s['weights'])), fixed)


def prepare_likelihoods_python(fixed: FixedInputs) -> PreparedLikelihoods:
    """Pure-Python/NumPy likelihood preparation retained for parity tests."""
    from ._likelihood_prep import smooth
    prior = polya_prior(fixed.tail_lengths, fixed.tail_weights)
    raw = []
    for molecule in fixed.molecules:
        args = (molecule.x, molecule.l, molecule.r, molecule.s)
        if molecule.known_pa is None or math.isnan(molecule.known_pa):
            row = tuple(fragment_likelihood(*args, t, fixed.mu, fixed.sigma, prior=prior) for t in fixed.theta)
        else:
            nearest = min(range(len(fixed.theta)), key=lambda j: abs(fixed.theta[j] - molecule.known_pa))
            row = tuple(known_pa_likelihood(*args, t, prior=prior) if j == nearest else 0. for j, t in enumerate(fixed.theta))
        raw.append(row)
    raw = tuple(raw)
    cube = tuple(smooth(raw, b, fixed.theta_step) for b in fixed.beta_grid)
    cube = np.asarray(cube)
    apply_endpoint_factor(cube, fixed.molecules, fixed.theta)
    return _attach_cube_array(raw, tuple(tuple(map(tuple, block)) for block in cube),
                              noise_likelihood(fixed.L, fixed.max_tail, log=True))


def prepare_likelihoods(
    fixed: FixedInputs,
    *,
    implementation: str | None = None,
    materialize_tuples: bool = True,
) -> PreparedLikelihoods:
    """Prepare likelihood grids; default C1 uses contiguous Numba fill+smooth."""
    selected = 'C1' if implementation is None else implementation
    if selected == 'python':
        return prepare_likelihoods_python(fixed)
    if selected != 'C1':
        raise ValueError(f'unknown prepare_likelihoods implementation: {selected!r}')
    from ._likelihood_prep_c1 import arrays_to_prepared, prepare_likelihood_arrays
    raw, cube, noise = prepare_likelihood_arrays(fixed)
    return arrays_to_prepared(raw, cube, noise, materialize_tuples=materialize_tuples)


def _shape(state: EMState, prepared: PreparedLikelihoods) -> None:
    n = len(state.fixed.molecules)
    g = len(state.fixed.theta)
    if prepared.cube_array is not None:
        arr = prepared.cube_array
        if arr.shape != (len(state.fixed.beta_grid), n, g):
            raise ValueError('likelihood dimensions disagree with fixed state')
        if prepared.raw_array is not None and prepared.raw_array.shape != (n, g):
            raise ValueError('raw likelihood dimensions disagree with fixed state')
        return
    if len(prepared.raw) != n or any(len(row) != g for row in prepared.raw) or len(prepared.cube) != len(state.fixed.beta_grid):
        raise ValueError('likelihood dimensions disagree with fixed state')
    if any(len(matrix) != n or any(len(row) != g for row in matrix) for matrix in prepared.cube):
        raise ValueError('beta likelihood matrix dimensions disagree with fixed state')


def _immutable_shape_inputs(state: EMState, prepared: PreparedLikelihoods) -> bool:
    """Only deeply immutable shape inputs may reuse fixed-K validation."""
    f = state.fixed
    weights_ok = f.molecule_weights is None or type(f.molecule_weights) is tuple
    if prepared.cube_array is not None and not prepared.cube:
        return (type(f.molecules) is tuple and type(f.theta) is tuple and
                type(f.beta_grid) is tuple and weights_ok)
    return (type(f.molecules) is tuple and type(f.theta) is tuple and
            type(f.beta_grid) is tuple and weights_ok and type(prepared.raw) is tuple and
            all(type(row) is tuple for row in prepared.raw) and
            type(prepared.cube) is tuple and
            all(type(matrix) is tuple and all(type(row) is tuple for row in matrix)
                for matrix in prepared.cube))


def e_step(state: EMState, prepared: PreparedLikelihoods, *, cached_log_joint=None,
           update_index: int | None = None, _shape_validated: bool = False,
           arrays_only: bool = False) -> EStepResult:
    """Run E-step via the vectorized C3 engine (single-pass when arrays_only=True)."""
    from ._estep_c3 import chunked
    return chunked(state, prepared, cached_log_joint=cached_log_joint,
                   update_index=update_index, _shape_validated=_shape_validated,
                   arrays_only=arrays_only)


def _responsibility_array(responsibility) -> np.ndarray:
    if isinstance(responsibility, np.ndarray):
        return np.ascontiguousarray(responsibility, dtype=np.float64)
    return np.ascontiguousarray(np.asarray(responsibility, dtype=np.float64))


def _grid_arrays(fixed: FixedInputs) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous theta / beta_grid arrays for Numba M-step / eligible masks."""
    return (
        np.asarray(fixed.theta, dtype=np.float64),
        np.asarray(fixed.beta_grid, dtype=np.float64),
    )


def update_weights(responsibility, molecule_weights=None) -> tuple[float, ...]:
    """Column means of responsibilities (N×(K+1)); accepts tuples or ndarray."""
    if isinstance(responsibility, np.ndarray):
        z = _responsibility_array(responsibility)
        if z.ndim != 2 or z.shape[0] == 0:
            raise ValueError('nonempty rectangular responsibility matrix required')
        if molecule_weights is None:
            from ._mstep_c1 import column_means_ltr
            return tuple(float(v) for v in column_means_ltr(z))
        mw = np.ascontiguousarray(molecule_weights, dtype=np.float64)
        if mw.ndim != 1 or mw.shape[0] != z.shape[0]:
            raise ValueError('molecule_weights length must match responsibility rows')
        if not np.isfinite(mw).all() or np.any(mw <= 0.0):
            raise ValueError('molecule_weights must be finite and strictly positive')
        from ._mstep_c1 import weighted_column_means_ltr
        return tuple(float(v) for v in weighted_column_means_ltr(z, mw))
    if not responsibility or not responsibility[0] or any(len(row) != len(responsibility[0]) for row in responsibility):
        raise ValueError('nonempty rectangular responsibility matrix required')
    if molecule_weights is None:
        return tuple(sum(row[j] for row in responsibility) / len(responsibility) for j in range(len(responsibility[0])))
    if len(molecule_weights) != len(responsibility):
        raise ValueError('molecule_weights length must match responsibility rows')
    mw_tuple = tuple(float(w) for w in molecule_weights)
    if any(not math.isfinite(w) or w <= 0.0 for w in mw_tuple):
        raise ValueError('molecule_weights must be finite and strictly positive')
    total_w = sum(mw_tuple)
    return tuple(sum(mw_tuple[i] * row[j] for i, row in enumerate(responsibility)) / total_w for j in range(len(responsibility[0])))


def _eligible_theta_indices(state: EMState, k: int) -> tuple[int, ...]:
    """PAS k support on the theta grid (protected / ordered-component bounds)."""
    f = state.fixed
    K = len(state.alpha)
    theta, _ = _grid_arrays(f)
    if f.protected is not None and state.alpha[k] in f.protected:
        target = state.alpha[k]
        return tuple(int(j) for j in np.flatnonzero(theta == target))
    lower = f.min_theta if k == 0 else state.alpha[k - 1] + state.beta[k - 1]
    upper = f.L if k == K - 1 else state.alpha[k + 1]
    return tuple(int(j) for j in np.flatnonzero((theta >= lower) & (theta <= upper)))


def m_step_reference(state: EMState, prepared: PreparedLikelihoods, responsibility: Matrix, k: int,
                     *, _shape_validated: bool = False) -> MStepResult:
    """Pure-Python M-step retained for parity tests."""
    if not _shape_validated:
        _shape(state, prepared)
    f = state.fixed
    K = len(state.alpha)
    if not isinstance(k, int) or not 0 <= k < K:
        raise ValueError('update index must name a PAS component')
    if isinstance(responsibility, np.ndarray):
        raise ValueError('m_step_reference requires nested-tuple responsibility')
    if len(responsibility) != len(f.molecules) or any(len(row) != K + 1 for row in responsibility):
        raise ValueError('responsibility matrix requires N by K+1 including noise')
    if not prepared.cube:
        raise ValueError('m_step_reference requires nested cube tuples')
    weights = update_weights(responsibility, molecule_weights=f.molecule_weights)
    eligible = _eligible_theta_indices(state, k)
    if not eligible:
        raise ValueError('empty parameter support')
    objectives = []
    positions = []
    mw = f.molecule_weights
    for matrix in prepared.cube:
        if mw is None:
            scores = [
                sum(row[k] * matrix[i][j] for i, row in enumerate(responsibility) if row[k] > 0)
                for j in eligible
            ]
        else:
            scores = [
                sum((mw[i] * row[k]) * matrix[i][j] for i, row in enumerate(responsibility) if row[k] > 0)
                for j in eligible
            ]
        index = _argmax(scores)
        objectives.append(scores[index])
        positions.append(f.theta[eligible[index]])
    winner = _argmax(objectives)
    alpha = list(state.alpha)
    beta = list(state.beta)
    alpha[k] = positions[winner]
    beta[k] = f.beta_grid[winner]
    updated = replace(state, alpha=tuple(alpha), beta=tuple(beta), weights=weights)
    return MStepResult(updated, eligible, tuple(objectives), winner, objectives[winner])


def m_step(state: EMState, prepared: PreparedLikelihoods, responsibility, k: int,
           *, _shape_validated: bool = False, implementation: str | None = None) -> MStepResult:
    """Update every weight and exactly one PAS alpha/beta, without reordering."""
    selected = 'C1' if implementation is None else implementation
    if selected == 'reference':
        return m_step_reference(
            state, prepared, responsibility, k, _shape_validated=_shape_validated
        )
    if selected != 'C1':
        raise ValueError(f'unknown M-step implementation: {selected!r}')

    if not _shape_validated:
        _shape(state, prepared)
    f = state.fixed
    K = len(state.alpha)
    if not isinstance(k, int) or not 0 <= k < K:
        raise ValueError('update index must name a PAS component')
    if isinstance(responsibility, np.ndarray):
        z = _responsibility_array(responsibility)
        if z.shape != (len(f.molecules), K + 1):
            raise ValueError('responsibility matrix requires N by K+1 including noise')
        weights = update_weights(z, molecule_weights=f.molecule_weights)
    else:
        if len(responsibility) != len(f.molecules) or any(len(row) != K + 1 for row in responsibility):
            raise ValueError('responsibility matrix requires N by K+1 including noise')
        weights = update_weights(responsibility, molecule_weights=f.molecule_weights)
        z = _responsibility_array(responsibility)
    eligible = _eligible_theta_indices(state, k)
    if not eligible:
        raise ValueError('empty parameter support')

    if os.environ.get('SCAPE2_DEVICE', 'cpu') == 'cuda':
        from ._mstep_cuda import select_alpha_beta
    else:
        from ._mstep_c1 import select_alpha_beta

    if f.molecule_weights is None:
        z_k = np.ascontiguousarray(z[:, k])
    else:
        mw = np.asarray(f.molecule_weights, dtype=np.float64)
        z_k = np.ascontiguousarray(z[:, k] * mw)
    cube = _cube_ndarray(prepared)
    eligible_arr = np.asarray(eligible, dtype=np.int64)
    theta, beta_grid = _grid_arrays(f)
    winner, alpha_k, beta_k, objectives = select_alpha_beta(
        z_k, cube, eligible_arr, theta, beta_grid
    )
    alpha = list(state.alpha)
    beta = list(state.beta)
    alpha[k] = float(alpha_k)
    beta[k] = float(beta_k)
    updated = replace(state, alpha=tuple(alpha), beta=tuple(beta), weights=weights)
    return MStepResult(
        updated,
        eligible,
        tuple(float(v) for v in objectives),
        int(winner),
        float(objectives[winner]),
    )

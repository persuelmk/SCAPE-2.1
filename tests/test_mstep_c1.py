"""P0: strict-order Numba M-step must match pure-Python reference bit-for-bit.

C1 uses Neumaier accumulation to match CPython 3.12+ ``sum`` on floats.
Requires ``PreparedLikelihoods.cube_array`` (or pays a one-shot convert).
"""
from __future__ import annotations

import math
import time

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # broken base env without iniconfig
    pytest = None  # type: ignore

from scape2.quantify.em import (
    EMState,
    FixedInputs,
    Molecule,
    PreparedLikelihoods,
    m_step,
    m_step_reference,
)

def _synthetic_case(n: int = 400, g: int = 80, n_beta: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    theta = tuple(float(x) for x in np.linspace(100.0, 100.0 + (g - 1) * 5.0, g))
    beta_grid = tuple(float(x) for x in (10.0, 20.0, 30.0, 40.0, 50.0)[:n_beta])
    molecules = tuple(
        Molecule(id=f"m{i}", x=None, l=None, r=None, s=None, known_pa=None)
        for i in range(n)
    )
    fixed = FixedInputs(
        molecules=molecules,
        theta=theta,
        beta_grid=beta_grid,
        theta_step=5.0,
        min_theta=float(theta[0]),
        L=float(theta[-1]) + 50.0,
    )
    # Fake log-likelihood cube: N x G per beta
    cube = []
    for b in range(n_beta):
        mat = rng.normal(loc=-2.0 - 0.1 * b, scale=0.5, size=(n, g))
        cube.append(tuple(tuple(float(v) for v in row) for row in mat))
    cube_t = tuple(cube)
    cube_arr = np.ascontiguousarray(np.asarray(cube_t, dtype=np.float64))
    prepared = PreparedLikelihoods(
        raw=cube[0],
        cube=cube_t,
        noise_log=-10.0,
        cube_array=cube_arr,
    )
    # K=2 components + noise
    alpha = (float(theta[10]), float(theta[40]))
    beta = (float(beta_grid[1]), float(beta_grid[2]))
    weights = (0.4, 0.4, 0.2)
    state = EMState(("p0", "p1"), alpha, beta, weights, fixed)
    # Responsibility with some exact zeros (skip path in scores sum)
    z = rng.random((n, 3))
    z = z / z.sum(axis=1, keepdims=True)
    z[::7, 0] = 0.0
    z[::11, 1] = 0.0
    # renormalize rows that we zeroed partially
    row_sum = z.sum(axis=1, keepdims=True)
    z = z / np.where(row_sum == 0, 1.0, row_sum)
    responsibility = tuple(tuple(float(v) for v in row) for row in z)
    return state, prepared, responsibility


def _assert_mstep_parity(k: int, seed: int) -> None:
    state, prepared, responsibility = _synthetic_case(seed=seed)
    ref = m_step_reference(state, prepared, responsibility, k)
    c1 = m_step(state, prepared, responsibility, k, implementation="C1")
    assert c1.eligible_indices == ref.eligible_indices
    assert c1.selected_beta_index == ref.selected_beta_index
    assert c1.state.alpha == ref.state.alpha
    assert c1.state.beta == ref.state.beta
    assert c1.state.weights == ref.state.weights
    assert len(c1.objective_by_beta) == len(ref.objective_by_beta)
    for a, b in zip(c1.objective_by_beta, ref.objective_by_beta):
        assert a == b or (math.isnan(a) and math.isnan(b))
    assert c1.selected_objective == ref.selected_objective or (
        math.isnan(c1.selected_objective) and math.isnan(ref.selected_objective)
    )


if pytest is not None:
    @pytest.mark.parametrize("k", [0, 1])
    @pytest.mark.parametrize("seed", [0, 1, 7])
    def test_mstep_c1_matches_reference(k, seed):
        _assert_mstep_parity(k, seed)
else:
    def test_mstep_c1_matches_reference(k=0, seed=0):
        _assert_mstep_parity(k, seed)


def test_mstep_c1_faster_on_large_case():
    """Sanity speed check: C1 should beat reference on a large synthetic region."""
    state, prepared, responsibility = _synthetic_case(n=1253, g=200, n_beta=5, seed=42)
    # warm-up JIT
    m_step(state, prepared, responsibility, 0, implementation="C1")
    t0 = time.perf_counter()
    for _ in range(3):
        m_step_reference(state, prepared, responsibility, 0)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        m_step(state, prepared, responsibility, 0, implementation="C1")
    t_c1 = time.perf_counter() - t0
    assert t_c1 < t_ref, f"C1 ({t_c1:.3f}s) should be faster than reference ({t_ref:.3f}s)"


if __name__ == "__main__":
    for _seed in (0, 1, 7):
        for _k in (0, 1):
            _assert_mstep_parity(_k, _seed)
            print(f"parity k={_k} seed={_seed} OK")
    test_mstep_c1_faster_on_large_case()
    print("speed OK")

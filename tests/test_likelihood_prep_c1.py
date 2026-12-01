"""P1: Numba likelihood prep must match pre-P1 python/smooth path."""
from __future__ import annotations

import math
import time

import numpy as np

from scape2.quantify.em import (
    FixedInputs,
    Molecule,
    prepare_likelihoods,
    prepare_likelihoods_python,
)


def _case(n: int = 80, g: int | None = None, n_beta: int = 3, seed: int = 0, known_frac: float = 0.1):
    rng = np.random.default_rng(seed)
    beta_grid = tuple(float(x) for x in (10.0, 20.0, 30.0, 40.0, 50.0)[:n_beta])
    # FixedInputs requires len(theta) >= 2 * ceil(3 * max(beta) / step)
    min_g = 2 * int(math.ceil(3 * max(beta_grid) / 5.0))
    if g is None or g < min_g:
        g = min_g
    theta = tuple(float(x) for x in np.linspace(1000.0, 1000.0 + (g - 1) * 5.0, g))
    molecules = []
    for i in range(n):
        known = None
        if rng.random() < known_frac:
            known = float(theta[int(rng.integers(0, g))])
        # Mix observed / missing tails
        if rng.random() < 0.55:
            s = float(rng.uniform(20.0, 140.0))
            r = float(rng.uniform(1.0, s))
        else:
            s = None
            r = float(rng.uniform(1.0, 50.0))
        molecules.append(
            Molecule(
                id=f"m{i}",
                x=float(rng.uniform(theta[0] - 200.0, theta[-1])),
                l=float(rng.uniform(50.0, 400.0)),
                r=r,
                s=s,
                known_pa=known,
            )
        )
    fixed = FixedInputs(
        molecules=tuple(molecules),
        theta=theta,
        beta_grid=beta_grid,
        theta_step=5.0,
        min_theta=float(theta[0]),
        L=float(theta[-1]) + 100.0,
        mu=300.0,
        sigma=50.0,
    )
    return fixed


def _assert_prepared_close(a, b, *, atol: float = 0.0, rtol: float = 0.0):
    assert a.noise_log == b.noise_log
    assert len(a.raw) == len(b.raw)
    assert len(a.cube) == len(b.cube)
    for ra, rb in zip(a.raw, b.raw):
        assert len(ra) == len(rb)
        for xa, xb in zip(ra, rb):
            if math.isnan(xa) and math.isnan(xb):
                continue
            assert xa == xb or math.isclose(xa, xb, rel_tol=rtol, abs_tol=atol), (xa, xb)
    for ma, mb in zip(a.cube, b.cube):
        for ra, rb in zip(ma, mb):
            for xa, xb in zip(ra, rb):
                if math.isnan(xa) and math.isnan(xb):
                    continue
                assert xa == xb or math.isclose(xa, xb, rel_tol=rtol, abs_tol=atol), (xa, xb)


def test_prep_c1_matches_python_small():
    fixed = _case(n=60, g=35, n_beta=3, seed=1)
    # warm JIT
    prepare_likelihoods(fixed, implementation="C1")
    py = prepare_likelihoods(fixed, implementation="python")
    c1 = prepare_likelihoods(fixed, implementation="C1")
    _assert_prepared_close(c1, py, atol=0.0, rtol=0.0)


def test_prep_c1_matches_python_seeds():
    for seed in (0, 2, 9):
        fixed = _case(n=40, g=30, n_beta=2, seed=seed, known_frac=0.2)
        py = prepare_likelihoods_python(fixed)
        c1 = prepare_likelihoods(fixed, implementation="C1")
        _assert_prepared_close(c1, py)


def test_prep_c1_faster_on_profile_size():
    fixed = _case(n=400, g=120, n_beta=5, seed=42)
    prepare_likelihoods(fixed, implementation="C1")  # warm
    t0 = time.perf_counter()
    prepare_likelihoods_python(fixed)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    prepare_likelihoods(fixed, implementation="C1")
    t_c1 = time.perf_counter() - t0
    assert t_c1 < t_py, f"C1 ({t_c1:.3f}s) should beat python ({t_py:.3f}s)"


if __name__ == "__main__":
    test_prep_c1_matches_python_small()
    print("small OK")
    test_prep_c1_matches_python_seeds()
    print("seeds OK")
    test_prep_c1_faster_on_profile_size()
    print("speed OK")

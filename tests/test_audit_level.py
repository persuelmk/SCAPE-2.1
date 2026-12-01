"""P2: summary vs full retention; scientific finals must match."""
from __future__ import annotations

import math

import numpy as np

from scape2.config import DEFAULTS, validate
from scape2.quantify.em import (
    EMState,
    FixedInputs,
    Molecule,
    prepare_likelihoods,
)
from scape2.quantify.single_pas import run_fixed_k


def _fixed(n=40, g=None, seed=0):
    rng = np.random.default_rng(seed)
    beta_grid = (9.0, 18.0, 27.0, 36.0, 45.0, 54.0, 63.0, 72.0)
    min_g = 2 * int(math.ceil(3 * max(beta_grid) / 9.0))
    g = max(g or min_g, min_g)
    theta = tuple(float(x) for x in range(50, 50 + g * 9, 9))
    mols = []
    for i in range(n):
        s = float(rng.uniform(20, 120)) if rng.random() < 0.6 else None
        r = float(rng.uniform(1, s if s else 40))
        mols.append(
            Molecule(
                id=f"m{i}",
                x=float(rng.integers(theta[0], theta[-1] - 50)),
                l=float(rng.integers(80, 250)),
                r=r,
                s=s,
                known_pa=None,
            )
        )
    return FixedInputs(
        molecules=tuple(mols),
        theta=theta,
        beta_grid=beta_grid,
        theta_step=9.0,
        min_theta=float(theta[0]),
        L=float(theta[-1] + 100),
    )


def test_defaults_audit_level():
    opts = validate(dict(DEFAULTS))
    assert opts["audit_level"] == "summary"


def test_invalid_audit_level():
    try:
        validate(dict(DEFAULTS, audit_level="debug"))
    except ValueError:
        return
    raise AssertionError("invalid audit_level accepted")


def test_summary_omits_intermediate_matrices_but_matches_full_final():
    fixed = _fixed(seed=3)
    prepared = prepare_likelihoods(fixed)
    state = EMState(
        ("PAS_0",),
        (float(fixed.theta[10]),),
        (float(fixed.beta_grid[1]),),
        (0.8, 0.2),
        fixed,
    )
    region = dict(start0=0, end0=1000, strand="+")
    full = run_fixed_k(state, prepared, nround=12, region=region, audit_level="full")
    summary = run_fixed_k(state, prepared, nround=12, region=region, audit_level="summary")

    assert full["final"]["state"] == summary["final"]["state"]
    assert full["final"]["iterations"] == summary["final"]["iterations"]
    assert full["final"]["converged"] == summary["final"]["converged"]
    assert full["final"]["termination_reason"] == summary["final"]["termination_reason"]
    assert full["final"]["last_pre_update_elbo"] == summary["final"]["last_pre_update_elbo"]

    # full retains matrices every iteration; summary only on the last row
    assert "log_joint" in full["trace"][0]
    assert "responsibility" in full["trace"][0]
    if len(summary["trace"]) > 1:
        assert "log_joint" not in summary["trace"][0]
        assert "responsibility" not in summary["trace"][0]
    assert "log_joint" in summary["trace"][-1]
    assert "responsibility" in summary["trace"][-1]
    # summary keeps ndarray; full keeps nested tuples — values must match
    np.testing.assert_array_equal(
        np.asarray(summary["trace"][-1]["log_joint"], dtype=float),
        np.asarray(full["trace"][-1]["log_joint"], dtype=float),
    )
    np.testing.assert_array_equal(
        np.asarray(summary["trace"][-1]["responsibility"], dtype=float),
        np.asarray(full["trace"][-1]["responsibility"], dtype=float),
    )

    # ELBO scalars present in both
    assert [t["pre_update_elbo"] for t in full["trace"]] == [
        t["pre_update_elbo"] for t in summary["trace"]
    ]


def test_array_only_prepare_matches_tuple_prepare_em():
    """materialize_tuples=False must not change fixed-K scientific finals."""
    fixed = _fixed(seed=7)
    prepared_t = prepare_likelihoods(fixed, materialize_tuples=True)
    prepared_a = prepare_likelihoods(fixed, materialize_tuples=False)
    assert prepared_a.cube == ()
    assert prepared_a.raw == ()
    assert prepared_a.cube_array is not None and prepared_a.raw_array is not None
    np.testing.assert_array_equal(prepared_a.cube_array, prepared_t.cube_array)
    np.testing.assert_array_equal(prepared_a.raw_array, prepared_t.raw_array)

    state = EMState(
        ("PAS_0",),
        (float(fixed.theta[8]),),
        (float(fixed.beta_grid[0]),),
        (0.75, 0.25),
        fixed,
    )
    region = dict(start0=0, end0=1000, strand="+")
    out_t = run_fixed_k(state, prepared_t, nround=10, region=region, audit_level="summary")
    out_a = run_fixed_k(state, prepared_a, nround=10, region=region, audit_level="summary")
    assert out_t["final"]["state"] == out_a["final"]["state"]
    assert out_t["final"]["last_pre_update_elbo"] == out_a["final"]["last_pre_update_elbo"]
    assert out_t["final"]["iterations"] == out_a["final"]["iterations"]


if __name__ == "__main__":
    test_defaults_audit_level()
    print("defaults OK")
    test_invalid_audit_level()
    print("invalid OK")
    test_summary_omits_intermediate_matrices_but_matches_full_final()
    print("parity OK")
    test_array_only_prepare_matches_tuple_prepare_em()
    print("array-only prepare OK")

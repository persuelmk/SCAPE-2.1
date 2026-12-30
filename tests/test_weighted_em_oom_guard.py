"""Tests for lossless geometry-deduplicated weighted EM and high-depth OOM guards."""
from __future__ import annotations

import json
import math
import time
import tracemalloc

import numpy as np
import pytest

from scape2.cli import parser
from scape2.config import DEFAULTS, validate
from scape2.quantify._likelihood_prep_c1 import score_selected_components_chunked
from scape2.quantify.em import (
    EMState,
    FixedInputs,
    Molecule,
    e_step,
    m_step,
    m_step_reference,
    prepare_likelihoods,
    state_from_case,
    update_weights,
)
from scape2.quantify.model_selection import data_windows, legacy_bic, run_selection
from scape2.quantify.region import _deduplicate_molecules, _effective_em_cap, infer_region
from scape2.quantify.single_pas import run_fixed_k


def _make_fixed_dict(molecules, length=1200, min_l=90, weights=None):
    theta = list(range(min_l, length, 9))
    beta_grid = list(np.arange(9.0, 73.0, 9.0))
    d = dict(
        molecules=molecules,
        theta=theta,
        beta_grid=beta_grid,
        theta_step=9.0,
        min_theta=float(min_l),
        L=float(length),
        mu=300.0,
        sigma=50.0,
        max_tail=150.0,
        tail_lengths=None,
        tail_weights=None,
        protected=None,
    )
    if weights is not None:
        d["molecule_weights"] = weights
    return d


def _synthetic_unique_and_expanded(seed=7):
    rng = np.random.default_rng(seed)
    unique = []
    counts = []
    expanded = []
    idx = 0
    for u in range(45):
        peak = 550 if u < 25 else 920
        l_val = int(rng.integers(90, 151))
        x_val = int(np.clip(round(peak - 240 + rng.normal(0, 35)), 150, peak - l_val))
        s_val = float(rng.integers(30, 130)) if (u % 3 == 0) else math.nan
        kp_val = float(peak + int(rng.integers(-3, 4))) if (u % 4 == 0) else math.nan
        c = int(rng.integers(1, 9))
        base = dict(id=f"u{u}", x=x_val, l=l_val, r=0.0, s=s_val, known_pa=kp_val)
        unique.append(base)
        counts.append(float(c))
        for j in range(c):
            expanded.append(dict(base, id=f"m{idx}_{j}"))
            idx += 1
    return unique, counts, expanded


def test_weighted_em_primitives_match_expanded_unweighted():
    unique, counts, expanded = _synthetic_unique_and_expanded(seed=11)
    f_exp = _make_fixed_dict(expanded)
    f_w = _make_fixed_dict(unique, weights=counts)

    s_dict = {
        "ids": ["PAS_0", "PAS_1"],
        "alpha": [float(f_exp["theta"][48]), float(f_exp["theta"][88])],
        "beta": [18.0, 27.0],
        "weights": [0.45, 0.45, 0.10],
    }
    st_exp = state_from_case({"fixed": f_exp, "state": s_dict})
    st_w = state_from_case({"fixed": f_w, "state": s_dict})
    prep_exp = prepare_likelihoods(st_exp.fixed, materialize_tuples=True)
    prep_w = prepare_likelihoods(st_w.fixed, materialize_tuples=True)

    # E-step parity (both summary ndarray and full tuple paths)
    for arrays_only in (True, False):
        e_exp = e_step(st_exp, prep_exp, arrays_only=arrays_only)
        e_w = e_step(st_w, prep_w, arrays_only=arrays_only)
        assert math.isclose(e_w.bookkeeping.expected_complete_log, e_exp.bookkeeping.expected_complete_log, rel_tol=1e-12)
        assert math.isclose(e_w.bookkeeping.entropy, e_exp.bookkeeping.entropy, rel_tol=1e-12)
        assert math.isclose(e_w.bookkeeping.pre_update_elbo, e_exp.bookkeeping.pre_update_elbo, rel_tol=1e-12)

        # update_weights parity
        w_exp = update_weights(e_exp.responsibility)
        w_w = update_weights(e_w.responsibility, molecule_weights=st_w.fixed.molecule_weights)
        np.testing.assert_allclose(w_w, w_exp, rtol=1e-13, atol=1e-15)

        # legacy_bic parity
        bic_exp = legacy_bic(e_exp.log_joint, e_exp.responsibility)
        bic_w = legacy_bic(e_w.log_joint, e_w.responsibility, molecule_weights=counts)
        assert bic_w["N"] == bic_exp["N"]
        assert math.isclose(bic_w["q"], bic_exp["q"], rel_tol=1e-12)
        assert math.isclose(bic_w["bic"], bic_exp["bic"], rel_tol=1e-12)

    # M-step parity (C1 vs reference, and weighted vs expanded)
    e_exp_t = e_step(st_exp, prep_exp, arrays_only=False)
    e_w_t = e_step(st_w, prep_w, arrays_only=False)
    e_w_a = e_step(st_w, prep_w, arrays_only=True)
    for k in (0, 1):
        m_exp = m_step(st_exp, prep_exp, e_exp_t.responsibility, k, implementation="C1")
        m_w_c1 = m_step(st_w, prep_w, e_w_a.responsibility, k, implementation="C1")
        m_w_ref = m_step_reference(st_w, prep_w, e_w_t.responsibility, k)
        assert m_w_c1.state.alpha == m_w_ref.state.alpha == m_exp.state.alpha
        assert m_w_c1.state.beta == m_w_ref.state.beta == m_exp.state.beta
        np.testing.assert_allclose(m_w_c1.state.weights, m_exp.state.weights, rtol=1e-13)
        np.testing.assert_allclose(m_w_c1.objective_by_beta, m_w_ref.objective_by_beta, rtol=1e-14)
        np.testing.assert_allclose(m_w_c1.objective_by_beta, m_exp.objective_by_beta, rtol=1e-12)

    # data_windows parity
    win_exp = data_windows(f_exp)
    win_w = data_windows(f_w)
    for key in ("st_arr", "en_arr", "mode_arr"):
        np.testing.assert_array_equal(win_w[key], win_exp[key])
    np.testing.assert_allclose(win_w["ws_arr"], win_exp["ws_arr"], rtol=1e-14)

    # Full run_fixed_k + run_selection parity
    region = dict(start0=1000, end0=2000, strand="+")
    fk_exp = run_fixed_k(st_exp, prep_exp, nround=15, region=region, update_schedule=tuple([0, 1] * 8)[:15], audit_level="summary")
    fk_w = run_fixed_k(st_w, prep_w, nround=15, region=region, update_schedule=tuple([0, 1] * 8)[:15], audit_level="summary")
    assert fk_w["final"]["state"]["alpha"] == fk_exp["final"]["state"]["alpha"]
    assert fk_w["final"]["state"]["beta"] == fk_exp["final"]["state"]["beta"]
    np.testing.assert_allclose(fk_w["final"]["state"]["weights"], fk_exp["final"]["state"]["weights"], rtol=1e-12)

    cfg = dict(min_k=1, max_k=3, min_pa_gap=20, min_ws=0.01, seeds=[], seed_weights=[], competitive=True)
    sel_exp = run_selection(dict(fixed=f_exp, selection=cfg, numpy_seed=42, python_seed=0, region=region, audit_level="summary"))
    sel_w = run_selection(dict(fixed=f_w, selection=cfg, numpy_seed=42, python_seed=0, region=region, audit_level="summary"))
    assert sel_w["returned_k"] == sel_exp["returned_k"]
    assert sel_w["returned"]["state"]["alpha"] == sel_exp["returned"]["state"]["alpha"]
    assert sel_w["returned"]["state"]["beta"] == sel_exp["returned"]["state"]["beta"]
    np.testing.assert_allclose(sel_w["returned"]["state"]["weights"], sel_exp["returned"]["state"]["weights"], rtol=1e-12)


def test_chunked_selected_scorer_matches_full_estep_bit_for_bit():
    unique, _counts, expanded = _synthetic_unique_and_expanded(seed=23)
    f = _make_fixed_dict(expanded)
    s_dict = {
        "ids": ["PAS_0", "PAS_1"],
        "alpha": [float(f["theta"][48]), float(f["theta"][88])],
        "beta": [18.0, 36.0],
        "weights": [0.5, 0.35, 0.15],
    }
    st = state_from_case({"fixed": f, "state": s_dict})
    prep = prepare_likelihoods(st.fixed, materialize_tuples=False)
    z_ref = np.asarray(e_step(st, prep, arrays_only=True).responsibility)
    # Force multiple chunks with tiny chunk_bytes
    z_chunked = score_selected_components_chunked(
        st.fixed, s_dict["alpha"], s_dict["beta"], s_dict["weights"], chunk_bytes=8192,
    )
    np.testing.assert_array_equal(z_chunked, z_ref)


def test_deduplicate_molecules_roundtrip():
    mols = [
        dict(id="a", x=100, l=150, r=0.0, s=math.nan, known_pa=math.nan),
        dict(id="b", x=100, l=150, r=0.0, s=math.nan, known_pa=math.nan),
        dict(id="c", x=100, l=150, r=0.0, s=50.0, known_pa=400.0),
        dict(id="d", x=100, l=150, r=0.0, s=math.nan, known_pa=math.nan),
    ]
    u, counts, inv = _deduplicate_molecules(mols)
    assert len(u) == 2
    assert counts == [3.0, 1.0]
    assert inv.tolist() == [0, 0, 1, 0]


def test_infer_region_subsampling_and_bounded_ram(monkeypatch):
    """High-UMI synthetic region triggers OOM guard yet scores 100% of molecules accurately."""
    import scape2.quantify.region as region_mod

    rng = np.random.default_rng(123)
    n_total = 12000
    left, right = 10000, 13000
    rows = []
    for i in range(n_total):
        is_first = i < 7000
        true_pas = 10800 if is_first else 12400
        l_val = int(rng.integers(90, 151))
        rel_pas = true_pas - left + 1
        r2_start = int(np.clip(round(rel_pas - 240 + rng.normal(0, 35)), 1, rel_pas - l_val))
        is_direct = (i % 5 == 0)
        direct_pos = true_pas + int(rng.integers(-2, 3)) if is_direct else None
        pa_rel = float(direct_pos - left + 1) if is_direct else math.nan
        rows.append(dict(
            qname=f"r{i}",
            cb=f"CB{i % 200}",
            umi=f"U{i}",
            gene="G1",
            r2_start=r2_start,
            r2_len=l_val,
            r2_mapq=60,
            r1_mapq=60 if is_direct else -1,
            endpoint_clip=0 if is_direct else None,
            r1_len=0,
            polya_len=float(rng.integers(25, 130)) if (i % 2 == 0) else math.nan,
            pa_site=pa_rel,
            direct_pas=direct_pos,
            tier="Direct-A" if is_direct else "R2-only",
            relation="opposite" if is_direct else "missing",
            r1_structure_status="exact" if is_direct else "missing",
        ))
    reads = [dict(r, region="chr1\t10000\t13000\t+", molecule_key=(r["cb"], r["gene"], r["umi"])) for r in rows]
    monkeypatch.setattr(region_mod, "read_evidence", lambda case: (rows, reads, []))

    opts = validate(dict(
        DEFAULTS,
        cache_fingerprint="test-fp",
        dedup_em_molecules=True,
        max_em_molecules=800,
        max_likelihood_cube_mb=8,
    ))
    case = dict(
        region="chr1\t10000\t13000\t+",
        bam_r1="unused",
        bam_r2="unused",
        tag="CB,UB",
        options=opts,
        python_seed=0,
        la_dis_arr=None,
        pmf_la_dis_arr=None,
    )

    tracemalloc.start()
    t0 = time.perf_counter()
    audit1 = infer_region(case)
    elapsed = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    audit2 = infer_region(case)
    assert audit1["result"]["status"] == "ok"
    # Deterministic across runs
    assert [c["position"] for c in audit1["result"]["candidates"]] == [c["position"] for c in audit2["result"]["candidates"]]
    # Accurate recovery of both simulated PAS
    positions = sorted(c["position"] for c in audit1["result"]["candidates"])
    assert any(abs(p - 10800) <= 10 for p in positions), positions
    assert any(abs(p - 12400) <= 10 for p in positions), positions
    # ALL 12,000 molecules scored in final posterior
    assert len(audit1["posterior"]["retained"]) == n_total
    assert len(audit1["result"]["molecules"]) == n_total
    # Bounded memory well below naive cube size (and fast)
    assert peak < 150 * 1024 * 1024, f"peak traced memory too high: {peak / 1e6:.1f} MB"
    assert elapsed < 30.0


def test_config_and_cli_oom_options():
    from scape2.cli import main as cli_main

    opts = validate(dict(DEFAULTS))
    assert opts["dedup_em_molecules"] is True
    assert opts["max_em_molecules"] == 25000
    assert opts["max_likelihood_cube_mb"] == 512
    # G=250: (8+1)*250*8 = 18000 B/row -> 512 MiB fits 29826 rows > 25000
    assert _effective_em_cap(opts, 8, 250) == 25000
    # G=350: (8+1)*350*8 = 25200 B/row -> 512 MiB strictly caps at 21304 rows
    assert _effective_em_cap(opts, 8, 350) == (512 * 1024 * 1024) // ((8 + 1) * 350 * 8)
    # Huge UTR (G=20000 -> (8+1)*20000*8 = 1.44 MB/row): strictly enforces 512 MiB ceiling (372 rows)
    cap_huge = _effective_em_cap(opts, 8, 20000)
    assert cap_huge == (512 * 1024 * 1024) // ((8 + 1) * 20000 * 8) == 372
    assert cap_huge * (8 + 1) * 20000 * 8 <= 512 * 1024 * 1024

    for bad in (
        {"dedup_em_molecules": "yes"},
        {"max_em_molecules": -1},
        {"max_em_molecules": True},
        {"max_likelihood_cube_mb": -5},
        {"max_likelihood_cube_mb": float("nan")},
        {"max_likelihood_cube_mb": float("inf")},
    ):
        with pytest.raises(ValueError):
            validate(dict(DEFAULTS, **bad))

    ns = parser().parse_args([
        "run", "--regions", "r.tsv", "--bam", "a.bam", "--out", "out",
        "--no-dedup-em", "--max-em-molecules", "10000", "--max-likelihood-cube-mb", "256",
    ])
    assert ns.dedup_em_molecules is False
    assert ns.max_em_molecules == 10000
    assert ns.max_likelihood_cube_mb == 256.0

    # Explicit EM caps / dedup flags with --audit-level full must fail fast
    with pytest.raises(SystemExit) as excinfo:
        cli_main([
            "run", "--regions", "r.tsv", "--bam", "a.bam", "--out", "out",
            "--audit-level", "full", "--max-likelihood-cube-mb", "256",
        ])
    assert excinfo.value.code == 2



def test_em_budget_rejects_a_grid_that_cannot_fit_one_row():
    opts = validate(dict(DEFAULTS, max_likelihood_cube_mb=1))
    with pytest.raises(ValueError, match=r"cannot fit one likelihood row .*1440000 bytes"):
        _effective_em_cap(opts, 8, 20000)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"audit_level": "full", "max_em_molecules": 256}, "cannot be combined with --audit-level full"),
        ({"audit_level": "full", "max_likelihood_cube_mb": "256"}, "must be None or a finite non-negative number"),
    ],
)
def test_cli_rejects_json_em_options_before_opening_bam(tmp_path, monkeypatch, capsys, overrides, error):
    import scape2.cli as cli

    options_file = tmp_path / "options.json"
    options_file.write_text(json.dumps(overrides))

    def inspect_bam(_path):
        pytest.fail("BAM opened before CLI options were validated")

    monkeypatch.setattr(cli, "celescope_r1_options", inspect_bam)
    with pytest.raises(SystemExit) as excinfo:
        cli.main([
            "run", "--regions", "r.tsv", "--bam", "a.bam", "--out", "out",
            "--options-json", str(options_file),
        ])
    assert excinfo.value.code == 2
    assert error in capsys.readouterr().err

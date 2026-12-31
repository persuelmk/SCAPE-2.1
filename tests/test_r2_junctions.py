"""R2 endpoint extraction, evidence thresholds and weighted scoring."""
from types import SimpleNamespace

import numpy as np
import pysam
import pytest

from scape2.config import DEFAULTS, validate
from scape2.evidence.r2_junction import candidate_seeds, junction, molecule_endpoint
from scape2.quantify.em import FixedInputs, Molecule, prepare_likelihoods
from scape2.quantify.region import _deduplicate_molecules
from scape2.quantify._likelihood_prep_c1 import score_selected_components_chunked


@pytest.mark.parametrize("reverse, expected", [(False, 120), (True, 101)])
def test_strand_and_uniqueness(reverse, expected):
    reference = SimpleNamespace(get_reference_length=lambda chrom: 1000,
                                fetch=lambda chrom, start, end: "C" * (end-start))
    header = pysam.AlignmentHeader.from_references(["1"], [1000])
    read = pysam.AlignedSegment(header)
    read.reference_id = 0
    read.reference_start = 100
    read.flag = 16 if reverse else 0
    read.cigarstring = "6S20M" if reverse else "20M6S"
    read.query_sequence = "T"*6 + "G"*20 if reverse else "G"*20 + "A"*6
    assert junction(read, reference, 1, 1000) is None
    read.set_tag("NH", 1)
    assert junction(read, reference, 1, 1000) == expected
    read.set_tag("NH", 2)
    assert junction(read, reference, 1, 1000) is None
    read.set_tag("NH", 1)
    base = "T" if reverse else "A"
    reference.fetch = lambda chrom, start, end: base * (end-start)
    assert junction(read, reference, 1, 1000) is None


def test_junction_support_and_conflicts():
    rows = [{"cb": "cell", "r2_junction": p} for p in (100, 102, 200)]
    assert candidate_seeds(rows, 20, 5) == [(100, 2), (200, 1)]
    assert candidate_seeds(rows, 20, 5, 2, 1) == [(100, 2)]
    assert candidate_seeds(rows, 20, 5, 2, 2) == []
    assert molecule_endpoint(rows) is None
    assert molecule_endpoint(rows[:2]) == 102


def test_junction_options():
    with pytest.raises(ValueError, match="fasta"):
        validate(dict(DEFAULTS, r2_junctions="adaptive"))
    with pytest.raises(ValueError, match="positive"):
        validate(dict(DEFAULTS, r2_min_umis=0))


def test_soft_evidence_all_scoring_paths():
    geometry = dict(x=200, l=75, r=0, s=None, known_pa=None)
    records = [dict(geometry, id="a", r2_junction=300), dict(geometry, id="b")]
    assert len(_deduplicate_molecules(records)[0]) == 2
    fixed = FixedInputs(molecules=tuple(Molecule(**m) for m in records),
                        theta=tuple(range(100, 500, 5)), beta_grid=(9., 18.),
                        theta_step=5., min_theta=100., L=500.)
    fast = prepare_likelihoods(fixed)
    pure = prepare_likelihoods(fixed, implementation="python")
    np.testing.assert_allclose(fast.cube_array, pure.cube_array, atol=1e-12, rtol=1e-12)
    weights = [.45, .45, .1]
    z = score_selected_components_chunked(fixed, [300, 350], [9., 18.], weights)
    assert z[0, 0] > z[1, 0]
    columns = np.column_stack((fast.cube_array[0, :, 40], fast.cube_array[1, :, 50],
                               np.full(2, fast.noise_log)))
    weighted = np.exp(columns) * weights
    np.testing.assert_allclose(z, weighted / weighted.sum(axis=1, keepdims=True))

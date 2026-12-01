import csv
import gzip

import pytest

from scape2 import deeppasta
from scape2.quantify.output import write_outputs


@pytest.mark.parametrize("passed", [1, 2, 0])
def test_filtered_outputs_and_usage(tmp_path, monkeypatch, passed):
    region = "chr1\t1\t300\t+"
    ids = ["chr1:100:+", "chr1:200:+"]
    candidates = [dict(region=region, pas_id=pid, pas_index=i, chrom="chr1",
                       strand="+", position=(i+1)*100)
                  for i, pid in enumerate(ids)]
    molecules = [dict(pas_id=pid, assignment="assigned") for pid in ids]
    counts = {("cell", i): n for i, n in enumerate([1, 1])}
    result = dict(region=region, status="ok", n=2, candidates=candidates,
                  qc={"n_unassigned": 0}, molecules=molecules,
                  reads=[dict(m, region=region) for m in molecules],
                  hard_counts=counts, hard_direct_counts={}, hard_r2_counts=counts,
                  expected_counts=counts)
    monkeypatch.setattr(deeppasta, "score_candidates",
                        lambda *args: {pid: float(i < passed) for i, pid in enumerate(ids)})
    summary = write_outputs([result], tmp_path, "high-confidence",
                            deeppasta={"threshold": 0.5, "species": "Mouse"})
    assert summary["pas_candidates"] == passed
    assert summary["deeppasta"]["unassigned_molecules"] == 2 - passed
    with (tmp_path / "pas_usage.tsv").open() as f:
        pooled = list(csv.DictReader(f, delimiter="\t"))
    with gzip.open(tmp_path / "cell_pas_counts.tsv.gz", "rt") as f:
        by_cell = list(csv.DictReader(f, delimiter="\t"))
    expected = [1 / passed] * passed if passed else []
    assert [float(r["usage"]) for r in pooled] == expected
    assert [r["usage"] for r in by_cell] == [r["usage"] for r in pooled]
    with gzip.open(tmp_path / "molecule_assignments.tsv.gz", "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [r["pas_id"] for r in rows] == ids[:passed] + ["UNASSIGNED"] * (2 - passed)


def test_deeppasta_device_defaults_to_cuda_independent_of_quantification():
    from scape2.cli import parser

    args = ["run", "--regions", "regions.tsv", "--bam", "input.bam",
            "--out", "output", "--deeppasta", "--cores", "24"]
    parsed = parser().parse_args(args)
    assert parsed.device == "cpu"
    assert parsed.deeppasta_device == "cuda"
    assert parser().parse_args(args + ["--deeppasta-device", "cpu"]).deeppasta_device == "cpu"

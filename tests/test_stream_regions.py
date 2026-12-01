"""P3: shard write/merge must match in-memory write_outputs."""
from __future__ import annotations

import json
from pathlib import Path

from scape2.config import DEFAULTS, validate
from scape2.quantify.output import (
    write_outputs,
    write_outputs_from_shards,
    write_region_shard,
)


def _ok_region(tag: str, pas_pos: int):
    region = f"chr1\t{pas_pos}\t{pas_pos+100}\t+"
    pas_id = f"chr1:{pas_pos}:+"
    candidates = [
        dict(
            region=region,
            pas_index=0,
            pas_id=pas_id,
            chrom="chr1",
            position=pas_pos,
            strand="+",
            model_position=pas_pos,
            source="R2-novel",
            beta=18.0,
            mixture_weight=0.7,
            direct_support=0,
            endpoint_umi_support=0,
            endpoint_cell_support=0,
            preliminary_hard_umi_support=1,
            preliminary_expected_umi_support=0.9,
        )
    ]
    molecules = [
        dict(
            qname=f"q_{tag}",
            cb=f"CB_{tag}",
            umi=f"U_{tag}",
            gene="G1",
            r2_start=10,
            r2_len=100,
            r2_mapq=30,
            r1_mapq=-1,
            endpoint_clip=None,
            r1_len=0,
            polya_len=50.0,
            pa_site=float("nan"),
            direct_pas=float("nan"),
            tier="R2-only",
            relation="missing",
            r1_structure_status="missing",
            pas_id=pas_id,
            posterior=0.9,
            noise_posterior=0.1,
            assignment="assigned",
            assignment_rule="argmax_pas",
            unassigned_reason="",
        )
    ]
    reads = [
        dict(
            read_id=f"q_{tag}",
            region=region,
            cb=f"CB_{tag}",
            umi=f"U_{tag}",
            gene="G1",
            r2_start=10,
            r2_len=100,
            r2_mapq=30,
            r1_mapq=-1,
            endpoint_clip=None,
            r1_len=0,
            polya_len=50.0,
            pa_site=float("nan"),
            direct_pas=float("nan"),
            tier="R2-only",
            relation="missing",
            r1_structure_status="missing",
            pas_id=pas_id,
            posterior=0.9,
            noise_posterior=0.1,
            assignment="assigned",
            assignment_rule="argmax_pas",
            unassigned_reason="",
        )
    ]
    return dict(
        region=region,
        status="ok",
        n=1,
        candidates=candidates,
        molecules=molecules,
        reads=reads,
        all_candidates=[
            dict(
                region=region,
                original_pas_index=0,
                pas_id=pas_id,
                chrom="chr1",
                position=pas_pos,
                model_position=pas_pos,
                strand="+",
                source="R2-novel",
                beta=18.0,
                mixture_weight=0.7,
                endpoint_umi_support=0,
                endpoint_cell_support=0,
                preliminary_hard_umi_support=1,
                preliminary_expected_umi_support=0.9,
                protected_r1=False,
                assignment_interval_start=None,
                assignment_interval_end=None,
                candidate_status="retained",
                prune_reason="",
            )
        ],
        seed_audit=[],
        hard_counts={(f"CB_{tag}", 0): 1},
        hard_direct_counts={},
        hard_r2_counts={(f"CB_{tag}", 0): 1},
        expected_counts={(f"CB_{tag}", 0): 0.9},
        qc=dict(
            r1_orientation_observed="unknown",
            r1_orientation_fraction=0.0,
            n_direct_a=0,
            n_direct_b=0,
            n_r2_only=1,
            n_reads_reported=1,
            cell_barcode_filter="none",
            n_candidates_pre_filter=1,
            n_candidates_retained=1,
            n_r1_seeds=0,
            n_r1_seeds_pruned=0,
            n_unassigned=0,
        ),
    )


def _failed_region():
    return dict(
        region="chr1\t1\t50\t+",
        status="too_few_reads",
        n=0,
        qc=dict(n_reads_reported=0, cell_barcode_filter="none"),
    )


def _read_text(path: Path) -> str:
    return path.read_text()


def test_stream_default_true():
    assert validate(dict(DEFAULTS))["stream_regions"] is True


def test_shard_merge_matches_memory(tmp_path: Path | None = None):
    root = Path(tmp_path) if tmp_path is not None else Path("/tmp/scape2_p3_test")
    if tmp_path is None:
        import shutil
        if root.exists():
            shutil.rmtree(root)
    mem = root / "mem"
    stream = root / "stream"
    shards = root / "shards"
    mem.mkdir(parents=True)
    stream.mkdir(parents=True)
    shards.mkdir(parents=True)

    results = [_failed_region(), _ok_region("a", 100), _ok_region("b", 200)]
    summary_mem = write_outputs(results, mem, "high-confidence")

    paths = []
    for i, result in enumerate(results):
        path = shards / f"region_{i:06d}.pkl.gz"
        write_region_shard(result, path)
        paths.append(path)
    summary_stream = write_outputs_from_shards(paths, stream, "high-confidence", cleanup=True)

    assert summary_mem == summary_stream
    assert json.loads((mem / "run_summary.json").read_text()) == json.loads(
        (stream / "run_summary.json").read_text()
    )
    for name in (
        "pas_candidates.tsv",
        "pas_candidates_all.tsv",
        "r1_seed_audit.tsv",
        "region_qc.tsv",
        "pas_quantification.tsv",
    ):
        assert _read_text(mem / name) == _read_text(stream / name)
    # shards cleaned
    assert not shards.exists() or not any(shards.iterdir())


if __name__ == "__main__":
    test_stream_default_true()
    print("default OK")
    test_shard_merge_matches_memory()
    print("merge OK")

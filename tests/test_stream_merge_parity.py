"""Comprehensive parity, integrity, recovery, and bounded-memory tests for V2 streaming shard merge."""
import copy
import csv
import gzip
import json
import math
import os
from pathlib import Path
import pickle
import resource
import shutil
import subprocess
import sys
import time

import pytest

from scape2 import deeppasta as dp_mod
from scape2.config import DEFAULTS
from scape2.quantify import output as out_mod
from scape2.quantify.output import (
    SHARD_FORMAT_VERSION,
    cleanup_region_shards,
    load_region_shard,
    outdir_lock,
    write_outputs,
    write_outputs_from_shards,
    write_region_shard,
)
from scape2 import runner as runner_mod


ALL_BASE_FILES = (
    "pas_candidates.tsv",
    "pas_candidates_all.tsv",
    "r1_seed_audit.tsv",
    "region_qc.tsv",
    "pas_quantification.tsv",
    "molecule_assignments.tsv.gz",
    "read_pas_assignments.tsv.gz",
    "cell_pas_counts.tsv.gz",
    "pasite.csv.gz",
    "run_summary.json",
)
DEEPPASTA_EXTRA_FILES = ("pas_candidates_scored.tsv", "pas_usage.tsv")


def _read_decompressed_bytes(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read()
    return path.read_bytes()


def _assert_exact_parity(mem_dir: Path, stream_dir: Path, *, with_deeppasta: bool = False):
    expected_files = list(ALL_BASE_FILES) + (list(DEEPPASTA_EXTRA_FILES) if with_deeppasta else [])
    for name in expected_files:
        mp = mem_dir / name
        sp = stream_dir / name
        assert mp.is_file(), f"missing memory output {name}"
        assert sp.is_file(), f"missing stream output {name}"
        mb = _read_decompressed_bytes(mp)
        sb = _read_decompressed_bytes(sp)
        if name == "run_summary.json":
            assert json.loads(mb.decode()) == json.loads(sb.decode()), f"mismatch in {name}"
        else:
            assert mb == sb, f"byte mismatch in {name}:\nMEM:\n{mb[:500]!r}\nSTREAM:\n{sb[:500]!r}"


def _write_legacy_v1_shard(result, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _rich_region(
    region,
    *,
    chrom="chr1",
    positions=(100, 200),
    betas=(50, None),
    strand="+",
    cb_prefix="CB",
    extra_mol_fields=None,
    extra_read_fields=None,
    expected_only_cb=None,
    zero_hard_cb=None,
    direct_only_cb=None,
    fractional_hard=False,
    pre_filtered_mol=False,
):
    candidates = []
    components = [
        {
            "region": region,
            "pas_id": f"{chrom}:{positions[0] - 50}:{strand}",
            "pas_index": -1,
            "chrom": chrom,
            "position": positions[0] - 50,
            "strand": strand,
            "candidate_status": "pruned",
            "prune_reason": "minor_peak",
        }
    ]
    for idx, (pos, beta) in enumerate(zip(positions, betas)):
        pid = f"{chrom}:{pos}:{strand}"
        c = {
            "region": region,
            "pas_id": pid,
            "pas_index": idx,
            "chrom": chrom,
            "position": pos,
            "strand": strand,
            "beta": beta,
            "source": "R1-direct",
        }
        candidates.append(c)
        components.append(dict(c, candidate_status="retained", prune_reason=""))

    molecules = []
    reads = []
    hard = {}
    direct = {}
    r2 = {}
    expected = {}
    for idx, c in enumerate(candidates):
        cb = f"{cb_prefix}_{idx}"
        mol = {
            "qname": f"q_{cb}_{idx}",
            "cb": cb,
            "umi": f"UMI{idx}",
            "gene": "G1",
            "tier": "Direct-A" if idx == 0 else "R2-only",
            "direct_pas": c["position"] if idx == 0 else None,
            "endpoint_clip": 10 if idx == 0 else 12,
            "pas_id": c["pas_id"],
            "posterior": 0.9,
            "noise_posterior": 0.1,
            "assignment": "assigned",
            "assignment_rule": "r1_interval" if idx == 0 else "argmax_pas",
            "unassigned_reason": "",
        }
        if extra_mol_fields and idx in extra_mol_fields:
            mol.update(extra_mol_fields[idx])
        molecules.append(mol)

        rd = {
            "read_id": f"r_{cb}_{idx}",
            "region": region,
            "cb": cb,
            "relation": "same",
            "pas_id": c["pas_id"],
            "posterior": 0.9,
            "noise_posterior": 0.1,
            "assignment": "assigned",
            "assignment_rule": mol["assignment_rule"],
            "unassigned_reason": "",
        }
        if extra_read_fields and idx in extra_read_fields:
            rd.update(extra_read_fields[idx])
        reads.append(rd)

        val = 1.5 if fractional_hard else 2
        hard[(cb, idx)] = val
        if idx == 0:
            direct[(cb, idx)] = val
        else:
            r2[(cb, idx)] = val
        expected[(cb, idx)] = 1.85

    if pre_filtered_mol:
        molecules.append(
            {
                "qname": f"q_{cb_prefix}_pre",
                "cb": f"{cb_prefix}_pre",
                "umi": "UMIPRE",
                "gene": "G1",
                "tier": "R2-only",
                "direct_pas": float("nan"),
                "endpoint_clip": None,
                "pas_id": "UNASSIGNED",
                "posterior": 0.2,
                "noise_posterior": 0.8,
                "assignment": "unassigned",
                "assignment_rule": "argmax_pas",
                "unassigned_reason": "deeppasta_filtered_pas",
            }
        )

    if expected_only_cb is not None:
        expected[(expected_only_cb, 0)] = 0.25
    if zero_hard_cb is not None:
        hard[(zero_hard_cb, 0)] = 0
    if direct_only_cb is not None:
        direct[(direct_only_cb, 0)] = 3

    return {
        "region": region,
        "status": "ok",
        "n": len(molecules),
        "candidates": candidates,
        "molecules": molecules,
        "reads": reads,
        "all_candidates": components,
        "seed_audit": [{"region": region, "position": positions[0], "seed_status": "kept"}],
        "hard_counts": hard,
        "hard_direct_counts": direct,
        "hard_r2_counts": r2,
        "expected_counts": expected,
        "qc": {
            "n_reads_reported": len(reads),
            "n_candidates_pre_filter": len(components),
            "n_candidates_retained": len(candidates),
            "n_unassigned": sum(m["assignment"] == "unassigned" for m in molecules),
        },
    }


def _failed_region(region="chr9\t1\t50\t-"):
    return {
        "region": region,
        "status": "no_candidates",
        "n": 0,
        "all_candidates": [
            {"region": region, "pas_id": "chr9:25:-", "candidate_status": "pruned", "prune_reason": "low_support"}
        ],
        "seed_audit": [{"region": region, "position": 25, "seed_status": "model_pruned"}],
        "qc": {"n_reads_reported": 0, "n_candidates_retained": 0, "n_unassigned": 0},
    }


@pytest.mark.parametrize("shard_version", ["v2", "v1"])
def test_full_decompressed_parity_no_deeppasta(tmp_path, shard_version):
    r_dup = "chr1\t10\t500\t+"
    results = [
        _failed_region(),
        _rich_region(
            r_dup,
            positions=(100, 200),
            betas=(50, None),
            cb_prefix="A",
            extra_mol_fields={0: {"dyn_num": 10, "dyn_bool": 1, "all_none": None}},
            extra_read_fields={0: {"r_late_float": 5}},
            expected_only_cb="CB_EXP_ONLY",
            zero_hard_cb="CB_ZERO_HARD",
            direct_only_cb="CB_DIRECT_ONLY",
        ),
        # Duplicate region string with shared CB_0 to verify shard-order float accumulation
        # plus heterogeneous late columns, late float, late None/NaN, late bool.
        _rich_region(
            r_dup,
            positions=(100, 200),
            betas=(50, None),
            cb_prefix="A",
            extra_mol_fields={
                0: {"dyn_num": None, "dyn_bool": True, "late_col": "hello", "all_none": float("nan")},
                1: {"dyn_num": 3, "late_col": "world"},
            },
            extra_read_fields={1: {"r_late_float": 2.5, "r_late_extra": "tag"}},
            fractional_hard=True,
        ),
        # Shared pas_matrix_id (same chr1:100:50:+) from a different region.
        _rich_region("chr1\t10\t600\t+", positions=(100,), betas=(50,), cb_prefix="B"),
    ]

    mem_dir = tmp_path / "mem"
    stream_dir = tmp_path / "stream"
    shard_dir = tmp_path / "shards"
    summary_mem = write_outputs(copy.deepcopy(results), mem_dir, "high-confidence")

    paths = []
    for i, res in enumerate(results):
        p = shard_dir / f"region_{i:06d}.pkl.gz"
        if shard_version == "v2":
            write_region_shard(res, p, chunk_size=1)
            # Round-trip check on load_region_shard
            reloaded = load_region_shard(p)
            assert reloaded["region"] == res["region"]
            assert reloaded["status"] == res["status"]
        else:
            _write_legacy_v1_shard(res, p)
        paths.append(p)

    summary_stream = write_outputs_from_shards(paths, stream_dir, "high-confidence", cleanup=True)
    assert summary_stream == summary_mem
    _assert_exact_parity(mem_dir, stream_dir, with_deeppasta=False)
    assert not shard_dir.exists()


@pytest.mark.parametrize("mode", ["all_pass", "none_pass", "mixed_early_reject", "mixed_late_reject", "threshold_eq"])
@pytest.mark.parametrize("shard_version", ["v2", "v1"])
def test_full_decompressed_parity_with_deeppasta(tmp_path, monkeypatch, mode, shard_version):
    r1 = "chr1\t1\t400\t+"
    r2 = "chr2\t1\t400\t-"
    results = [
        _failed_region("chr9\t1\t50\t+"),
        _rich_region(
            r1,
            chrom="chr1",
            positions=(100, 200),
            betas=(40, 60),
            strand="+",
            cb_prefix="C1",
            extra_mol_fields={1: {"late_after_first": "val"}},
            expected_only_cb="C1_EXP",
            pre_filtered_mol=True,
        ),
        # Duplicate region r1 to ensure QC updates & deeppasta_no_pas apply to every matching ok QC row
        _rich_region(
            r1,
            chrom="chr1",
            positions=(100, 200),
            betas=(40, 60),
            strand="+",
            cb_prefix="C1B",
        ),
        _rich_region(
            r2,
            chrom="chr2",
            positions=(150, 250),
            betas=(None, 30),
            strand="-",
            cb_prefix="C2",
        ),
    ]
    # Include a candidate with 0 pooled counts in r2 to verify pas_usage.tsv absent-candidate 0 handling
    results[-1]["candidates"].append(
        {"region": r2, "pas_id": "chr2:350:-", "pas_index": 2, "chrom": "chr2", "position": 350, "strand": "-", "beta": 20, "source": "R1-direct"}
    )
    results[-1]["all_candidates"].append(
        {"region": r2, "pas_id": "chr2:350:-", "pas_index": 2, "chrom": "chr2", "position": 350, "strand": "-", "beta": 20, "source": "R1-direct", "candidate_status": "retained", "prune_reason": ""}
    )

    score_map = {
        "all_pass": {"chr1:100:+": 0.9, "chr1:200:+": 0.8, "chr2:150:-": 0.7, "chr2:250:-": 0.6, "chr2:350:-": 0.9},
        "none_pass": {"chr1:100:+": 0.1, "chr1:200:+": 0.2, "chr2:150:-": 0.3, "chr2:250:-": 0.4, "chr2:350:-": 0.0},
        "mixed_early_reject": {"chr1:100:+": 0.1, "chr1:200:+": 0.9, "chr2:150:-": 0.9, "chr2:250:-": 0.2, "chr2:350:-": 0.9},
        "mixed_late_reject": {"chr1:100:+": 0.9, "chr1:200:+": 0.9, "chr2:150:-": 0.1, "chr2:250:-": 0.2, "chr2:350:-": 0.1},
        "threshold_eq": {"chr1:100:+": 0.5, "chr1:200:+": 0.499999, "chr2:150:-": 0.5, "chr2:250:-": 0.5, "chr2:350:-": 0.5},
    }[mode]

    def fake_score(candidates, out, cfg):
        dp_dir = Path(out) / "deeppasta"
        dp_dir.mkdir(exist_ok=False)
        (dp_dir / "predictions.tsv").write_text("header\tdeeppasta_prob\n")
        return {c["pas_id"]: score_map[c["pas_id"]] for c in candidates}

    monkeypatch.setattr(dp_mod, "score_candidates", fake_score)
    dp_cfg = {"threshold": 0.5, "species": "Mouse"}

    mem_dir = tmp_path / "mem"
    stream_dir = tmp_path / "stream"
    shard_dir = tmp_path / "shards"
    summary_mem = write_outputs([pickle.loads(pickle.dumps(r)) for r in results], mem_dir, "high-confidence", deeppasta=dp_cfg)

    paths = []
    for i, res in enumerate(results):
        p = shard_dir / f"region_{i:06d}.pkl.gz"
        if shard_version == "v2":
            write_region_shard(res, p, chunk_size=1)
        else:
            _write_legacy_v1_shard(res, p)
        paths.append(p)

    summary_stream = write_outputs_from_shards(paths, stream_dir, "high-confidence", cleanup=False, deeppasta=dp_cfg)
    assert summary_stream == summary_mem
    _assert_exact_parity(mem_dir, stream_dir, with_deeppasta=True)
    # cleanup=False must preserve shards
    assert all(p.is_file() for p in paths)
    assert (stream_dir / "deeppasta" / "predictions.tsv").is_file()


def test_empty_and_all_failed_shards_parity(tmp_path):
    results = [_failed_region("chr1\t1\t10\t+"), _failed_region("chr2\t1\t10\t-")]
    mem_dir = tmp_path / "mem"
    stream_dir = tmp_path / "stream"
    shard_dir = tmp_path / "shards"
    write_outputs([pickle.loads(pickle.dumps(r)) for r in results], mem_dir, "high-confidence")
    paths = []
    for i, res in enumerate(results):
        p = shard_dir / f"region_{i:06d}.pkl.gz"
        write_region_shard(res, p)
        paths.append(p)
    write_outputs_from_shards(paths, stream_dir, "high-confidence", cleanup=True)
    _assert_exact_parity(mem_dir, stream_dir, with_deeppasta=False)
    # Empty inferred schema must produce single blank line
    assert _read_decompressed_bytes(stream_dir / "molecule_assignments.tsv.gz") == b"\n"
    assert _read_decompressed_bytes(stream_dir / "read_pas_assignments.tsv.gz") == b"\n"
    # Explicit schemas keep headers
    assert _read_decompressed_bytes(stream_dir / "pasite.csv.gz") == b"pas_id\n"


def test_shard_validation_errors_preserve_shards(tmp_path):
    res = _rich_region("chr1\t1\t300\t+")

    # 1. Truncated gzip trailer
    p_trunc = tmp_path / "s1" / "r0.pkl.gz"
    write_region_shard(res, p_trunc)
    raw = p_trunc.read_bytes()
    p_trunc.write_bytes(raw[:-4])
    with pytest.raises((EOFError, gzip.BadGzipFile, ValueError)):
        write_outputs_from_shards([p_trunc], tmp_path / "out1", "high-confidence", cleanup=True)
    assert p_trunc.is_file()
    assert not (tmp_path / "out1" / "run_summary.json").exists()

    # 2. Missing V2 end sentinel (valid gzip CRC!)
    p_no_end = tmp_path / "s2" / "r0.pkl.gz"
    p_no_end.parent.mkdir(parents=True)
    with gzip.open(p_no_end, "wb") as f:
        meta = {k: v for k, v in res.items() if k not in ("molecules", "reads")}
        pickle.dump({"__shard_format__": SHARD_FORMAT_VERSION, "meta": meta, "n_molecules": 2, "n_reads": 2}, f)
        pickle.dump(("molecules", res["molecules"]), f)
    with pytest.raises(ValueError, match="missing end sentinel|truncated"):
        write_outputs_from_shards([p_no_end], tmp_path / "out2", "high-confidence", cleanup=True)
    assert p_no_end.is_file()

    # 3. Trailing decompressed bytes after end sentinel (non-pickle bytes)
    p_trail = tmp_path / "s3" / "r0.pkl.gz"
    p_trail.parent.mkdir(parents=True)
    with gzip.open(p_trail, "wb") as f:
        meta = {k: v for k, v in res.items() if k not in ("molecules", "reads")}
        pickle.dump({"__shard_format__": SHARD_FORMAT_VERSION, "meta": meta, "n_molecules": 2, "n_reads": 2}, f)
        pickle.dump(("molecules", res["molecules"]), f)
        pickle.dump(("reads", res["reads"]), f)
        pickle.dump(("end", {"n_molecules": 2, "n_reads": 2}), f)
        f.write(b"EXTRA_TRAILING_BYTES")
    with pytest.raises(ValueError, match="trailing decompressed bytes"):
        write_outputs_from_shards([p_trail], tmp_path / "out3", "high-confidence", cleanup=True)
    assert p_trail.is_file()

    # 4. Unsupported format version
    p_ver = tmp_path / "s4" / "r0.pkl.gz"
    p_ver.parent.mkdir(parents=True)
    with gzip.open(p_ver, "wb") as f:
        pickle.dump({"__shard_format__": 99, "meta": {"region": "x", "status": "ok"}, "n_molecules": 0, "n_reads": 0}, f)
    with pytest.raises(ValueError, match="unsupported shard format version"):
        write_outputs_from_shards([p_ver], tmp_path / "out4", "high-confidence", cleanup=True)

    # 5. Non-finite count rejected
    bad = pickle.loads(pickle.dumps(res))
    bad["hard_counts"][("CB_0", 0)] = float("nan")
    p_nan = tmp_path / "s5" / "r0.pkl.gz"
    write_region_shard(bad, p_nan)
    with pytest.raises(ValueError, match="non-finite count"):
        write_outputs_from_shards([p_nan], tmp_path / "out5", "high-confidence", cleanup=True)


def test_cross_pass_shard_mutation_and_cleanup_identity(tmp_path, monkeypatch):
    res1 = _rich_region("chr1\t1\t300\t+", cb_prefix="X")
    res2 = _rich_region("chr1\t1\t300\t+", cb_prefix="Y")
    p = tmp_path / "shards" / "r0.pkl.gz"
    extra_sibling = tmp_path / "shards" / "keep_me.txt"
    write_region_shard(res1, p)
    replacement = tmp_path / "replacement" / "r0.pkl.gz"
    write_region_shard(res2, replacement)
    extra_sibling.write_text("preserve")

    # Mutate shard between Pass 2a and Pass 2b -> must abort before publication
    orig_iter = out_mod._iter_shard_assignments
    calls = {"n": 0}

    def mutating_iter(path, info, *, verify_file_sha=False):
        calls["n"] += 1
        if verify_file_sha:
            Path(path).write_bytes(replacement.read_bytes())
        yield from orig_iter(path, info, verify_file_sha=verify_file_sha)

    monkeypatch.setattr(out_mod, "_iter_shard_assignments", mutating_iter)
    with pytest.raises(RuntimeError, match="stat identity|metadata|digest"):
        write_outputs_from_shards([p], tmp_path / "out_mut", "high-confidence", cleanup=True)
    assert not (tmp_path / "out_mut" / "run_summary.json").exists()
    assert p.is_file()

    # Restore and test cleanup deletes ONLY supplied shard, preserving sibling and replaced file
    monkeypatch.setattr(out_mod, "_iter_shard_assignments", orig_iter)
    p_rep = tmp_path / "shards" / "r_rep.pkl.gz"
    write_region_shard(res1, p_rep)
    old_id = {str(p_rep): out_mod._stat_identity(p_rep)}
    # Replace p_rep with a brand new file at the same path
    p_rep.unlink()
    p_rep.write_bytes(b"new unrelated content")
    cleanup_region_shards([p_rep], expected_identities=old_id)
    assert p_rep.read_bytes() == b"new unrelated content"
    cleanup_region_shards([p_rep], expected_identities={})
    assert p_rep.is_file()
    assert extra_sibling.is_file()



def test_exact_record_zero_digest_with_preserved_file_identity(tmp_path, monkeypatch):
    import hashlib

    res = _rich_region("chr1\t1\t300\t+")
    shard = tmp_path / "shards" / "region.pkl.gz"
    write_region_shard(res, shard)
    with gzip.open(shard, "rb") as handle:
        header = pickle.load(handle)
        end_of_header = handle.tell()
    payload = gzip.decompress(shard.read_bytes())
    replacement_header = pickle.dumps(header, protocol=4)
    assert payload[:end_of_header] != replacement_header
    assert pickle.loads(payload[:end_of_header]) == pickle.loads(replacement_header)
    original = gzip.compress(payload, mtime=0)
    replacement = gzip.compress(replacement_header + payload[end_of_header:], mtime=0)
    # Gzip permits NUL padding between and after members. Keep size, inode and mtime identical.
    size = max(len(original), len(replacement))
    shard.write_bytes(original.ljust(size, b"\0"))
    stat = shard.stat()
    read_meta = out_mod._read_shard_meta

    def rewrite_after_pass_one(path, expected_identities=None):
        info = read_meta(path, expected_identities)
        assert info["meta_sha256"] == hashlib.sha256(payload[:end_of_header]).hexdigest()
        path.write_bytes(replacement.ljust(size, b"\0"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert out_mod._stat_identity(path) == info["stat"]
        return info

    monkeypatch.setattr(out_mod, "_read_shard_meta", rewrite_after_pass_one)
    outdir = tmp_path / "output"
    with pytest.raises(RuntimeError, match="metadata changed since Pass 1"):
        write_outputs_from_shards([shard], outdir, "high-confidence")
    assert shard.is_file()
    assert not (outdir / "run_summary.json").exists()


def test_empty_dict_assignments_match_blank_legacy_schema(tmp_path):
    result = _rich_region("chr1\t1\t300\t+")
    result["molecules"] = [{}]
    result["reads"] = [{}]
    shard = tmp_path / "shards" / "region.pkl.gz"
    write_region_shard(result, shard)
    write_outputs([result], tmp_path / "legacy", "high-confidence")
    summary = write_outputs_from_shards([shard], tmp_path / "stream", "high-confidence")
    _assert_exact_parity(tmp_path / "legacy", tmp_path / "stream")
    assert summary["molecules"] == summary["reads_reported"] == 1
    assert _read_decompressed_bytes(tmp_path / "stream/molecule_assignments.tsv.gz") == b"\n"
    assert _read_decompressed_bytes(tmp_path / "stream/read_pas_assignments.tsv.gz") == b"\n"

def test_publish_journal_recovery_and_collision_and_lock(tmp_path, monkeypatch):
    res = _rich_region("chr1\t1\t300\t+")
    p = tmp_path / "shards" / "r0.pkl.gz"
    write_region_shard(res, p)
    out = tmp_path / "out"
    out.mkdir()

    def fake_score(candidates, work_out, cfg):
        d = Path(work_out) / "deeppasta"
        d.mkdir(exist_ok=False)
        (d / "predictions.tsv").write_text("header\tdeeppasta_prob\n")
        return {c["pas_id"]: 0.9 for c in candidates}

    monkeypatch.setattr(dp_mod, "score_candidates", fake_score)
    dp_cfg = {"threshold": 0.5, "species": "Mouse"}

    # 1. Collision with unowned existing file must fail cleanly without deleting it
    unowned = out / "pas_candidates.tsv"
    unowned.write_text("USER_DATA")
    with pytest.raises(FileExistsError, match="unowned existing path"):
        write_outputs_from_shards([p], out, "high-confidence", cleanup=True, deeppasta=dp_cfg)
    assert unowned.read_text() == "USER_DATA"
    assert p.is_file()
    unowned.unlink()

    # 2. Inject failure mid-publish after first entry (e.g. deeppasta/ published, then crash)
    real_replace = os.replace
    moved = {"n": 0}

    def failing_replace(src, dst):
        if Path(src).parent.name == "_merge_staging":
            moved["n"] += 1
            if moved["n"] == 2:
                raise OSError("simulated crash mid-publish")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated crash mid-publish"):
        write_outputs_from_shards([p], out, "high-confidence", cleanup=True, deeppasta=dp_cfg)
    assert (out / ".scape2_publish_journal.json").is_file()
    assert not (out / "run_summary.json").exists()
    assert p.is_file()

    # 3. Retry cleanly recovers partial publish (including deeppasta/) and commits
    monkeypatch.setattr(os, "replace", real_replace)
    summary = write_outputs_from_shards([p], out, "high-confidence", cleanup=True, deeppasta=dp_cfg)
    assert summary["regions_ok"] == 1
    assert (out / "run_summary.json").is_file()
    assert (out / "deeppasta" / "predictions.tsv").is_file()
    assert not (out / ".scape2_publish_journal.json").exists()
    assert not p.exists()

    # 4. Exclusive lock blocks concurrent writer
    lock_dir = tmp_path / "locked"
    with outdir_lock(lock_dir) as lock_file:
        inode = lock_file.stat().st_ino
        with pytest.raises(BlockingIOError):
            with outdir_lock(lock_dir):
                pass
    with outdir_lock(lock_dir) as lock_file:
        assert lock_file.stat().st_ino == inode



def test_unowned_staging_symlink_and_invalid_journal_are_preserved(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    stage = out / "_merge_staging"
    stage.mkdir()
    keep = stage / "user-data"
    keep.write_text("keep")
    with pytest.raises(FileExistsError, match="unowned staging"):
        write_outputs_from_shards([], out, "high-confidence")
    assert keep.read_text() == "keep"
    keep.unlink()
    stage.rmdir()

    sentinel = tmp_path / "outside"
    sentinel.write_text("keep")
    journal = out / ".scape2_publish_journal.json"
    journal.write_text(json.dumps({"entries": ["../outside"]}))
    with pytest.raises(ValueError, match="journal entries"):
        write_outputs_from_shards([], out, "high-confidence")
    assert sentinel.read_text() == "keep"
    journal.unlink()

    dangling = out / "pas_candidates.tsv"
    dangling.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError, match="unowned existing path"):
        write_outputs_from_shards([], out, "high-confidence")
    assert dangling.is_symlink()


def test_direct_cleanup_retry_preserves_committed_outputs_and_locks_shards(tmp_path, monkeypatch):
    shard = tmp_path / "shards" / "region.pkl.gz"
    result = _rich_region("chr1\t1\t300\t+")
    write_region_shard(result, shard)
    shard_stat = shard.stat()
    out = tmp_path / "out"
    unlink = Path.unlink

    def fail_unlink(path, *args, **kwargs):
        if path == shard:
            raise OSError("injected shard unlink failure")
        return unlink(path, *args, **kwargs)

    with out_mod.shard_directory_locks([shard]):
        with pytest.raises(BlockingIOError):
            write_outputs_from_shards([shard], tmp_path / "other", "high-confidence")
        with pytest.raises(BlockingIOError):
            write_region_shard(result, shard)
    assert shard.stat().st_mtime_ns == shard_stat.st_mtime_ns
    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(OSError, match="injected shard unlink failure"):
        write_outputs_from_shards([shard], out, "high-confidence")
    summary_path = out / "run_summary.json"
    before = summary_path.stat()
    with pytest.raises(FileExistsError, match="already committed"):
        write_outputs_from_shards([], out, "high-confidence")
    monkeypatch.setattr(Path, "unlink", unlink)
    assert write_outputs_from_shards([shard], out, "high-confidence")["regions_ok"] == 1
    assert summary_path.stat().st_ino == before.st_ino
    assert not shard.exists()
    assert not (out / ".scape2_publish_journal.json").exists()

def test_runner_resume_finalization_with_cuda_and_no_rescore(tmp_path, monkeypatch):
    regions_tsv = tmp_path / "regions.tsv"
    regions_tsv.write_text("chr1\t1\t300\t+\n")
    bam = tmp_path / "dummy.bam"
    bam.write_bytes(b"BAM")

    res = _rich_region("chr1\t1\t300\t+")
    monkeypatch.setattr(runner_mod, "quantify_region", lambda case: pickle.loads(pickle.dumps(res)))

    score_calls = {"n": 0}

    def fake_score(candidates, work_out, cfg):
        score_calls["n"] += 1
        d = Path(work_out) / "deeppasta"
        d.mkdir(exist_ok=False)
        (d / "predictions.tsv").write_text("header\tdeeppasta_prob\n")
        return {c["pas_id"]: 0.9 for c in candidates}

    monkeypatch.setattr(dp_mod, "score_candidates", fake_score)
    monkeypatch.setattr(runner_mod, "_capture_gpu_metrics", lambda opts: {"cuda_calls": 7, "device": "cuda"})

    # Fail during _finalize_run_locked AFTER run_summary.json is already committed!
    real_finalize = runner_mod._finalize_run_locked

    def crash_on_finalize(outdir, pending):
        assert (outdir / "run_summary.json").is_file()
        assert (outdir / "_shards" / "region_000001.pkl.gz").is_file()
        raise RuntimeError("crash before run_record.json")

    monkeypatch.setattr(runner_mod, "_finalize_run_locked", crash_on_finalize)

    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "run_out"
    opts = dict(
        DEFAULTS,
        assignment_mode="high-confidence",
        stream_regions=True,
        execution_device="cuda",
        deeppasta={"threshold": 0.5, "species": "Mouse"},
    )
    with pytest.raises(RuntimeError, match="crash before run_record.json"):
        runner_mod.run(runner_mod.Inputs(regions_tsv, bam, bam), Path("run_out"), opts, cores=1, seed=0)

    assert score_calls["n"] == 1
    assert (out_dir / "run_summary.json").is_file()
    assert not (out_dir / "run_record.json").exists()
    assert (out_dir / "_shards" / "region_000001.pkl.gz").is_file()

    pending_path = out_dir / "_pending_run_meta.json"
    pending = json.loads(pending_path.read_text())
    assert all(Path(path).is_absolute() for path in pending["shard_paths"])
    child_code = """
import json
import sys
from scape2 import deeppasta, runner

def fail_score(*args, **kwargs):
    raise AssertionError("recovery must not invoke DeepPASTA")

deeppasta.score_candidates = fail_score
print(json.dumps(runner.resume_finalization(sys.argv[1])))
"""
    proc = _run_child(child_code, out_dir, cwd=tmp_path.parent)
    record = json.loads(proc.stdout)
    assert (out_dir / "run_record.json").is_file()
    assert (out_dir / "region_timing.json").is_file()
    assert json.loads((out_dir / "gpu_metrics.json").read_text()) == {"cuda_calls": 7, "device": "cuda"}
    assert not (out_dir / "_pending_run_meta.json").exists()
    assert not (out_dir / "_shards").exists()
    assert record["summary"]["regions_ok"] == 1



def test_runner_precommit_resume_refuses_replaced_shard(tmp_path, monkeypatch):
    regions = tmp_path / "regions.tsv"
    regions.write_text("chr1\t1\t300\t+\n")
    bam = tmp_path / "dummy.bam"
    bam.touch()
    out = tmp_path / "out"
    result = _rich_region("chr1\t1\t300\t+")
    monkeypatch.setattr(runner_mod, "quantify_region", lambda case: result)
    merge = runner_mod.write_outputs_from_shards

    def fail_merge(*args, **kwargs):
        raise OSError("injected merge failure")

    monkeypatch.setattr(runner_mod, "write_outputs_from_shards", fail_merge)
    with pytest.raises(OSError, match="injected merge failure"):
        runner_mod.run(runner_mod.Inputs(regions, bam, bam), out, dict(DEFAULTS))
    monkeypatch.setattr(runner_mod, "write_outputs_from_shards", merge)
    shard = out / "_shards" / "region_000001.pkl.gz"
    write_region_shard(dict(result, n=7), shard)
    with pytest.raises(RuntimeError, match="shard stat identity missing or changed"):
        runner_mod.resume_finalization(out)
    assert shard.exists()
    assert not (out / "run_summary.json").exists()


def test_runner_postcommit_resume_retries_cleanup(tmp_path, monkeypatch):
    regions = tmp_path / "regions.tsv"
    regions.write_text("chr1\t1\t300\t+\n")
    bam = tmp_path / "dummy.bam"
    bam.touch()
    out = tmp_path / "out"
    result = _rich_region("chr1\t1\t300\t+")
    monkeypatch.setattr(runner_mod, "quantify_region", lambda case: result)
    cleanup = runner_mod.cleanup_region_shards

    def fail_cleanup(*args, **kwargs):
        raise OSError("injected cleanup failure")

    monkeypatch.setattr(runner_mod, "cleanup_region_shards", fail_cleanup)
    with pytest.raises(OSError, match="injected cleanup failure"):
        runner_mod.run(runner_mod.Inputs(regions, bam, bam), out, dict(DEFAULTS))
    record_path = out / "run_record.json"
    record_inode = record_path.stat().st_ino
    assert (out / "_pending_run_meta.json").is_file()
    monkeypatch.setattr(runner_mod, "cleanup_region_shards", cleanup)
    assert runner_mod.resume_finalization(out) == json.loads(record_path.read_text())
    assert record_path.stat().st_ino == record_inode
    assert not (out / "_pending_run_meta.json").exists()
    assert not (out / "_shards").exists()


def _run_child(code, *args, cwd=None):
    env = dict(os.environ)
    src_root = str(Path(out_mod.__file__).resolve().parents[2])
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        capture_output=True, text=True, check=True, env=env, cwd=cwd,
    )


@pytest.mark.parametrize("first_shard_cells", [1500, 55000])

def test_v2_streaming_bounded_peak_rss(tmp_path, first_shard_cells):
    """Verify V2 streaming merge stays tightly bounded in RAM on a large synthetic workload."""
    shard_dir = tmp_path / "big_shards"
    out_dir = tmp_path / "big_out"
    n_shards = 12
    mols_per_shard = 15_000  # 180,000 molecules total
    reads_per_shard = 30_000  # 360,000 reads total
    n_cells = 1_500

    paths = []
    for s in range(n_shards):
        region = f"chr1\t{s * 1000 + 1}\t{s * 1000 + 500}\t+"
        pid0 = f"chr1:{s * 1000 + 100}:+"
        pid1 = f"chr1:{s * 1000 + 300}:+"
        cands = [
            {"region": region, "pas_id": pid0, "pas_index": 0, "chrom": "chr1", "position": s * 1000 + 100, "strand": "+", "beta": 50},
            {"region": region, "pas_id": pid1, "pas_index": 1, "chrom": "chr1", "position": s * 1000 + 300, "strand": "+", "beta": 50},
        ]
        comps = [dict(c, candidate_status="retained", prune_reason="") for c in cands]
        mols = [
            {
                "qname": f"m_{s}_{i}",
                "cb": f"CELL_{i % n_cells:05d}",
                "umi": f"UMI_{i:06d}",
                "gene": f"G{s}",
                "tier": "Direct-A",
                "direct_pas": s * 1000 + 100,
                "pas_id": pid0 if (i & 1) == 0 else pid1,
                "posterior": 0.95,
                "noise_posterior": 0.05,
                "assignment": "assigned",
                "assignment_rule": "r1_interval",
                "unassigned_reason": "",
            }
            for i in range(mols_per_shard)
        ]
        rds = [
            {
                "read_id": f"r_{s}_{i}",
                "region": region,
                "cb": f"CELL_{i % n_cells:05d}",
                "relation": "same",
                "pas_id": pid0 if (i & 1) == 0 else pid1,
                "posterior": 0.95,
                "noise_posterior": 0.05,
                "assignment": "assigned",
                "assignment_rule": "r1_interval",
                "unassigned_reason": "",
            }
            for i in range(reads_per_shard)
        ]
        count_cells = first_shard_cells if s == 0 else n_cells
        hard = {(f"CELL_{c:05d}", k): 5 for c in range(count_cells) for k in (0, 1)}
        exp = {(f"CELL_{c:05d}", k): 5.0 for c in range(count_cells) for k in (0, 1)}
        res = {
            "region": region,
            "status": "ok",
            "n": len(mols),
            "candidates": cands,
            "molecules": mols,
            "reads": rds,
            "all_candidates": comps,
            "seed_audit": [],
            "hard_counts": hard,
            "hard_direct_counts": hard,
            "hard_r2_counts": {},
            "expected_counts": exp,
            "qc": {"n_reads_reported": len(rds), "n_candidates_retained": 2, "n_unassigned": 0},
        }
        p = shard_dir / f"region_{s:06d}.pkl.gz"
        write_region_shard(res, p, chunk_size=10_000)
        paths.append(p)
        del res, mols, rds

    # Measure true peak RSS of V2 streaming merge in a clean subprocess (isolating fixture RSS).
    child_code = f"""
import json, resource, sys, time
from pathlib import Path
from scape2 import deeppasta as dp_mod
from scape2.quantify.output import write_outputs_from_shards

def fake_score(candidates, work_out, cfg):
    d = Path(work_out) / "deeppasta"
    d.mkdir(exist_ok=False)
    (d / "predictions.tsv").write_text("header\\tdeeppasta_prob\\n")
    return {{c["pas_id"]: 0.9 if c["pas_index"] == 0 else 0.1 for c in candidates}}

dp_mod.score_candidates = fake_score
paths = [Path(p) for p in json.loads(sys.argv[1])]
out_dir = Path(sys.argv[2])
t0 = time.perf_counter()
summary = write_outputs_from_shards(
    paths, out_dir, "high-confidence", cleanup=True,
    deeppasta={{"threshold": 0.5, "species": "Mouse"}},
)
elapsed = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mb = ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
# Linux ru_maxrss can retain the pre-exec pytest parent's resident set.
# VmHWM measures the peak for the current address space only.
status = Path("/proc/self/status")
if sys.platform.startswith("linux") and status.is_file():
    for line in status.read_text().splitlines():
        if line.startswith("VmHWM:"):
            peak_mb = int(line.split()[1]) / 1024.0
            break
print(json.dumps({{"summary": summary, "peak_mb": peak_mb, "elapsed": elapsed}}))
"""
    proc = _run_child(child_code, json.dumps([str(p) for p in paths]), out_dir)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["summary"]["molecules"] == n_shards * mols_per_shard
    assert info["summary"]["reads_reported"] == n_shards * reads_per_shard
    assert info["summary"]["deeppasta"]["retained_pas"] == n_shards
    with gzip.open(out_dir / "cell_pas_counts.tsv.gz", "rt") as handle:
        assert sum(1 for _ in handle) == 1 + first_shard_cells + (n_shards - 1) * n_cells
    assert info["peak_mb"] < 256.0, f"Merge peak RSS {info['peak_mb']:.1f} MB exceeded 256 MB ({info['elapsed']:.1f}s)"

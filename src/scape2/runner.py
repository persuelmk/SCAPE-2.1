"""Production runner around the parity-verified per-region numerical core."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
import zlib

from . import __version__
from .config import validate
from .quantify.output import (
    _atomic_write_text,
    _stat_identity,
    cleanup_region_shards,
    outdir_lock,
    quantify_region,
    shard_directory_locks,
    write_outputs,
    write_outputs_from_shards,
    write_region_shard,
)

_PENDING_RUN_META = "_pending_run_meta.json"


@dataclass(frozen=True)
class Inputs:
    regions: Path
    bam_r1: Path
    bam_r2: Path
    barcodes: Path | None = None
    tag: str = "CB,UB"
    gtf: Path | None = None


def load_regions(path):
    rows = []
    with Path(path).open() as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                raise ValueError(f"{path}:{number}: expected chrom, start, end, strand")
            chrom, start, end, strand = fields[:4]
            if not chrom or int(start) < 1 or int(end) < int(start):
                raise ValueError(f"{path}:{number}: expected 1-based inclusive region coordinates")
            if strand not in {"+", "-"}:
                raise ValueError(f"{path}:{number}: strand must be + or -")
            rows.append("\t".join((chrom, start, end, strand)))
    if not rows:
        raise ValueError("regions file contains no regions")
    return rows


def load_barcodes(path):
    if path is None:
        return None
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        values = sorted({line.strip().split("\t")[0] for line in handle if line.strip()})
    if not values:
        raise ValueError("barcode whitelist is empty")
    return values


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def fingerprint(inputs, options, regions):
    payload = {
        "inputs": [identity(inputs.regions), identity(inputs.bam_r1), identity(inputs.bam_r2)],
        "barcodes": identity(inputs.barcodes) if inputs.barcodes else None,
        "gtf": identity(inputs.gtf) if inputs.gtf else None,
        "tag": inputs.tag,
        "options": options,
        "regions": regions,
        "schema": 1,
    }
    if options.get("r2_junctions", "off") != "off":
        fasta = options["r2_junction_fasta"]
        payload["junction_reference"] = [identity(fasta), identity(str(fasta) + ".fai")]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def region_span(region: str) -> int:
    """Genomic span in bp from a chrom/start/end/strand region line."""
    _chrom, start, end, _strand = region.split("\t")[:4]
    return max(1, int(end) - int(start))


def region_cost(region: str, options: dict | None = None) -> int:
    """Cheap pre-BAM cost proxy: span × K-grid factor (larger first on multi-core).

    Does not open BAMs or change scientific defaults; only affects submit order.
    """
    options = options or {}
    kmax = max(1, int(options.get("n_max_apa", 5)))
    # Model selection runs up to 5 trials × descending K; amplify by K^2.
    return region_span(region) * (1 + kmax * kmax)


def schedule_cases(cases, options, *, enabled: bool | None = None):
    """Return (execution_order, original_order). Heavy regions first when enabled."""
    original = list(cases)
    use = bool(options.get("schedule_by_cost", True) if enabled is None else enabled)
    if not use or len(original) <= 1:
        return original, original
    ranked = sorted(
        original,
        key=lambda c: (-region_cost(c["region"], options), c["case_id"]),
    )
    return ranked, original


def _run(case):
    """Quantify one region; optionally spill to a shard and drop the payload."""
    started = time.perf_counter()
    result = quantify_region(case)
    elapsed = time.perf_counter() - started
    shard_path = case.get("shard_path")
    if shard_path:
        write_region_shard(result, shard_path)
        meta = {
            "case_id": case["case_id"],
            "region": case["region"],
            "status": result["status"],
            "n": result.get("n", 0),
            "shard_path": shard_path,
            "cost": case.get("cost"),
        }
        del result
        gc.collect()
        return meta, elapsed
    return result, elapsed


def _capture_gpu_metrics(options):
    if options.get("execution_device") == "cuda":
        from .quantify._mstep_cuda import METRICS
        return dict(METRICS)
    return None


def _finalize_run_locked(outdir, pending):
    summary_path = outdir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"cannot finalize run before merge commit: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _atomic_write_text(outdir / "region_timing.json", json.dumps(pending["timings"], indent=2) + "\n")
    if pending.get("gpu_metrics") is not None:
        _atomic_write_text(outdir / "gpu_metrics.json", json.dumps(pending["gpu_metrics"], indent=2) + "\n")
    wall = pending.get("wall_seconds")
    if wall is None:
        started_dt = datetime.fromisoformat(pending["run_record_base"]["started_utc"])
        wall = max(0.0, (datetime.now(timezone.utc) - started_dt).total_seconds())
    run_record = dict(pending["run_record_base"])
    run_record["wall_seconds"] = wall
    run_record["summary"] = summary
    _atomic_write_text(outdir / "run_record.json", json.dumps(run_record, indent=2) + "\n")
    _cleanup_pending_shards(outdir, pending)
    return run_record


def _cleanup_pending_shards(outdir, pending):
    cleanup_region_shards(
        pending["shard_paths"], expected_identities=pending["shard_identities"], _locks_held=True,
    )
    (outdir / _PENDING_RUN_META).unlink()


def resume_finalization(outdir):
    """Recover an interrupted streamed run using retained shards and pending metadata.

    - If ``run_record.json`` already exists, completes any pending shard cleanup and returns it.
    - If ``run_summary.json`` already exists, preserves the committed merge without rescoring
      and finishes runner/CUDA metadata writes and shard cleanup.
    - Otherwise re-runs the idempotent shard merge before finalizing.
    """
    outdir = Path(outdir).resolve()
    with outdir_lock(outdir):
        record_path = outdir / "run_record.json"
        pending_path = outdir / _PENDING_RUN_META
        if not pending_path.is_file():
            if record_path.is_file():
                return json.loads(record_path.read_text(encoding="utf-8"))
            raise FileNotFoundError(f"no pending run metadata to resume: {pending_path}")
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        with shard_directory_locks(pending["shard_paths"]):
            if record_path.is_file():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                _cleanup_pending_shards(outdir, pending)
                return record
            if not (outdir / "run_summary.json").is_file():
                opts = pending["run_record_base"]["input_manifest"]["options"]
                kwargs = {"deeppasta": opts["deeppasta"]} if opts.get("deeppasta") else {}
                write_outputs_from_shards(
                    pending["shard_paths"],
                    outdir,
                    opts["assignment_mode"],
                    cleanup=False,
                    expected_identities=pending["shard_identities"],
                    _lock_held=True,
                    **kwargs,
                )
            return _finalize_run_locked(outdir, pending)


def run(inputs, outdir, options, cores=1, seed=0):
    inputs = Inputs(**{k: Path(v) if v is not None and k != "tag" else v for k, v in asdict(inputs).items()})
    for path in (inputs.regions, inputs.bam_r1, inputs.bam_r2):
        if not path.is_file():
            raise FileNotFoundError(path)
    if inputs.barcodes and not inputs.barcodes.is_file():
        raise FileNotFoundError(inputs.barcodes)
    if cores < 1:
        raise ValueError("cores must be positive")
    options = validate(dict(options))
    regions = load_regions(inputs.regions)
    if options.get("r2_junctions", "off") != "off":
        import pysam
        if not options.get("paired_bam_mode"):
            raise ValueError("R2 junctions require single-BAM mode")
        fasta = options["r2_junction_fasta"]
        if not Path(str(fasta) + ".fai").is_file():
            raise ValueError("R2 junctions require an indexed FASTA (.fai)")
        with pysam.FastaFile(str(fasta)) as reference, pysam.AlignmentFile(str(inputs.bam_r2), "rb") as bam:
            for chrom in {region.split("\t")[0] for region in regions}:
                if chrom not in reference.references or chrom not in bam.references:
                    raise ValueError(f"Missing BAM or FASTA contig: {chrom}")
                if reference.get_reference_length(chrom) != bam.get_reference_length(chrom):
                    raise ValueError(f"BAM and FASTA contig lengths differ: {chrom}")
    allowed_barcodes = load_barcodes(inputs.barcodes)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    if inputs.gtf is not None:
        prepared = outdir / "prepared_regions.tsv"
        shutil.copy2(inputs.regions, prepared)
        inputs = replace(inputs, regions=prepared)
    digest, manifest = fingerprint(inputs, options, regions)
    options["cache_fingerprint"] = digest
    stream = bool(options.get("stream_regions", True))
    schedule = bool(options.get("schedule_by_cost", True))
    shard_dir = outdir / "_shards" if stream else None
    if shard_dir is not None:
        shard_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    cases = []
    for i, region in enumerate(regions, 1):
        case_id = f"region_{i:06d}"
        case = {
            "case_id": case_id, "region": region,
            "bam_r1": str(inputs.bam_r1), "bam_r2": str(inputs.bam_r2),
            "tag": inputs.tag, "la_dis_arr": None, "pmf_la_dis_arr": None,
            "python_seed": (zlib.crc32(region.encode("utf-8")) + seed) & 0xffffffff,
            "options": options,
            "allowed_barcodes": allowed_barcodes,
            "cost": region_cost(region, options),
        }
        if stream:
            case["shard_path"] = str(shard_dir / f"{case_id}.pkl.gz")
        cases.append(case)
    # Multi-core: submit expensive regions first. Always merge/report in file order.
    exec_cases, ordered_cases = schedule_cases(cases, options, enabled=schedule and cores > 1)
    tick = time.perf_counter()
    if cores == 1:
        completed = [_run(case) for case in exec_cases]
    else:
        with ProcessPoolExecutor(max_workers=cores) as pool:
            completed = list(pool.map(_run, exec_cases))
    by_id = {exec_cases[i]["case_id"]: completed[i] for i in range(len(exec_cases))}
    gpu_metrics = _capture_gpu_metrics(options)
    run_record_base = {
        "schema_version": 1, "scape2_version": __version__, "started_utc": started,
        "cores": cores, "seed": seed,
        "python": platform.python_version(), "platform": platform.platform(),
        "fingerprint": digest, "input_manifest": manifest,
        "stream_regions": stream,
        "schedule_by_cost": schedule and cores > 1,
        "execution_order": [c["case_id"] for c in exec_cases],
    }
    if stream:
        shard_paths = [str(Path(case["shard_path"]).resolve()) for case in ordered_cases]
        timings = []
        for case in ordered_cases:
            meta, elapsed = by_id[case["case_id"]]
            timings.append({
                "case_id": case["case_id"], "region": case["region"], "seconds": elapsed,
                "status": meta["status"], "cost": case.get("cost"),
            })
        kwargs = {"deeppasta": options["deeppasta"]} if options.get("deeppasta") else {}
        with outdir_lock(outdir), shard_directory_locks(shard_paths):
            pre_identities = {str(Path(p)): list(_stat_identity(p)) for p in shard_paths}
            pending = {
                "run_record_base": run_record_base,
                "timings": timings,
                "gpu_metrics": gpu_metrics,
                "shard_paths": shard_paths,
                "shard_identities": pre_identities,
            }
            pending_path = outdir / _PENDING_RUN_META
            _atomic_write_text(pending_path, json.dumps(pending, indent=2) + "\n")
            write_outputs_from_shards(
                shard_paths,
                outdir,
                options["assignment_mode"],
                cleanup=False,
                expected_identities=pre_identities,
                _lock_held=True,
                **kwargs,
            )
            pending["wall_seconds"] = time.perf_counter() - tick
            _atomic_write_text(pending_path, json.dumps(pending, indent=2) + "\n")
            return _finalize_run_locked(outdir, pending)

    results = [by_id[case["case_id"]][0] for case in ordered_cases]
    kwargs = {"deeppasta": options["deeppasta"]} if options.get("deeppasta") else {}
    summary = write_outputs(results, outdir, options["assignment_mode"], **kwargs)
    timings = []
    for case in ordered_cases:
        result, elapsed = by_id[case["case_id"]]
        timings.append({
            "case_id": case["case_id"], "region": case["region"], "seconds": elapsed,
            "status": result["status"], "cost": case.get("cost"),
        })
    wall = time.perf_counter() - tick
    run_record = dict(run_record_base)
    run_record["wall_seconds"] = wall
    run_record["summary"] = summary
    _atomic_write_text(outdir / "region_timing.json", json.dumps(timings, indent=2) + "\n")
    if gpu_metrics is not None:
        _atomic_write_text(outdir / "gpu_metrics.json", json.dumps(gpu_metrics, indent=2) + "\n")
    _atomic_write_text(outdir / "run_record.json", json.dumps(run_record, indent=2) + "\n")
    return run_record

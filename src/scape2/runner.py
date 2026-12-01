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
    quantify_region,
    write_outputs,
    write_outputs_from_shards,
    write_region_shard,
)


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
    if stream:
        shard_paths = [case["shard_path"] for case in ordered_cases]
        kwargs = {"deeppasta": options["deeppasta"]} if options.get("deeppasta") else {}
        summary = write_outputs_from_shards(shard_paths, outdir, options["assignment_mode"], cleanup=True, **kwargs)
        timings = []
        for case in ordered_cases:
            meta, elapsed = by_id[case["case_id"]]
            timings.append({
                "case_id": case["case_id"], "region": case["region"], "seconds": elapsed,
                "status": meta["status"], "cost": case.get("cost"),
            })
    else:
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
    run_record = {
        "schema_version": 1, "scape2_version": __version__, "started_utc": started,
        "wall_seconds": wall, "cores": cores, "seed": seed,
        "python": platform.python_version(), "platform": platform.platform(),
        "fingerprint": digest, "input_manifest": manifest, "summary": summary,
        "stream_regions": stream,
        "schedule_by_cost": schedule and cores > 1,
        "execution_order": [c["case_id"] for c in exec_cases],
    }
    (outdir / "run_record.json").write_text(json.dumps(run_record, indent=2) + "\n")
    (outdir / "region_timing.json").write_text(json.dumps(timings, indent=2) + "\n")
    return run_record

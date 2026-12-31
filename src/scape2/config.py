"""SCAPE2 defaults and validation (with LRIAPA-style R1 local assignment & minor-peak filtering)."""

DEFAULTS = {
    "r2_junctions": "off",
    "r2_min_umis": 1,
    "r2_min_cells": 1,
    "assignment_mode": "high-confidence",
    # summary: keep final state / BIC / ELBO scalars / production QC only.
    # full: also retain per-iteration log-joint, responsibility, and selection traces.
    "audit_level": "summary",
    "cluster_radius": 50,
    # Exact geometry deduplication + weighted EM in summary mode (lossless).
    "dedup_em_molecules": True,
    "direct_mapq": 30,
    "direct_softclip": 2,
    "endpoint_bandwidth": 3.0,
    "gene_tag": "GX",
    # High-depth OOM guards (summary mode): cap unique geometries entering EM
    # and cap the per-region likelihood cube in MiB; final E-step still scores
    # every molecule in bounded-memory chunks.
    "max_em_molecules": 25000,
    "max_likelihood_cube_mb": 512,
    "max_r1_reassign_distance": 25,
    "merge_distance": 25,
    "min_direct_support": 3,
    "min_final_endpoint_cells": 2,
    "min_final_endpoint_umis": 5,
    "min_final_umis": 5,
    "min_final_weight": 0.01,
    "min_pa_gap": 20,
    "min_posterior": 0.60,
    "min_posterior_margin": 0.20,
    "min_protected_r1_cell_fraction": 0.20,
    "min_protected_r1_fraction": 0.20,
    "min_r1_seed_usage": 0.01,
    "min_reads": 50,
    "n_max_apa": 5,
    "n_min_apa": 1,
    "paired_bam_mode": False,
    "r1_caller": "cdf",
    "r1_fetch_extension": 200,
    "r1_known_terminal_clip": 0,
    "r1_orientation": "ignore",
    "r1_structure_policy": "require",
    "r1_structure_tag": "XT",
    "r2_min_mapq": 20,
    "semi_mapq": 20,
    "semi_softclip": 10,
    # P3: write each region to a temp shard and merge; avoids holding all
    # region payloads in the parent process until the end.
    "stream_regions": True,
    # P4: on multi-core runs, submit larger genomic spans first; merge order
    # remains the regions-file order.
    "schedule_by_cost": True,
    "verbose": False,
}


def validate(options):
    mode = options.get("r2_junctions", "off")
    if mode not in ("off", "auto", "seed", "adaptive"):
        raise ValueError("invalid R2 junction mode")
    for key in ("r2_min_umis", "r2_min_cells"):
        value = options.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if mode != "off" and not options.get("r2_junction_fasta"):
        raise ValueError("--r2-junctions requires --fasta")
    if options["n_min_apa"] < 1 or options["n_max_apa"] < options["n_min_apa"]:
        raise ValueError("require 1 <= n_min_apa <= n_max_apa")
    if options["min_reads"] < 0:
        raise ValueError("min_reads must be non-negative")
    if options.get("merge_distance", 25) < 0 or options.get("min_pa_gap", 20) < 0:
        raise ValueError("merge_distance and min_pa_gap must be non-negative")
    if options.get("max_r1_reassign_distance", 25) <= 0:
        raise ValueError("max_r1_reassign_distance must be positive")
    if not (0.0 <= float(options.get("min_r1_seed_usage", 0.01)) <= 1.0):
        raise ValueError("min_r1_seed_usage must be in [0, 1]")
    if options["assignment_mode"] not in {"scape-compatible", "high-confidence"}:
        raise ValueError("invalid assignment_mode")
    if options.get("audit_level", "summary") not in {"summary", "full"}:
        raise ValueError("audit_level must be 'summary' or 'full'")
    if not isinstance(options.get("stream_regions", True), bool):
        raise ValueError("stream_regions must be a boolean")
    if not isinstance(options.get("schedule_by_cost", True), bool):
        raise ValueError("schedule_by_cost must be a boolean")
    if not isinstance(options.get("dedup_em_molecules", True), bool):
        raise ValueError("dedup_em_molecules must be a boolean")
    max_em = options.get("max_em_molecules", 25000)
    if max_em is not None and (isinstance(max_em, bool) or not isinstance(max_em, int) or max_em < 0):
        raise ValueError("max_em_molecules must be None or a non-negative integer")
    max_cube_mb = options.get("max_likelihood_cube_mb", 512)
    if max_cube_mb is not None and (
        isinstance(max_cube_mb, bool)
        or not isinstance(max_cube_mb, (int, float))
        or max_cube_mb < 0
        or max_cube_mb != max_cube_mb
        or max_cube_mb == float("inf")
    ):
        raise ValueError("max_likelihood_cube_mb must be None or a finite non-negative number")
    return options

"""Frozen SCAPE-v2.1-compatible defaults and validation."""

DEFAULTS = {
    "assignment_mode": "high-confidence",
    # summary: keep final state / BIC / ELBO scalars / production QC only.
    # full: also retain per-iteration log-joint, responsibility, and selection traces.
    "audit_level": "summary",
    "cluster_radius": 50,
    "direct_mapq": 30,
    "direct_softclip": 2,
    "endpoint_bandwidth": 3.0,
    "gene_tag": "GX",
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
    if options["n_min_apa"] < 1 or options["n_max_apa"] < options["n_min_apa"]:
        raise ValueError("require 1 <= n_min_apa <= n_max_apa")
    if options["min_reads"] < 0:
        raise ValueError("min_reads must be non-negative")
    if options["assignment_mode"] not in {"scape-compatible", "high-confidence"}:
        raise ValueError("invalid assignment_mode")
    if options.get("audit_level", "summary") not in {"summary", "full"}:
        raise ValueError("audit_level must be 'summary' or 'full'")
    if not isinstance(options.get("stream_regions", True), bool):
        raise ValueError("stream_regions must be a boolean")
    if not isinstance(options.get("schedule_by_cost", True), bool):
        raise ValueError("schedule_by_cost must be a boolean")
    return options

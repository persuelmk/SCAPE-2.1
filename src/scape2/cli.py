"""Command-line interface."""

import os

# Prevent BLAS/OpenMP thread oversubscription across multi-process workers.
for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys
import tempfile

import pysam

from . import __version__
from .config import DEFAULTS, validate
from .prepare import prepare
from .runner import Inputs, run


def celescope_r1_options(bam_path):
    """Recognize the STARsolo R1/R2/R1 layout with an unambiguous R1 clip."""
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        programs = bam.header.to_dict().get("PG", [])
    clips = set()
    for program in programs:
        if program.get("PN") != "STAR":
            continue
        try:
            tokens = shlex.split(program.get("CL", ""))
        except ValueError:
            return {}
        flags = {}
        values = []
        for token in tokens:
            if token.startswith("--"):
                if token in flags:
                    return {}
                values = []
                flags[token] = values
            else:
                values.append(token)
        files = flags.get("--readFilesIn", [])
        clip = flags.get("--clip5pNbases", [])
        if (len(files) != 3 or files[0] != files[2] or files[0] == files[1]
                or flags.get("--soloType") != ["CB_UMI_Complex"]
                or flags.get("--soloBarcodeMate") != ["0"]
                or flags.get("--soloStrand") != ["Reverse"]
                or len(clip) != 2 or not clip[0].isascii() or not clip[0].isdigit()
                or clip[1] != "0"):
            return {}
        clips.add(int(clip[0]))
    if len(clips) != 1:
        return {}
    return {
        "r1_known_terminal_clip": clips.pop(),
        "r1_structure_policy": "if-present",
        "r1_orientation": "opposite",
        "require_valid_bam_identity": True,
    }


def _bam_references(bam_path: Path) -> frozenset[str]:
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        return frozenset(bam.references)


def _add_quantify_args(subparser):
    region_group = subparser.add_mutually_exclusive_group(required=True)
    region_group.add_argument("--regions", "--bed", dest="regions", type=Path,
                              help="Precomputed 4-column 1-based regions TSV")
    region_group.add_argument("--gtf", type=Path,
                              help="GENCODE or Ensembl GTF(.gz); auto-extracts 3' terminal-exon regions")
    bam_group = subparser.add_mutually_exclusive_group(required=True)
    bam_group.add_argument("--bam", "--bam-paired", dest="bam_paired", type=Path,
                           help="Indexed coordinate-sorted paired or R2-only BAM")
    bam_group.add_argument("--bam-r2", type=Path, help="Legacy R2 BAM (requires --bam-r1)")
    subparser.add_argument("--bam-r1", type=Path, help="Legacy R1 BAM (used with --bam-r2)")
    subparser.add_argument("--barcodes", type=Path, help="Optional exact CB whitelist")
    subparser.add_argument("--out", required=True, type=Path, help="Output directory (must not exist)")
    subparser.add_argument("--merge-gap", type=int, default=500,
                           help="Max bp gap to merge same-strand terminal exons when using --gtf (default: 500)")
    subparser.add_argument("--tag", default="CB,UB")
    subparser.add_argument("--gene-tag", default=None)
    subparser.add_argument("--cores", type=int, default=1)
    subparser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                           help="Execution device (CPU multi-core is default and recommended; cuda requires --cores 1)")
    subparser.add_argument("--seed", type=int, default=0)
    subparser.add_argument("--n-min-apa", type=int, default=None)
    subparser.add_argument("--n-max-apa", type=int, default=None)
    subparser.add_argument("--min-reads", type=int, default=None)
    subparser.add_argument("--min-pa-gap", type=int, default=None)
    subparser.add_argument("--assignment-mode", choices=("scape-compatible", "high-confidence"),
                           default=None)
    subparser.add_argument("--min-posterior", type=float, default=None)
    subparser.add_argument("--min-posterior-margin", type=float, default=None)
    subparser.add_argument("--r1-structure-policy", choices=("require", "if-present", "ignore"), default=None)
    subparser.add_argument("--r1-structure-tag", default=None)
    subparser.add_argument("--r1-orientation", choices=("ignore", "same", "opposite"), default=None)
    subparser.add_argument("--audit-level", choices=("summary", "full"), default=None,
                           help="summary keeps production fields only; full retains EM/selection traces")
    subparser.add_argument("--stream-regions", dest="stream_regions", action="store_true", default=None,
                           help="Write each region to a temp shard then merge (default)")
    subparser.add_argument("--no-stream-regions", dest="stream_regions", action="store_false",
                           help="Keep all region results in memory until the end")
    subparser.add_argument("--schedule-by-cost", dest="schedule_by_cost", action="store_true", default=None,
                           help="On multi-core, submit long regions first (default)")
    subparser.add_argument("--no-schedule-by-cost", dest="schedule_by_cost", action="store_false",
                           help="Submit regions in file order even on multi-core")
    subparser.add_argument("--dedup-em", dest="dedup_em_molecules", action="store_true", default=None,
                           help="Deduplicate identical molecule geometries via lossless weighted EM in summary mode (default)")
    subparser.add_argument("--no-dedup-em", dest="dedup_em_molecules", action="store_false",
                           help="Disable geometry deduplication in EM")
    subparser.add_argument("--max-em-molecules", type=int, default=None,
                           help="Max unique geometries entering EM in summary mode before subsampling (0 disables; default: 25000)")
    subparser.add_argument("--max-likelihood-cube-mb", type=float, default=None,
                           help="Per-region likelihood cube+raw RAM ceiling in MiB in summary mode (0 disables; default: 512)")
    subparser.add_argument("--deeppasta", action="store_true", help="Filter final PAS with DeepPASTA")
    subparser.add_argument("--fasta", type=Path,
                           help="Indexed genome FASTA for automatic R2 junction detection and DeepPASTA")
    # Keep v0.2.0 command lines valid.
    subparser.add_argument("--r2-junctions", choices=("off", "seed", "adaptive"), help=argparse.SUPPRESS)
    subparser.add_argument("--r2-min-umis", type=int, help=argparse.SUPPRESS)
    subparser.add_argument("--r2-min-cells", type=int, help=argparse.SUPPRESS)
    subparser.add_argument("--deeppasta-dir", type=Path, help="Directory containing the predictor, weights and RNAshapes")
    subparser.add_argument("--deeppasta-python", help="Python executable for the DeepPASTA environment")
    subparser.add_argument("--deeppasta-species", choices=("Mouse", "Human"))
    subparser.add_argument("--deeppasta-threshold", type=float, default=0.5)
    subparser.add_argument("--deeppasta-device", choices=("cpu", "cuda"), default="cuda",
                           help="DeepPASTA prediction device (default: cuda)")
    subparser.add_argument("--options-json", type=Path, help="Override advanced frozen options")


def parser():
    p = argparse.ArgumentParser(prog="scape2")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Extract SCAPE-style 3' terminal-exon regions from GTF")
    prep.add_argument("--gtf", required=True, type=Path)
    prep.add_argument("--out", required=True, type=Path)
    prep.add_argument("--merge-gap", type=int, default=500,
                      help="Max bp gap to merge same-strand terminal exons (default: 500; mito never bridges gaps)")
    q = sub.add_parser("quantify", help="Call and quantify PAS from R1/R2 evidence (accepts --regions or --gtf)")
    _add_quantify_args(q)
    r = sub.add_parser("run", help="One-step workflow: prepare regions from --gtf (or use --regions) and quantify")
    _add_quantify_args(r)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        try:
            n_regions = prepare(args.gtf, args.out, merge_gap=args.merge_gap)
            print(f"scape2: wrote {n_regions} regions to {args.out}")
            return 0
        except (OSError, ValueError) as exc:
            print(f"scape2: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if args.device == "cuda" and args.cores != 1:
        parser().error("--device cuda currently requires --cores 1")
    overrides = {}
    if args.options_json:
        try:
            overrides = json.loads(args.options_json.read_text())
            if not isinstance(overrides, dict):
                raise ValueError("options JSON must contain an object")
        except (OSError, ValueError) as exc:
            print(f"scape2: invalid options JSON: {exc}", file=sys.stderr)
            return 1
    if args.bam_paired and args.fasta and args.r2_junctions is None:
        overrides.setdefault("r2_junctions", "auto")
    if args.fasta and (args.r2_junctions or overrides.get("r2_junctions", "off")) != "off":
        overrides["r2_junction_fasta"] = str(args.fasta.resolve())
    for name in ("r2_junctions", "r2_min_umis", "r2_min_cells", "gene_tag", "n_min_apa", "n_max_apa", "min_reads", "min_pa_gap",
                 "assignment_mode", "min_posterior", "min_posterior_margin",
                 "r1_structure_tag", "audit_level", "r1_structure_policy", "r1_orientation",
                 "stream_regions", "schedule_by_cost", "dedup_em_molecules",
                 "max_em_molecules", "max_likelihood_cube_mb"):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    try:
        options = validate(dict(DEFAULTS, **overrides))
    except (TypeError, ValueError) as exc:
        parser().error(str(exc))
    if options["r2_junctions"] != "off" and not args.bam_paired:
        parser().error("--r2-junctions requires --bam")
    if options["audit_level"] == "full":
        incompatible = []
        if overrides.get("dedup_em_molecules") is True:
            incompatible.append("--dedup-em")
        if (overrides.get("max_em_molecules") or 0) > 0:
            incompatible.append("--max-em-molecules")
        if (overrides.get("max_likelihood_cube_mb") or 0) > 0:
            incompatible.append("--max-likelihood-cube-mb")
        if incompatible:
            parser().error(
                f"{', '.join(incompatible)} cannot be combined with --audit-level full "
                "(full audit retains exact per-molecule traces; use --audit-level summary)"
            )
    os.environ["SCAPE2_DEVICE"] = args.device
    if options["r2_junctions"] in ("seed", "adaptive"):
        print(f"scape2: R2-only junction mode {options['r2_junctions']}, R1 disabled", file=sys.stderr)
    elif args.bam_paired:
        try:
            detected = celescope_r1_options(args.bam_paired)
        except (OSError, ValueError) as exc:
            print(f"scape2: could not inspect BAM header: {exc}", file=sys.stderr)
            return 1
        if options["r2_junctions"] == "auto":
            print("scape2: automatic PAS evidence per region: R1, R2 junctions, then fragment EM",
                  file=sys.stderr)
        if detected:
            print(f"scape2: BAM header specifies 3′ STARsolo with R1 clip "
                  f"{detected['r1_known_terminal_clip']} bp; explicit options take precedence",
                  file=sys.stderr)
            options = dict(DEFAULTS, **detected)
            options.update(overrides)
        elif options["r2_junctions"] != "auto":
            print("scape2: no unambiguous 3′ STARsolo R1 profile in BAM header; "
                  "keeping configured R1 settings", file=sys.stderr)
    if args.bam_paired:
        if args.bam_r1 is not None:
            parser().error("--bam-r1 cannot be combined with --bam")
        bam_r1 = bam_r2 = args.bam_paired
    else:
        if args.bam_r1 is None:
            parser().error("--bam-r1 is required with --bam-r2; use --bam for one BAM")
        bam_r1, bam_r2 = args.bam_r1, args.bam_r2
    options["paired_bam_mode"] = args.bam_paired is not None
    options["execution_device"] = args.device

    if args.deeppasta:
        from .deeppasta import settings
        try:
            options["deeppasta"] = settings(
                args.fasta, args.deeppasta_dir, args.deeppasta_python,
                args.deeppasta_species, args.deeppasta_threshold, args.deeppasta_device,
            )
        except (OSError, ValueError) as exc:
            print(f"scape2: {exc}", file=sys.stderr)
            return 1

    regions_path = args.regions
    temp_dir = None
    if args.gtf is not None:
        if args.out.exists():
            print(f"scape2: FileExistsError: {args.out}", file=sys.stderr)
            return 1
        try:
            allowed_chroms = _bam_references(bam_r2)
            temp_dir = Path(tempfile.mkdtemp(prefix="scape2_regions_"))
            regions_path = temp_dir / "prepared_regions.tsv"
            n_regions = prepare(
                args.gtf,
                regions_path,
                merge_gap=args.merge_gap,
                allowed_chroms=allowed_chroms,
            )
            print(f"scape2: prepared {n_regions} 3' regions from {args.gtf} matching BAM references",
                  file=sys.stderr)
        except (OSError, ValueError) as exc:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"scape2: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    try:
        record = run(Inputs(regions_path, bam_r1, bam_r2, args.barcodes, args.tag, args.gtf),
                     args.out, options, args.cores, args.seed)
    except Exception as exc:
        print(f"scape2: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    print(json.dumps({"out": str(args.out.resolve()), "summary": record["summary"], "wall_seconds": record["wall_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

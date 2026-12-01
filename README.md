# SCAPE2

SCAPE2 is a clean, reproducible Python implementation of the `SCAPE-v2.1` single-cell alternative polyadenylation (APA) model.

## Install

```bash
pip install -e '.[speed]'
```

Minimal runtime dependencies are NumPy, pysam, and Numba (used for default strict-order float64 likelihood prep and M-step). Single-thread BLAS/OpenMP defaults (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) are set automatically in `scape2.cli` to avoid thread oversubscription during multi-core runs.

## Quick Start

### Option A: One-step run directly from GTF + BAM (Recommended)

Supports both **GENCODE** (`gene_type`/`transcript_type`, `chr`-prefixed, `lncRNA`) and **Ensembl** (`gene_biotype`/`transcript_biotype`, `lincRNA`/`antisense`/`lncRNA`) GTF/GTF.gz annotations. Automatically extracts SCAPE-style 3′ terminal-exon (3′UTR) windows matching the BAM reference chromosomes (mitochondrial chromosomes `MT`/`chrM` merge overlaps only without 500 bp bridging), saves `prepared_regions.tsv` into `--out`, and runs quantification:

```bash
scape2 run \
  --gtf /path/to/annotation.gtf.gz \
  --bam paired.sorted.bam \
  --out results/run1 \
  --cores 8
```

`scape2 quantify` also accepts `--gtf` directly as an alternative to `--regions`.

### Option B: Two-step prepare + quantify (Reusable regions file)

```bash
scape2 prepare --gtf annotation.gtf.gz --out regions.tsv
scape2 quantify --regions regions.tsv --bam paired.sorted.bam --out results/run1 --cores 8
```

### Input & Options Notes

- **Single-BAM mode (`--bam` / `--bam-paired`)**: separates mates by SAM read1/read2 flags and joins by read name. A recognized CeleScope-PE 3′ STARsolo header automatically supplies the R1 5′ clip and enables R1 direct PAS evidence; missing mates fall back to R2 only.
- **Legacy two-BAM mode**: `--bam-r1` and `--bam-r2` remain available.
- **Cell whitelist**: pass `--barcodes filtered/barcodes.tsv.gz` when explicit CB filtering is desired.
- **Execution & memory defaults**: CPU multi-core (`--device cpu --cores N`), `--audit-level summary`, `--stream-regions`, and `--schedule-by-cost` are all enabled by default. Use `--audit-level full` only when debugging EM/selection traces.
- **Main outputs**: `pas_candidates.tsv`, `pas_quantification.tsv`, `cell_pas_counts.tsv.gz`, `pasite.csv.gz`, `molecule_assignments.tsv.gz`, `read_pas_assignments.tsv.gz`, `region_qc.tsv`, `r1_seed_audit.tsv`, `run_summary.json`, `run_record.json`, `region_timing.json` (plus `prepared_regions.tsv` when using `--gtf`).

## Scientific Parity & Performance

- Source of scientific truth: frozen `SCAPE-v2.1` commit `e43a33159203c89e9db7c348749d864c1a6b9883`.
- Reused numerical code is recorded in `docs/REUSED_SOURCE_MANIFEST.tsv`.
- Strict float64 CPU optimizations preserve all 9 scientific output tables byte-for-byte against the baseline (see `docs/SCIENTIFIC_PARITY.md`, `TEST_REPORT.md`, and `docs/PERFORMANCE_ACCELERATION_20261124.md`).
- 42-region testis chr1 benchmark: 157.92 s (original 1-core) -> 87.32 s (optimized 1-core) -> 35.37 s (optimized 4-core CPU). Hybrid CUDA (90.19 s) is slower than optimized 1-core CPU on this panel, so CPU multi-core remains the default.

# SCAPE2

SCAPE2 is a clean, reproducible Python implementation of the `SCAPE-v2.1` single-cell alternative polyadenylation (APA) model.

## Installation

SCAPE2 supports **Python 3.11–3.13**. Core runtime dependencies (`numpy`, `pysam`, `numba`) are installed automatically.

### Option 1: Conda environment (Recommended)

```bash
git clone https://github.com/persuelmk/SCAPE-2.1.git
cd SCAPE-2.1

conda create -n scape2 python=3.12 -y
conda activate scape2

pip install -e .
scape2 --version
```

> Tip: if `pysam` compilation fails on a minimal Linux system without zlib/htslib headers, install `pysam` via bioconda first:
> ```bash
> conda install -c conda-forge -c bioconda pysam -y
> pip install -e .
> ```

### Option 2: Python `venv`

```bash
git clone https://github.com/persuelmk/SCAPE-2.1.git
cd SCAPE-2.1

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
scape2 --version
```

### Option 3: Direct one-line install from GitHub

```bash
pip install git+https://github.com/persuelmk/SCAPE-2.1.git
```

### Optional: Run unit tests

```bash
pip install -e '.[test]'
pytest
```

Single-thread BLAS/OpenMP defaults (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) are configured automatically inside `scape2.cli` to prevent thread oversubscription during multi-core runs.

## Quick Start

### Option A: One-step run directly from GTF + BAM (Recommended)

Supports both **GENCODE** (`gene_type`/`transcript_type`, `chr`-prefixed, `lncRNA`) and **Ensembl** (`gene_biotype`/`transcript_biotype`, `lincRNA`/`antisense`/`lncRNA`) GTF/GTF.gz annotations. Automatically extracts SCAPE-style 3′ terminal-exon (3′UTR) windows matching the BAM reference chromosomes (mitochondrial chromosomes `MT`/`chrM` merge overlaps only without 500 bp bridging), saves `prepared_regions.tsv` into `--out`, and runs quantification:

```bash
scape2 run \
  --gtf /path/to/annotation.gtf.gz \
  --bam paired.sorted.bam \
  --out ./outdir \
  --cores 8
```

`scape2 quantify` also accepts `--gtf` directly as an alternative to `--regions`.

### Option B: Two-step prepare + quantify (Reusable regions file)

```bash
scape2 prepare --gtf annotation.gtf.gz --out regions.tsv
scape2 quantify --regions regions.tsv --bam paired.sorted.bam --out ./outdir --cores 8
```

### Input & Options Notes

- **Output directory (`--out`)**: target output directory path (e.g. `./outdir`); must not already exist before running.
- **Single-BAM mode (`--bam` / `--bam-paired`)**: separates mates by SAM read1/read2 flags and joins by read name. A recognized CeleScope-PE 3′ STARsolo header automatically supplies the R1 5′ clip and enables R1 direct PAS evidence; missing mates fall back to R2 only. An unpaired alignment without a read1 flag can also supply R2 evidence.
- **R1 seeds**: the CDF caller refines peak coordinates to observed R1 endpoints, then groups adjacent seeds at gaps of at most 25 bp and retains the strongest in each group. The R1 endpoint assignment radius is a separate 25 bp setting. The default model spacing (`--min-pa-gap`) is 20 bp.
- **Legacy two-BAM mode**: `--bam-r1` and `--bam-r2` remain available.
- **Cell whitelist**: pass `--barcodes filtered/barcodes.tsv.gz` when explicit CB filtering is desired.
- **Execution & memory defaults**: CPU multi-core (`--device cpu --cores N`), `--audit-level summary`, `--stream-regions`, and `--schedule-by-cost` are all enabled by default. Use `--audit-level full` only when debugging EM/selection traces.
- **Main outputs**: `pas_candidates.tsv`, `pas_quantification.tsv`, `cell_pas_counts.tsv.gz`, `pasite.csv.gz`, `molecule_assignments.tsv.gz`, `read_pas_assignments.tsv.gz`, `region_qc.tsv`, `r1_seed_audit.tsv`, `run_summary.json`, `run_record.json`, `region_timing.json` (plus `prepared_regions.tsv` when using `--gtf`).

## R2-only junction evidence (v0.2.0)

Use an indexed, coordinate-sorted BAM and a matching indexed genome FASTA.
The following command enables single-UMI candidates and a soft positional
preference for replicated junctions.

```bash
scape2 run --regions regions.tsv --bam reads.bam --fasta genome.fa \
  --r2-junctions adaptive --r2-min-umis 1 --r2-min-cells 1 \
  --cores 4 --out out_r2
```

- `off` (default) preserves the existing R1/R2 workflow.
- `seed` uses R2 junctions to initialize EM. A single UMI can propose a site.
- `adaptive` also weights each contributing molecule once when its endpoint
  lies within 8 bp of a selected seed supported by at least two UMIs. For
  distance d in bp from that endpoint to the model position, the PAS likelihood
  multiplier is 0.1 + 9.9 exp(−0.5 (d / 5)²). This experimental score permits
  competing positions. The model retains its 9 bp grid.
- Both enabled modes use only R2 or unpaired alignments from `--bam`. Set
  `--r2-min-umis 3 --r2-min-cells 2` for more conservative seeding.
  The usual final PAS filters, including the five-UMI default, still apply.

Junction reads require NH=1 and a transcript-oriented 3′ soft clip of at least
5 bases with at least 80% A and 4 A in the first 5 bases. These checks run
before and after extending the exact reference match. The downstream 20 bases
must contain fewer than 12 A and no run of six A. At least two of the first
five tail bases must disagree with the reference. Preserve soft clips and NH
when aligning. Reads without accepted junctions still contribute fragment
evidence. Endpoints spanning more than 8 bp within one cell/gene/UMI are
excluded from seeding. The read and molecule assignment tables include
`r2_junction` (1-based genomic coordinate, empty for missing evidence).
The output source remains `R2-novel` for R2 calls.

## Optional DeepPASTA filter

Install SCAPE2 as above. DeepPASTA runs in a separate Python environment
that can import PyTorch, NumPy, pandas, joblib and scikit-learn. Use the
DeepPASTA resource directory from Lriapa-Python
(`src/lriapa/resources/deeppasta`), including `apa_polya_predictor/`, the
species weights and `bin/RNAshapes.gz`. Use the package versions required by
that predictor and its model weights. The benchmark used PyTorch 2.0.1,
NumPy 1.26.4, pandas 2.2.2, joblib 1.4.2 and scikit-learn 1.5.1.

For GPU prediction, install a CUDA-enabled PyTorch build in the predictor
environment and check that `torch.cuda.is_available()` is true there. The
following Python 3.10 example installs CPU-only PyTorch for the explicit
`--deeppasta-device cpu` option:

```bash
python3.10 -m venv .venv-deeppasta
.venv-deeppasta/bin/python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
.venv-deeppasta/bin/python -m pip install numpy==1.26.4 pandas==2.2.2 joblib==1.4.2 scikit-learn==1.5.1
```

```bash
samtools faidx genome.fa  # once, if the FASTA has no index
scape2 run --gtf annotation.gtf.gz --bam mapped.bam --out ./out_dp --cores 8 \
  --deeppasta --fasta genome.fa --deeppasta-species Mouse \
  --deeppasta-dir /path/to/lriapa/resources/deeppasta \
  --deeppasta-python /path/to/deeppasta-env/bin/python
```

The filter is off by default. When enabled, DeepPASTA defaults to GPU
(`--deeppasta-device cuda`) at threshold 0.5. Set `--deeppasta-device cpu`
for CPU prediction. SCAPE2 quantification defaults to CPU independently
of the DeepPASTA device. Use a FASTA from the same build as the BAM.
With the filter enabled, `pas_candidates_scored.tsv` retains all scores.
Final counts and the PAS matrix contain passing sites. Molecules previously
hard-assigned to rejected sites are marked unassigned with their original PAS
ID in `pre_deeppasta_pas_id`. Posterior columns retain the original fitted
model evidence.

`pas_usage.tsv` reports pooled usage for each region. The `usage` column in
`cell_pas_counts.tsv.gz` is normalized separately for each region and cell.
Usage is the hard UMI count at a passing site divided by the total hard UMI
count across passing sites in that group. With a positive denominator the
values sum to 1. A sole passing site with hard support has usage 1. Groups
with no retained hard UMIs have blank usage.

## Scientific Parity & Performance

- Source of scientific truth: frozen `SCAPE-v2.1` commit `e43a33159203c89e9db7c348749d864c1a6b9883`.
- Reused numerical code is recorded in `docs/REUSED_SOURCE_MANIFEST.tsv`.
- Strict float64 CPU optimizations preserved all 9 scientific output tables byte-for-byte in the historical 42-region parity benchmark. The current R1 seed caller changes PAS selection intentionally (see `docs/SCIENTIFIC_PARITY.md`, `TEST_REPORT.md`, and `docs/PERFORMANCE_ACCELERATION_20261124.md`).
- 42-region testis chr1 benchmark: 157.92 s (original 1-core) -> 87.32 s (optimized 1-core) -> 35.37 s (optimized 4-core CPU). Hybrid CUDA (90.19 s) is slower than optimized 1-core CPU on this panel, so CPU multi-core remains the default.

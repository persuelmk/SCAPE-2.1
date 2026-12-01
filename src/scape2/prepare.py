"""Extract SCAPE-style 3'UTR analysis windows (terminal exons) from GTF.

Compatible with both GENCODE (gene_type/transcript_type, chr-prefixed, lncRNA)
and Ensembl (gene_biotype/transcript_biotype, numeric chroms, lincRNA/antisense/lncRNA)
annotations, including coordinate-sorted GTFs where gene/transcript lines may appear
before or after exon lines. Coordinates are 1-based inclusive.
"""
from __future__ import annotations

import gzip
from pathlib import Path
import re

DEFAULT_GENE_BIOTYPES = frozenset({
    "protein_coding",
    "lincRNA",
    "antisense",
    "lncRNA",
})
EXCLUDED_TRANSCRIPT_BIOTYPES = frozenset({"retained_intron"})
MITO_CHROMS = frozenset({"MT", "CHRM", "M"})

_ATTR_RE = re.compile(
    r'([A-Za-z0-9_.-]+)(?:\s+"([^"]*)"|\s+([^;\s]+)|=([^;]+))'
)


def parse_gtf_attributes(field: str) -> dict[str, str]:
    """Parse GTF column 9 attributes (quoted, unquoted, or key=value)."""
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(field):
        key = match.group(1)
        val = match.group(2)
        if val is None:
            val = match.group(3) if match.group(3) is not None else match.group(4)
        if val is not None:
            val = val.strip().strip('"')
            if key not in attrs:
                attrs[key] = val
    return attrs


def _fast_quoted_attr(attr_str: str, token: str) -> str:
    """Fast extraction for standard GTF `key "value"` attributes."""
    idx = attr_str.find(token)
    while idx > 0 and attr_str[idx - 1] not in (" ", "\t", ";"):
        idx = attr_str.find(token, idx + 1)
    if idx < 0:
        return ""
    start = idx + len(token)
    end = attr_str.find('"', start)
    return attr_str[start:end] if end > start else ""


def extract_regions(
    gtf: str | Path,
    *,
    merge_gap: int = 500,
    gene_biotypes: set[str] | frozenset[str] = DEFAULT_GENE_BIOTYPES,
    allowed_chroms: set[str] | frozenset[str] | None = None,
) -> list[tuple[str, str, int, int]]:
    """Parse GTF and return merged (chrom, strand, start1, end1) 3' terminal exons."""
    gtf_path = Path(gtf)
    if not gtf_path.is_file():
        raise FileNotFoundError(gtf_path)
    if merge_gap < 0:
        raise ValueError("merge_gap must be non-negative")

    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    # Track terminal exon per (chrom, strand, transcript_id) plus biotype fallbacks
    # so GTFs carrying biotypes only on gene/transcript rows still parse cleanly.
    terminal_exons: dict[tuple[str, str, str], tuple[int, int]] = {}
    tx_gene_id: dict[str, str] = {}
    gene_biotype_map: dict[str, str] = {}
    tx_gene_biotype: dict[str, str] = {}
    tx_biotype_map: dict[str, str] = {}

    fast = _fast_quoted_attr
    with opener(gtf_path, "rt") as handle:
        for line in handle:
            if not line or line[0] == "#":
                continue
            if "\texon\t" not in line and "\ttranscript\t" not in line and "\tgene\t" not in line:
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 9:
                continue
            feature = fields[2]
            if feature != "exon" and feature != "transcript" and feature != "gene":
                continue
            strand = fields[6]
            if strand != "+" and strand != "-":
                continue

            attr_str = fields[8]
            if '"' in attr_str:
                gid = fast(attr_str, 'gene_id "')
                tid = fast(attr_str, 'transcript_id "') if feature != "gene" else ""
                gtype = fast(attr_str, 'gene_type "') or fast(attr_str, 'gene_biotype "')
                ttype = (
                    fast(attr_str, 'transcript_type "') or fast(attr_str, 'transcript_biotype "')
                    if feature != "gene" else ""
                )
            else:
                attrs = parse_gtf_attributes(attr_str)
                gid = attrs.get("gene_id", "")
                tid = attrs.get("transcript_id", "")
                gtype = attrs.get("gene_type") or attrs.get("gene_biotype") or ""
                ttype = attrs.get("transcript_type") or attrs.get("transcript_biotype") or ""

            if feature == "gene":
                if gid and gtype and gid not in gene_biotype_map:
                    gene_biotype_map[gid] = gtype
                continue

            if not tid:
                # Fallback for mixed quoted/unquoted attribute rows
                attrs = parse_gtf_attributes(attr_str)
                gid = gid or attrs.get("gene_id", "")
                tid = attrs.get("transcript_id", "")
                gtype = gtype or attrs.get("gene_type") or attrs.get("gene_biotype") or ""
                ttype = ttype or attrs.get("transcript_type") or attrs.get("transcript_biotype") or ""
                if not tid:
                    continue

            if gid and gtype and gid not in gene_biotype_map:
                gene_biotype_map[gid] = gtype

            # Fast reject when biotype is already explicitly present on this row
            if gtype and gtype not in gene_biotypes:
                continue
            if ttype and ttype in EXCLUDED_TRANSCRIPT_BIOTYPES:
                tx_biotype_map[tid] = ttype
                continue

            if gid and tid not in tx_gene_id:
                tx_gene_id[tid] = gid
            if gtype and tid not in tx_gene_biotype:
                tx_gene_biotype[tid] = gtype
            if ttype and tid not in tx_biotype_map:
                tx_biotype_map[tid] = ttype

            if feature != "exon":
                continue

            start = int(fields[3])
            end = int(fields[4])
            if start < 1 or end < start:
                raise ValueError(f"invalid GTF exon coordinates: {fields[0]}:{start}-{end}")

            key = (fields[0], strand, tid)
            old = terminal_exons.get(key)
            if old is None:
                terminal_exons[key] = (start, end)
            elif strand == "+":
                if end > old[1] or (end == old[1] and start < old[0]):
                    terminal_exons[key] = (start, end)
            else:
                if start < old[0] or (start == old[0] and end > old[1]):
                    terminal_exons[key] = (start, end)

    raw_intervals: list[tuple[str, str, int, int]] = []
    gtf_chroms: set[str] = set()
    for (chrom, strand, tid), (start, end) in terminal_exons.items():
        biotype = tx_gene_biotype.get(tid) or gene_biotype_map.get(tx_gene_id.get(tid, ""), "")
        if biotype not in gene_biotypes:
            continue
        tx_type = tx_biotype_map.get(tid, "")
        if tx_type in EXCLUDED_TRANSCRIPT_BIOTYPES:
            continue
        gtf_chroms.add(chrom)
        raw_intervals.append((chrom, strand, start, end))

    if not raw_intervals:
        raise ValueError(
            f"no valid 3' terminal-exon regions extracted from {gtf_path}; "
            f"check that the GTF contains exon features with gene_type/gene_biotype in {sorted(gene_biotypes)}"
        )

    if allowed_chroms is not None:
        filtered = [iv for iv in raw_intervals if iv[0] in allowed_chroms]
        if not filtered:
            gtf_sample = sorted(gtf_chroms)[:5]
            bam_sample = sorted(allowed_chroms)[:5]
            raise ValueError(
                f"GTF chromosomes {gtf_sample} have zero overlap with BAM reference chromosomes {bam_sample} "
                "(check chr-prefix / genome build compatibility, e.g. GENCODE chr1 vs Ensembl 1)"
            )
        raw_intervals = filtered

    raw_intervals.sort()
    merged: list[tuple[str, str, int, int]] = []
    for chrom, strand, start, end in raw_intervals:
        is_mito = chrom.upper() in MITO_CHROMS
        # Match original SCAPE: mitochondrial genes are tightly packed, so merge
        # overlapping intervals only instead of bridging across 500 bp gaps.
        if merged and merged[-1][0:2] == (chrom, strand):
            prev_end = merged[-1][3]
            threshold = prev_end if is_mito else prev_end + merge_gap + 1
            if start <= threshold:
                merged[-1] = (chrom, strand, merged[-1][2], max(end, prev_end))
                continue
        merged.append((chrom, strand, start, end))
    return merged


def prepare(
    gtf: str | Path,
    output: str | Path,
    merge_gap: int = 500,
    *,
    allowed_chroms: set[str] | frozenset[str] | None = None,
    overwrite: bool = False,
) -> int:
    """Extract SCAPE-style 3' terminal-exon regions from a GTF and write 4-col TSV."""
    merged = extract_regions(gtf, merge_gap=merge_gap, allowed_chroms=allowed_chroms)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with out_path.open(mode) as handle:
        for chrom, strand, start, end in merged:
            handle.write(f"{chrom}\t{start}\t{end}\t{strand}\n")
    return len(merged)

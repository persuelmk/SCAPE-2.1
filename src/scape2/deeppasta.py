"""Optional scoring with an external DeepPASTA installation."""
import csv
import gzip
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pysam


def settings(fasta, resources, python, species, threshold, device):
    if not fasta or not resources or not species:
        raise ValueError("--deeppasta requires --fasta, --deeppasta-dir and --deeppasta-species")
    fasta, root = Path(fasta).resolve(), Path(resources).resolve()
    for path in (fasta, Path(str(fasta) + ".fai"), root / "bin/RNAshapes.gz",
                 root / "weights" / species, root / "apa_polya_predictor/cli.py"):
        if not path.exists():
            raise FileNotFoundError(path)
    executable = shutil.which(python or sys.executable)
    if executable is None:
        raise FileNotFoundError(python)
    if not 0 <= threshold <= 1:
        raise ValueError("--deeppasta-threshold must be between 0 and 1")
    return dict(fasta=str(fasta), root=str(root), python=executable,
                species=species, threshold=threshold, device=device)


def score_candidates(candidates, out, cfg):
    root = Path(cfg["root"])
    work = Path(out).resolve() / "deeppasta"
    work.mkdir(exist_ok=False)
    fasta = work / "input.fa"
    predictions = work / "predictions.tsv"
    log = work / "predictor.log"
    # A genomic PAS may appear in more than one region. Score its sequence once.
    unique = {row["pas_id"]: row for row in candidates}
    if not unique:
        return {}
    complement = str.maketrans("ACGTN", "TGCAN")
    with pysam.FastaFile(cfg["fasta"]) as ref, fasta.open("w") as handle:
        names = set(ref.references)
        for pid, row in unique.items():
            chrom, pos = row["chrom"], int(row["position"])
            alias = chrom.removeprefix("chr") if chrom.startswith("chr") else "chr" + chrom
            contig = chrom if chrom in names else alias
            if contig not in names or not 1 <= pos <= ref.get_reference_length(contig):
                raise ValueError(f"PAS {pid} is outside the reference FASTA")
            seq = ref.fetch(contig, max(0, pos - 121), pos + 119).upper()
            if row["strand"] == "-":
                seq = seq.translate(complement)[::-1]
            pad = 240 - len(seq)
            handle.write(f">{pid}\n{'N' * (pad // 2)}{seq}{'N' * (pad - pad // 2)}\n")
    rnashapes = work / "RNAshapes"
    with gzip.open(root / "bin/RNAshapes.gz", "rb") as source, rnashapes.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    rnashapes.chmod(0o755)
    cmd = [cfg["python"], "-m", "apa_polya_predictor.cli", "-i", str(fasta),
           "-s", cfg["species"], "-m", "deeppasta", "-t", str(cfg["threshold"]),
           "-o", str(predictions), "--weights_dir", str(root / "weights"),
           "--device", cfg["device"], "--rnashapes_bin", str(rnashapes)]
    with log.open("w") as handle:
        proc = subprocess.run(cmd, cwd=root, env={**os.environ, "PYTHONPATH": str(root)},
                              stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"DeepPASTA failed (exit {proc.returncode}); see {log}")
    scores = {}
    with predictions.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            pid = row["header"]
            prob = float(row["deeppasta_prob"])
            if pid in scores or not math.isfinite(prob) or not 0 <= prob <= 1:
                raise ValueError(f"invalid or duplicate DeepPASTA score for {pid}")
            scores[pid] = prob
    if scores.keys() != unique.keys():
        raise ValueError("DeepPASTA prediction IDs do not match the submitted PAS IDs")
    return scores


def add_usage(count_rows, candidates):
    """Normalize retained hard UMI counts within each region and within each cell."""
    totals, by_cell, pooled = {}, {}, {}
    for row in count_rows:
        region, cell, pid = row["region"], row["cell_barcode"], row["pas_id"]
        count = row["hard_umi_count"]
        totals[region] = totals.get(region, 0) + count
        by_cell[region, cell] = by_cell.get((region, cell), 0) + count
        pooled[region, pid] = pooled.get((region, pid), 0) + count
    for row in count_rows:
        denom = by_cell[row["region"], row["cell_barcode"]]
        row["usage"] = row["hard_umi_count"] / denom if denom else None
    return [
        dict(region=c["region"], pas_id=c["pas_id"],
             hard_umi_count=pooled.get((c["region"], c["pas_id"]), 0),
             usage=(pooled.get((c["region"], c["pas_id"]), 0) / totals[c["region"]]
                    if totals.get(c["region"]) else None))
        for c in candidates
    ]

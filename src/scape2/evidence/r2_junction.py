"""R2 3-prime junction evidence, in genomic 1-based coordinates."""
from collections import Counter

import numpy as np

COMPLEMENT = str.maketrans('ACGTN', 'TGCAN')


def _tail_passes(tail):
    return len(tail) >= 5 and tail[:5].count('A') >= 4 and 5 * tail.count('A') >= 4 * len(tail)


def junction(read, reference, left, right):
    """Return the last templated base in transcript orientation, or None."""
    if not read.has_tag('NH') or read.get_tag('NH') != 1:
        return None
    reverse = read.is_reverse
    cigar = read.cigartuples
    sequence = read.query_sequence
    if not sequence or not cigar or len(cigar) < 2:
        return None
    op, count = cigar[0 if reverse else -1]
    adjacent = cigar[1 if reverse else -2][0]
    if op != 4 or count < 5 or adjacent not in (0, 7, 8):
        return None
    tail = sequence[:count].translate(COMPLEMENT)[::-1] if reverse else sequence[-count:]
    if not _tail_passes(tail):
        return None
    edge = read.reference_start if reverse else read.reference_end
    if not left <= edge + int(reverse) <= right:
        return None
    chrom = read.reference_name
    width = max(20, count + 5)
    if reverse:
        downstream = reference.fetch(chrom, max(0, edge-width), edge).upper()
        downstream = downstream.translate(COMPLEMENT)[::-1]
    else:
        downstream = reference.fetch(chrom, edge, min(edge+width, reference.get_reference_length(chrom))).upper()
    # Extend an exact templated prefix, then test the immediately adjacent tail.
    extension = 0
    for base, genomic in zip(tail, downstream):
        if base != genomic or base == 'N':
            break
        extension += 1
    tail = tail[extension:]
    downstream = downstream[extension:extension+20]
    position = edge + 1 - extension if reverse else edge + extension
    if not left <= position <= right or len(downstream) < 20:
        return None
    if not _tail_passes(tail):
        return None
    if 'AAAAAA' in downstream or downstream.count('A') >= 12:
        return None
    if sum(a != b for a, b in zip(tail[:5], downstream[:5])) < 2:
        return None
    return position


def molecule_endpoint(reads):
    endpoints = [r['r2_junction'] for r in reads if r['r2_junction'] is not None]
    if not endpoints or max(endpoints) - min(endpoints) > 8:
        return None
    return sorted(endpoints)[len(endpoints)//2]


def candidate_seeds(rows, min_gap, limit, min_umi=1, min_cells=1):
    # Leave a grid step of slack so snapping two peaks preserves min_gap.
    endpoints = [(r['r2_junction'], r['cb']) for r in rows
                 if r['r2_junction'] is not None]
    counts = Counter(pos for pos, _ in endpoints)
    sites = []
    for mode in sorted(counts, key=lambda p: (-counts[p], p)):
        if any(abs(mode - p) < min_gap + 9 for p, _ in sites):
            continue
        nearby = [(pos, cell) for pos, cell in endpoints if abs(pos - mode) <= 8]
        if len(nearby) >= min_umi and len({cell for _, cell in nearby}) >= min_cells:
            sites.append((mode, len(nearby)))
            if len(sites) == limit:
                break
    return sorted(sites)


def apply_endpoint_factor(loglik, molecules, positions):
    """Bounded 5 bp positional preference, one contribution per eligible UMI."""
    grid = np.asarray(positions)
    for index, molecule in enumerate(molecules):
        if molecule.r2_junction is None:
            continue
        distance = grid - molecule.r2_junction
        factor = np.log(0.1 + 9.9 * np.exp(-0.5 * (distance / 5.0)**2))
        loglik[..., index, :] += factor

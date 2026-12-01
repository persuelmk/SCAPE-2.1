"""R1 endpoint seed callers with LRIAPA-style global merging, valley-bounded local assignment, and minor-peak filtering."""
from collections import Counter
import numpy as np


def smooth(values, bandwidth, edge):
    data = np.asarray(values, dtype=float)
    if not len(data):
        return data.copy()
    radius = max(2, int(np.ceil(4 * bandwidth)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / max(bandwidth, 1.0)) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(data, (radius, radius), mode=edge), kernel, mode="valid")


def _merge_close_seeds(seeds, merge_distance, pos_key="position"):
    """LRIAPA-style global cross-interval merge_group: chain peaks within <= merge_distance and retain strongest."""
    if not seeds:
        return []
    ordered = sorted(seeds, key=lambda p: p[pos_key])
    groups = [[ordered[0]]]
    for p in ordered[1:]:
        if p[pos_key] - groups[-1][-1][pos_key] <= merge_distance:
            groups[-1].append(p)
        else:
            groups.append([p])
    retained = [
        max(g, key=lambda p: (p["score"], p["local_10"], p["density"], -p[pos_key]))
        for g in groups
    ]
    return sorted(retained, key=lambda p: p[pos_key])


def _compute_valleys(seed_list, curves, pos_key="position"):
    """Compute density-minimum valleys within shared intervals or midpoints across disjoint intervals."""
    valleys = []
    for a, b in zip(seed_list, seed_list[1:]):
        if a["region"] == b["region"]:
            grid, density, _ = curves[a["region"]]
            ia = int(np.clip(a[pos_key] - int(grid[0]), 0, len(grid) - 1))
            ib = int(np.clip(b[pos_key] - int(grid[0]), 0, len(grid) - 1))
            lo_i, hi_i = sorted((ia, ib))
            valleys.append(int(grid[lo_i + int(np.argmin(density[lo_i : hi_i + 1]))]))
        else:
            valleys.append(int((a[pos_key] + b[pos_key]) // 2))
    return valleys


def _bound_and_assign(seed_list, raw_sorted, curves, max_assign_distance):
    """LRIAPA bound_pas_intervals + assign_reads_to_pas: valley-bounded +-max_assign_distance nearest assignment."""
    if not seed_list:
        return []
    valleys = _compute_valleys(seed_list, curves, pos_key="center")
    bounded = []
    for i, p in enumerate(seed_list):
        c = int(p["center"])
        lo = c - max_assign_distance if i == 0 else max(valleys[i - 1] + 1, c - max_assign_distance)
        hi = c + max_assign_distance if i + 1 == len(seed_list) else min(valleys[i], c + max_assign_distance)
        if lo <= hi:
            bounded.append(dict(p, interval_start=int(lo), interval_end=int(hi)))
    if not bounded:
        return []
    centers = np.asarray([b["center"] for b in bounded], dtype=int)
    starts = np.asarray([b["interval_start"] for b in bounded], dtype=int)
    ends = np.asarray([b["interval_end"] for b in bounded], dtype=int)
    buckets = [[] for _ in bounded]
    for x in raw_sorted:
        elig = np.flatnonzero((starts <= x) & (x <= ends) & (np.abs(centers - x) <= max_assign_distance))
        if len(elig):
            best = int(elig[np.argmin(np.abs(centers[elig] - x))])
            buckets[best].append(int(x))
    return [(b, np.asarray(bucket, dtype=int)) for b, bucket in zip(bounded, buckets)]


def direct_pas(
    positions,
    radius=50,
    merge_distance=25,
    min_support=3,
    bandwidth=3.0,
    method="cdf",
    max_assign_distance=25,
    min_seed_usage=0.01,
):
    if method == "gaussian":
        return gaussian_pas(positions, radius, merge_distance, min_support, bandwidth)
    if method != "cdf":
        raise ValueError("method must be 'cdf' or 'gaussian'")
    if not positions:
        return []
    raw = np.sort(np.asarray(list(map(int, positions)), dtype=int))
    total_endpoints = len(raw)
    counts = Counter(raw.tolist())
    pos_arr = np.asarray(sorted(counts.keys()), dtype=int)
    cnt_arr = np.asarray([counts[int(p)] for p in pos_arr], dtype=int)

    anchors = sorted(int(p) for p, n in counts.items() if n >= min_support)
    if not anchors:
        return []

    win_half = max(10, int(round(merge_distance / 2.0)))
    intervals = []
    for p in anchors:
        lo, hi = p - win_half, p + win_half
        if intervals and lo <= intervals[-1][1] + 1:
            intervals[-1][1] = max(intervals[-1][1], hi)
        else:
            intervals.append([lo, hi])

    peaks = []
    curves = {}
    for rid, (lo, hi) in enumerate(intervals):
        grid = np.arange(lo, hi + 1, dtype=int)
        hist = np.asarray([counts.get(int(p), 0) for p in grid], dtype=float)
        n_local = float(hist.sum())
        if n_local < min_support or len(grid) < 3:
            continue
        cdf = np.cumsum(hist) / n_local
        density = smooth(np.gradient(smooth(cdf, bandwidth, "edge")), bandwidth, "edge")
        curves[rid] = (grid, density, n_local)
        maxima = [
            i
            for i, v in enumerate(density)
            if v >= (density[i - 1] if i else -np.inf)
            and v >= (density[i + 1] if i + 1 < len(density) else -np.inf)
            and v > 0
            and ((i > 0 and v > density[i - 1])
                 or (i + 1 < len(density) and v > density[i + 1]))
        ]
        if not maxima and len(density):
            maxima = [int(np.argmax(density))]
        for i in maxima:
            pos_i = int(grid[i])
            local_10 = int(cnt_arr[np.abs(pos_arr - pos_i) <= 10].sum())
            peaks.append(
                dict(
                    region=rid,
                    index=i,
                    position=pos_i,
                    density=float(density[i]),
                    score=float(density[i]) * n_local,
                    local_10=local_10,
                )
            )
    if not peaks:
        return []

    # Refine first so the merge distance is measured on observed endpoints.
    retained = sorted(peaks, key=lambda p: p["position"])
    valleys = _compute_valleys(retained, curves, pos_key="position")
    refined = []
    for i, p in enumerate(retained):
        left_open = (i == 0) or (retained[i - 1]["region"] != p["region"])
        right_open = (i + 1 == len(retained)) or (retained[i + 1]["region"] != p["region"])
        grid = curves[p["region"]][0]
        basin_lo = int(grid[0]) if left_open else valleys[i - 1] + 1
        basin_hi = int(grid[-1]) if right_open else valleys[i]
        if i > 0 and left_open:
            basin_lo = max(basin_lo, valleys[i - 1] + 1)
        if i + 1 < len(retained) and right_open:
            basin_hi = min(basin_hi, valleys[i])
        lo = max(basin_lo, p["position"] - 10)
        hi = min(basin_hi, p["position"] + 10)
        observed = [int(v) for v in counts if lo <= v <= hi]
        if not observed:
            continue
        maximum = max(counts[v] for v in observed)
        center = min(
            [v for v in observed if counts[v] == maximum],
            key=lambda v: (abs(v - p["position"]), v),
        )
        refined.append(dict(p, center=int(center), density_position=int(p["position"])))
    if not refined:
        return []

    # Merge neighboring seeds using their refined endpoint coordinates
    refined = _merge_close_seeds(refined, merge_distance, pos_key="center")

    # 3. LRIAPA-style valley + +-max_assign_distance local assignment & minor-peak filtering
    assigned = _bound_and_assign(refined, raw, curves, max_assign_distance)
    if not assigned:
        return []
    total_assigned = max(1, sum(len(bucket) for _, bucket in assigned))
    kept = [
        b
        for b, bucket in assigned
        if len(bucket) >= min_support
        and (len(bucket) / max(1, total_endpoints) >= min_seed_usage)
        and (len(bucket) / total_assigned >= min_seed_usage)
    ]
    if len(kept) < len(refined):
        assigned = _bound_and_assign(kept, raw, curves, max_assign_distance)

    result = []
    for b, bucket in assigned:
        if len(bucket) < min_support:
            continue
        result.append(
            dict(
                position=int(b["center"]),
                density_position=int(b["density_position"]),
                direct_support=int(len(bucket)),
                endpoint_median=int(np.median(bucket)),
                interval_start=int(b["interval_start"]),
                interval_end=int(b["interval_end"]),
                peak_density=float(b["density"]),
            )
        )
    return sorted(result, key=lambda x: x["position"])


def gaussian_pas(positions, radius, merge_distance, min_support, bandwidth):
    groups = []
    for p in sorted(map(int, positions)):
        if not groups or p - groups[-1][0] > radius:
            groups.append([p])
        else:
            groups[-1].append(p)
    calls = []
    for group in groups:
        if len(group) < min_support:
            continue
        grid = np.arange(min(group), max(group) + 1)
        counts = Counter(group)
        values = smooth([counts.get(int(p), 0) for p in grid], bandwidth, "constant")
        maxima = [
            i
            for i in range(len(grid))
            if values[i] >= values[max(0, i - 1)] and values[i] >= values[min(len(grid) - 1, i + 1)]
        ] or [int(np.argmax(values))]
        center = int(grid[max(maxima, key=lambda i: values[i])])
        calls.append(
            dict(
                position=center,
                direct_support=sum(abs(v - center) <= radius for v in group),
                endpoint_median=int(np.median(group)),
            )
        )
    result = []
    for c in sorted(calls, key=lambda x: x["position"]):
        if result and c["position"] - result[-1]["position"] <= merge_distance:
            old = result[-1]
            total = old["direct_support"] + c["direct_support"]
            old["position"] = int(
                round((old["position"] * old["direct_support"] + c["position"] * c["direct_support"]) / total)
            )
            old["direct_support"] = total
        else:
            result.append(dict(c))
    return result

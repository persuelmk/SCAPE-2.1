"""Tests for LRIAPA-style cross-interval R1 seed merging, bounded local assignment, and minor-peak filtering."""
from scape2.candidates.direct import direct_pas
from scape2.config import DEFAULTS, validate


def test_seed_merge_at_25_bp_boundary():
    for gap in (24, 25, 26):
        seeds = direct_pas([1000] * 80 + [1000 + gap] * 40)
        expected = [(1000, 120)] if gap <= 25 else [(1000, 80), (1026, 40)]
        assert [(seed["position"], seed["direct_support"]) for seed in seeds] == expected


def test_prex2_shadow_26_bp_away_remains_a_separate_seed():
    positions = (
        [11373696] * 5 + [11373697] * 18 + [11373698] * 7
        + [11373722] * 20 + [11373723] * 54 + [11373724] * 20
        + [11373903] * 40 + [11373904] * 150 + [11373905] * 37
    )
    seeds = direct_pas(positions)
    assert [s["position"] for s in seeds] == [11373697, 11373723, 11373904]
    assert [s["direct_support"] for s in seeds] == [30, 94, 227]


def test_minor_noise_seed_below_min_usage_filtered():
    # 500 endpoints at main PAS (1000) + 3 endpoints (<1% usage = 0.6%) at 1200 -> minor noise seed filtered
    positions = [1000] * 500 + [1200] * 3
    seeds = direct_pas(positions, merge_distance=25, min_support=3, max_assign_distance=25, min_seed_usage=0.01)
    assert [s["position"] for s in seeds] == [1000]


def test_true_tandem_pas_above_25bp_retained_with_disjoint_valley_bounds():
    # Two strong PAS 40 bp apart (1000 and 1040) -> both retained, strictly disjoint intervals
    positions = [1000] * 80 + [1001] * 20 + [1040] * 90 + [1041] * 25
    seeds = direct_pas(positions, merge_distance=25, min_support=3, max_assign_distance=25, min_seed_usage=0.01)
    assert [s["position"] for s in seeds] == [1000, 1040]
    assert seeds[0]["interval_end"] < seeds[1]["interval_start"]
    assert seeds[0]["interval_start"] == 975
    assert seeds[1]["interval_end"] == 1065


def test_small_interval_spike_never_overwrites_high_count_pas():
    # 45-UMI dispersed PAS around 2000 vs 4-UMI single-bp spike 22 bp away at 2022
    positions = [1999] * 12 + [2000] * 21 + [2001] * 12 + [2022] * 4
    seeds = direct_pas(positions, merge_distance=25, min_support=3, max_assign_distance=25, min_seed_usage=0.01)
    assert [s["position"] for s in seeds] == [2000]


def test_updated_defaults_valid():
    opts = validate(dict(DEFAULTS))
    assert opts["merge_distance"] == 25
    assert opts["min_pa_gap"] == 20
    assert opts["max_r1_reassign_distance"] == 25
    assert opts["min_r1_seed_usage"] == 0.01

"""P4: cost-aware submit order; merge/report order stays file order."""
from __future__ import annotations

from scape2.config import DEFAULTS, validate
from scape2.runner import region_cost, region_span, schedule_cases


def test_defaults_schedule():
    assert validate(dict(DEFAULTS))["schedule_by_cost"] is True


def test_region_cost_prefers_long_spans():
    short = "chr1\t10\t20\t+"
    long = "chr1\t10\t5000\t+"
    opts = dict(n_max_apa=5)
    assert region_span(long) > region_span(short)
    assert region_cost(long, opts) > region_cost(short, opts)


def test_schedule_cases_heavy_first_stable():
    opts = dict(n_max_apa=5, schedule_by_cost=True)
    cases = [
        {"case_id": "region_000001", "region": "chr1\t0\t100\t+"},
        {"case_id": "region_000002", "region": "chr1\t0\t9000\t+"},
        {"case_id": "region_000003", "region": "chr1\t0\t200\t+"},
        {"case_id": "region_000004", "region": "chr1\t0\t9000\t-"},  # same cost; tie by case_id
    ]
    ranked, original = schedule_cases(cases, opts, enabled=True)
    assert [c["case_id"] for c in original] == [c["case_id"] for c in cases]
    assert [c["case_id"] for c in ranked] == [
        "region_000002",  # 9000, earlier id
        "region_000004",  # 9000, later id
        "region_000003",
        "region_000001",
    ]
    # disabled keeps file order
    ranked2, _ = schedule_cases(cases, opts, enabled=False)
    assert [c["case_id"] for c in ranked2] == [c["case_id"] for c in cases]


if __name__ == "__main__":
    test_defaults_schedule()
    print("default OK")
    test_region_cost_prefers_long_spans()
    print("cost OK")
    test_schedule_cases_heavy_first_stable()
    print("schedule OK")

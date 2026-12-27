"""Known-answer tests for scripts/revision_power.py (synthetic numbers only)."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "revision_power", Path(__file__).resolve().parents[1] / "scripts" / "revision_power.py"
)
rp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rp)


def test_detectable_known_answer():
    # (1.6449 + 0.8416) * se for one-sided 5% and 80% power.
    assert rp.min_detectable(1.0) == pytest.approx(2.4864748605, abs=1e-6)


def test_power_at_the_detectable_effect_is_the_target():
    se = 0.044
    assert rp.power_at(rp.min_detectable(se), se) == pytest.approx(0.8, abs=1e-12)


def test_power_under_the_null_is_alpha():
    assert rp.power_at(0.0, 0.03) == pytest.approx(0.05, abs=1e-12)


def test_interval_known_answer():
    lo, hi = rp.normal_interval(1.0, 2.0)
    assert (lo, hi) == pytest.approx((1.0 - 3.919927969, 1.0 + 3.919927969), abs=1e-6)


def test_row_recovers_se_from_mean_and_t():
    r = rp.row("s", "u", "sig", -0.02, -0.5, 100.0)
    assert r["se_annual"] == pytest.approx(0.04)
    assert r["ci95_low"] < -0.02 < r["ci95_high"]


def test_bad_inputs_fail_loudly():
    with pytest.raises(ValueError):
        rp.min_detectable(0.0)
    with pytest.raises(ValueError):
        rp.row("s", "u", "sig", 0.01, 0.0, 10.0)


def test_active_row_standard_error_and_detectable():
    # active 2%, te 10%, 16 years: IR 0.2, t = 0.2 * 4 = 0.8, se = 2.5%.
    r = rp.active_row("f", "x", 0.02, 0.10, 0.2, 0.8)
    assert r["se_annual"] == pytest.approx(0.025)
    assert r["se_from_te_over_sqrt_years"] == pytest.approx(0.025)
    assert r["years_implied"] == pytest.approx(16.0)
    assert r["detectable_annual_80pct_power"] == pytest.approx(2.4864748605 * 0.025, abs=1e-8)
    assert r["ci95_low"] == pytest.approx(0.02 - 1.959963985 * 0.025, abs=1e-8)
    assert "outperformance over the index" in r["measure"]


def test_spread_rows_are_labelled_as_spreads():
    r = rp.row("s", "u", "sig", -0.02, -0.5, 100.0)
    assert "spread" in r["measure"]


def test_two_sided_detectable_known_answer():
    # (1.9600 + 0.8416) * se, always larger than the one-sided figure.
    assert rp.min_detectable_two_sided(1.0) == pytest.approx(2.8015852181, abs=1e-6)
    assert rp.min_detectable_two_sided(0.03) > rp.min_detectable(0.03)

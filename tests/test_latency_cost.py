from __future__ import annotations

import pytest

from indicparse.eval.latency_cost import (
    HardwareRate,
    TokenPrice,
    api_cost_per_1000,
    latency_summary,
    nearest_rank,
    self_hosted_cost_per_1000,
)


def test_nearest_rank_matches_d10_definition() -> None:
    values = [0.4, 0.1, 0.3, 0.2]
    assert nearest_rank(values, 50.0) == 0.2
    assert nearest_rank(values, 95.0) == 0.4
    assert nearest_rank([2.0], 95.0) == 2.0


def test_nearest_rank_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        nearest_rank([], 50.0)
    with pytest.raises(ValueError, match="percentile"):
        nearest_rank([1.0], 0.0)
    with pytest.raises(ValueError, match="percentile"):
        nearest_rank([1.0], 101.0)
    with pytest.raises(ValueError, match="finite"):
        nearest_rank([float("nan")], 50.0)
    with pytest.raises(ValueError, match="finite"):
        nearest_rank([-0.1], 50.0)
    with pytest.raises(ValueError, match="booleans"):
        nearest_rank([True], 50.0)


def test_latency_summary_contains_required_fields() -> None:
    summary = latency_summary([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert summary["n"] == 10
    assert summary["batch_size"] == 1
    assert summary["mean"] == pytest.approx(5.5)
    assert summary["p50"] == 5.0
    assert summary["p95"] == 10.0
    assert summary["min"] == 1.0
    assert summary["max"] == 10.0
    assert summary["percentile_method"] == "nearest-rank"


def test_self_hosted_cost_arithmetic_and_provenance() -> None:
    rate = HardwareRate("T4", 0.50, "assumed replacement rate")
    result = self_hosted_cost_per_1000([0.8, 1.2], rate)
    assert result["seconds_per_request_mean"] == pytest.approx(1.0)
    assert result["worker_hours_per_1000"] == pytest.approx(1000 / 3600)
    assert result["cost_per_1000_requests_usd"] == pytest.approx(0.50 * 1000 / 3600)
    assert result["per_request_usd"] == pytest.approx(0.50 / 3600)
    assert result["hardware"] == "T4"
    assert result["cost_basis"] == "assumed replacement rate"
    assert "batch size 1" in result["assumptions"]


def test_self_hosted_cost_is_linear_in_mean_latency() -> None:
    rate = HardwareRate("CPU", 0.10, "assumed")
    first = self_hosted_cost_per_1000([1.0], rate)
    second = self_hosted_cost_per_1000([2.0], rate)
    assert second["cost_per_1000_requests_usd"] == pytest.approx(
        2 * first["cost_per_1000_requests_usd"]
    )


def test_hardware_rate_rejects_bad_assumptions() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HardwareRate(" ", 0.5, "basis")
    with pytest.raises(ValueError, match="non-empty"):
        HardwareRate("T4", 0.5, " ")
    with pytest.raises(ValueError, match="non-negative"):
        HardwareRate("T4", -0.1, "basis")


def test_api_cost_uses_mean_tokens_and_per_million_prices() -> None:
    price = TokenPrice(2.5, 10.0, "published price sheet")
    result = api_cost_per_1000([100, 300], [10, 30], price)
    assert result["mean_input_tokens_per_request"] == pytest.approx(200)
    assert result["mean_output_tokens_per_request"] == pytest.approx(20)
    expected_request = 200 / 1e6 * 2.5 + 20 / 1e6 * 10.0
    assert result["cost_per_request_usd"] == pytest.approx(expected_request)
    assert result["cost_per_1000_requests_usd"] == pytest.approx(expected_request * 1000)
    assert result["price_source"] == "published price sheet"
    assert any("free-trial" in note for note in result["assumptions"])


def test_api_cost_rejects_bad_prices_and_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        api_cost_per_1000([1], [1, 2], TokenPrice(1, 1, "x"))
    with pytest.raises(ValueError, match="empty"):
        api_cost_per_1000([], [], TokenPrice(1, 1, "x"))
    with pytest.raises(ValueError, match="integers"):
        api_cost_per_1000([1.5], [2], TokenPrice(1, 1, "x"))
    with pytest.raises(ValueError, match="non-negative"):
        api_cost_per_1000([-1], [2], TokenPrice(1, 1, "x"))
    with pytest.raises(ValueError, match="non-negative"):
        TokenPrice(-1, 1, "x")
    with pytest.raises(ValueError, match="non-empty"):
        TokenPrice(1, 1, " ")

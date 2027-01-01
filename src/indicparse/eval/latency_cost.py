"""D13 latency percentiles and traceable cost-per-1,000-request arithmetic.

The spec asks for p50/p95 latency at batch size 1 on stated hardware and a cost
estimate per 1,000 requests. Cost is only meaningful when its assumptions are
explicit, so every result returned here carries the inputs that produced it.

Definitions fixed for this project:

* Percentiles use the nearest-rank method: sorted index ceil(p/100 * n) - 1.
  This matches the latency summary already recorded in D10 manifests.
* Self-hosted latency is wall-clock time for one request on one worker at batch
  size 1. GPU-hours per 1,000 requests = mean latency seconds * 1000 / 3600.
  Training cost, idle time, retries, storage and labour are excluded and stated
  separately when reported.
* API cost uses billed token counts times the published price per million
  tokens. Actual trial spend is tracked separately from list-price estimates:
  a $0 free trial does not mean the baseline is free at list price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class HardwareRate:
    """Assumed rental rate for one worker; the assumption is part of the data."""

    name: str
    hourly_usd: float
    basis: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("hardware name must be non-empty")
        if not self.basis.strip():
            raise ValueError("hardware basis must be non-empty")
        if self.hourly_usd < 0:
            raise ValueError("hourly_usd must be non-negative")


@dataclass(frozen=True)
class TokenPrice:
    """Published API prices in USD per one million tokens."""

    input_per_million_usd: float
    output_per_million_usd: float
    source: str

    def __post_init__(self) -> None:
        if self.input_per_million_usd < 0 or self.output_per_million_usd < 0:
            raise ValueError("token prices must be non-negative")
        if not self.source.strip():
            raise ValueError("price source must be non-empty")


def _check_values(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("cannot summarise an empty latency list")
    checked: list[float] = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError("latency values must be numbers, not booleans")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"latency must be finite and non-negative; got {value!r}")
        checked.append(number)
    return checked


def nearest_rank(values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile, with percentile in (0, 100]."""
    checked = sorted(_check_values(values))
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100]")
    rank = max(1, math.ceil(percentile / 100.0 * len(checked)))
    return checked[rank - 1]


def latency_summary(values: Sequence[float]) -> dict:
    """Per-request latency distribution in seconds at batch size 1.

    Callers are responsible for measuring wall-clock time consistently and for
    stating hardware, batch size and warm-up policy in the surrounding report.
    """
    checked = _check_values(values)
    ordered = sorted(checked)
    n = len(checked)
    return {
        "n": n,
        "batch_size": 1,
        "unit": "seconds",
        "mean": sum(checked) / n,
        "min": ordered[0],
        "p50": nearest_rank(checked, 50.0),
        "p95": nearest_rank(checked, 95.0),
        "max": ordered[-1],
        "percentile_method": "nearest-rank",
    }


def self_hosted_cost_per_1000(
    latencies_seconds: Sequence[float],
    hardware: HardwareRate,
) -> dict:
    """Cost per 1,000 single-request inferences from measured wall-clock time.

    Assumes one request occupies one worker for its full latency, 100% worker
    utilisation, and batch size 1. That is conservative for batching but matches
    the spec's per-request latency requirement.
    """
    summary = latency_summary(latencies_seconds)
    mean_seconds = summary["mean"]
    gpu_hours_per_1000 = mean_seconds * 1000.0 / 3600.0
    cost_per_1000 = gpu_hours_per_1000 * hardware.hourly_usd
    return {
        "n": summary["n"],
        "seconds_per_request_mean": mean_seconds,
        "seconds_per_request_p50": summary["p50"],
        "seconds_per_request_p95": summary["p95"],
        "worker_hours_per_1000": gpu_hours_per_1000,
        "hourly_usd": hardware.hourly_usd,
        "hardware": hardware.name,
        "cost_basis": hardware.basis,
        "cost_per_1000_requests_usd": cost_per_1000,
        "per_request_usd": cost_per_1000 / 1000.0,
        "assumptions": [
            "batch size 1",
            "one request occupies one worker for its measured wall-clock latency",
            "100% worker utilisation",
            "training, retries, storage, idle time and labour excluded",
        ],
    }


def _mean_int(values: Sequence[int], label: str) -> float:
    if not values:
        raise ValueError(f"cannot summarise empty {label} list")
    total = 0
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} values must be integers")
        if value < 0:
            raise ValueError(f"{label} values must be non-negative")
        total += value
    return total / len(values)


def api_cost_per_1000(
    input_tokens_per_request: Sequence[int],
    output_tokens_per_request: Sequence[int],
    price: TokenPrice,
) -> dict:
    """List-price API cost per 1,000 requests from measured token counts.

    Mean tokens per request are multiplied by the published per-million price,
    then scaled to 1,000 requests. Free-trial actual spend is a separate field
    supplied by the run manifest, not inferred here.
    """
    if len(input_tokens_per_request) != len(output_tokens_per_request):
        raise ValueError("input and output token lists must have the same length")
    mean_input = _mean_int(input_tokens_per_request, "input token")
    mean_output = _mean_int(output_tokens_per_request, "output token")
    input_cost = mean_input / 1_000_000.0 * price.input_per_million_usd
    output_cost = mean_output / 1_000_000.0 * price.output_per_million_usd
    per_request = input_cost + output_cost
    return {
        "n": len(input_tokens_per_request),
        "mean_input_tokens_per_request": mean_input,
        "mean_output_tokens_per_request": mean_output,
        "input_usd_per_million_tokens": price.input_per_million_usd,
        "output_usd_per_million_tokens": price.output_per_million_usd,
        "price_source": price.source,
        "input_cost_per_request_usd": input_cost,
        "output_cost_per_request_usd": output_cost,
        "cost_per_request_usd": per_request,
        "cost_per_1000_requests_usd": per_request * 1000.0,
        "assumptions": [
            "list prices, not free-trial actual spend",
            "mean measured input/output tokens per request",
            "no retry, cache-hit billing, minimum-charge or volume discount applied",
        ],
    }

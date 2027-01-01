"""Bootstrap confidence intervals and paired McNemar test for D12.

All metrics are computed from per-example dump records. Intent accuracy, frame
exact match, and JSON validity are means; slot F1 is micro-averaged by summing
``slot_tp``/``slot_fp``/``slot_fn`` over the resampled examples before taking
the F1 ratio. Keeping the resampling indices shared across systems (same seed,
records sorted the same way) makes paired comparisons reproducible.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

MIN_RESAMPLES = 1000
DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 13
CONFIDENCE = 0.95


def _validate_resamples(n_resamples: int) -> int:
    if n_resamples < MIN_RESAMPLES:
        raise ValueError(f"n_resamples must be at least {MIN_RESAMPLES}")
    return int(n_resamples)


def _mean_ci(successes: np.ndarray, idx: np.ndarray) -> dict:
    samples = successes[idx].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "value": float(successes.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _slot_f1(tp: float, fp: float, fn: float) -> float:
    denominator = 2 * float(tp) + float(fp) + float(fn)
    if denominator == 0:
        return 0.0
    return 2.0 * float(tp) / denominator


def _slot_f1_ci(
    tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, idx: np.ndarray
) -> dict:
    sampled_tp = tp[idx].sum(axis=1)
    sampled_fp = fp[idx].sum(axis=1)
    sampled_fn = fn[idx].sum(axis=1)
    denominator = 2 * sampled_tp + sampled_fp + sampled_fn
    samples = np.divide(
        2 * sampled_tp,
        denominator,
        out=np.zeros_like(sampled_tp, dtype=float),
        where=denominator > 0,
    )
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "value": _slot_f1(tp.sum(), fp.sum(), fn.sum()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def _bool_array(records: Sequence[dict], key: str) -> np.ndarray:
    values = []
    for record in records:
        value = record.get(key)
        if not isinstance(value, bool):
            raise ValueError(f"record {record.get('example_id')!r}: {key} must be bool")
        values.append(value)
    return np.asarray(values, dtype=np.int64)


def _int_array(records: Sequence[dict], key: str) -> np.ndarray:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"record {record.get('example_id')!r}: {key} must be int")
        values.append(value)
    return np.asarray(values, dtype=np.int64)


def summarise_bootstrap(
    records: Sequence[dict],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Point estimates and 95% percentile bootstrap intervals for one group.

    Slot F1 and frame EM are omitted (None) for dumps without slot fields, e.g.
    System 1. JSON validity is included only when every record has a
    ``json_valid`` flag. The bootstrap uses one set of example indices for all
    metrics in the group.
    """
    _validate_resamples(n_resamples)
    if not records:
        raise ValueError("cannot bootstrap an empty group")

    n = len(records)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))

    intent = _bool_array(records, "intent_correct")
    result: dict = {
        "n": n,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence": CONFIDENCE,
        "metrics": {
            "intent_accuracy": _mean_ci(intent, idx),
        },
    }

    has_slots = all(
        key in record for record in records for key in ("slot_tp", "slot_fp", "slot_fn")
    )
    if has_slots:
        tp = _int_array(records, "slot_tp")
        fp = _int_array(records, "slot_fp")
        fn = _int_array(records, "slot_fn")
        frame = _bool_array(records, "frame_correct")
        result["metrics"]["slot_f1"] = _slot_f1_ci(tp, fp, fn, idx)
        result["metrics"]["frame_em"] = _mean_ci(frame, idx)
    else:
        result["metrics"]["slot_f1"] = None
        result["metrics"]["frame_em"] = None

    if all("json_valid" in record for record in records):
        json_valid = _bool_array(records, "json_valid")
        result["metrics"]["json_validity"] = _mean_ci(json_valid, idx)
    else:
        result["metrics"]["json_validity"] = None

    return result


def summarise_by_language(
    records: Sequence[dict],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bootstrap overall and per-language summaries for one system's dump."""
    if not records:
        raise ValueError("cannot bootstrap an empty dump")
    by_locale: dict[str, list[dict]] = {}
    for record in records:
        locale = record.get("locale")
        if not isinstance(locale, str) or not locale:
            raise ValueError("record is missing a locale")
        by_locale.setdefault(locale, []).append(record)
    return {
        "overall": summarise_bootstrap(
            records, n_resamples=n_resamples, seed=seed
        ),
        "per_language": {
            locale: summarise_bootstrap(
                rows, n_resamples=n_resamples, seed=seed
            )
            for locale, rows in sorted(by_locale.items())
        },
    }


def _correctness_map(records: Sequence[dict]) -> dict[tuple[str, str], bool]:
    mapping: dict[tuple[str, str], bool] = {}
    for record in records:
        locale = record.get("locale")
        example_id = record.get("example_id")
        if not isinstance(locale, str) or not locale:
            raise ValueError("record is missing a locale")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError("record is missing an example_id")
        key = (locale, example_id)
        if key in mapping:
            raise ValueError(f"duplicate record key {key}")
        value = record.get("intent_correct")
        if not isinstance(value, bool):
            raise ValueError(f"record {key}: intent_correct must be bool")
        mapping[key] = value
    return mapping


def paired_intent_correctness(
    records_a: Sequence[dict], records_b: Sequence[dict]
) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """Align two dumps by (locale, example_id) and return paired correctness."""
    map_a = _correctness_map(records_a)
    map_b = _correctness_map(records_b)
    if set(map_a) != set(map_b):
        only_a = sorted(set(map_a) - set(map_b))[:5]
        only_b = sorted(set(map_b) - set(map_a))[:5]
        raise ValueError(
            "systems were not evaluated on the same examples: "
            f"only A {only_a}, only B {only_b}"
        )
    keys = sorted(map_a, key=lambda key: (key[0], key[1]))
    return (
        keys,
        np.asarray([map_a[key] for key in keys], dtype=bool),
        np.asarray([map_b[key] for key in keys], dtype=bool),
    )


def mcnemar_exact(
    correct_a: Sequence[bool] | np.ndarray,
    correct_b: Sequence[bool] | np.ndarray,
) -> dict:
    """Two-sided exact McNemar test on paired intent correctness.

    ``b`` counts examples where A is correct and B is wrong; ``c`` counts the
    reverse. Under the null, b is Binomial(b + c, 0.5). The p-value is the
    two-sided exact binomial tail probability. The reported chi-square
    statistic uses the continuity correction and is descriptive only.
    """
    a = np.asarray(correct_a, dtype=bool)
    b_arr = np.asarray(correct_b, dtype=bool)
    if a.shape != b_arr.shape or a.ndim != 1:
        raise ValueError("paired correctness arrays must be 1-D and same length")
    if a.size == 0:
        raise ValueError("cannot run McNemar on zero pairs")

    b = int(np.sum(a & ~b_arr))
    c = int(np.sum(~a & b_arr))
    discordant = b + c
    if discordant == 0:
        p_value = 1.0
        statistic = 0.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(0, min(b, c) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
        statistic = ((abs(b - c) - 1) ** 2) / discordant
    return {
        "n_pairs": int(a.size),
        "a_only_correct": b,
        "b_only_correct": c,
        "discordant": discordant,
        "chi_square_continuity_corrected": float(statistic),
        "p_value": float(p_value),
        "method": "exact two-sided McNemar (binomial test on discordant pairs)",
    }


def compare_intent_systems(
    records_a: Sequence[dict], records_b: Sequence[dict]
) -> dict:
    """Align two dumps and run the paired McNemar test."""
    _, a, b = paired_intent_correctness(records_a, records_b)
    return mcnemar_exact(a, b)


def bootstrap_difference(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    *,
    metric: str = "intent_accuracy",
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Paired bootstrap 95% CI for A minus B on a mean metric.

    Supported metrics are ``intent_accuracy``, ``frame_em``, and
    ``json_validity``; slot F1 differences are not bootstrapped here because
    the micro ratio is non-linear. Records are aligned by (locale, example_id)
    first, so both arrays share the same resamples.
    """
    _validate_resamples(n_resamples)
    metric_key = {
        "intent_accuracy": "intent_correct",
        "frame_em": "frame_correct",
        "json_validity": "json_valid",
    }.get(metric)
    if metric_key is None:
        raise ValueError(
            "metric must be 'intent_accuracy', 'frame_em', or 'json_validity'"
        )
    keys, _, _ = paired_intent_correctness(records_a, records_b)

    def values(records: Sequence[dict]) -> np.ndarray:
        by_key = {(r["locale"], r["example_id"]): r for r in records}
        result = []
        for key in keys:
            value = by_key[key].get(metric_key)
            if not isinstance(value, bool):
                raise ValueError(f"record {key}: {metric_key} must be bool")
            result.append(value)
        return np.asarray(result, dtype=np.int64)

    a = values(records_a)
    b = values(records_b)
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    low, high = np.quantile(diff, [0.025, 0.975])
    return {
        "metric": metric,
        "a": float(a.mean()),
        "b": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(n),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence": CONFIDENCE,
    }

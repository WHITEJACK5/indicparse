"""System 4: prompted frontier baseline over Cohere's native v2 Chat API.

The prompt is fixed before the validation run: a system message carrying the
closed intent/slot ontology and five training examples per language, followed
by the target utterance. Requests are cached on disk, every network attempt is
charged to a hard request ledger before it is sent, and the client refuses paid
access because D10's budget is $0 (Cohere trial key, 1,000 calls/month).

`command-a-plus-05-2026` requires thinking to stay enabled (checked live on
2026-01-01: disabling it returns HTTP 400), so requests use a fixed thinking
budget and score only the final text content block. The JSON schema constrains
the frame shape; ontology labels and slot values are still scored strictly.
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from indicparse.data.massive import CONFIGS, Example

Transport = Callable[[dict], dict]

# Expected frame contract, sent as the v2 `response_format.schema` and recorded
# in the freeze manifest. The shared strict scorer still validates every field.
FRAME_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"},
        "slots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slot": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["slot", "value"],
            },
        },
    },
    "required": ["intent", "slots"],
}

SYSTEM_PROMPT_HEADER = (
    "You parse task-oriented utterances from English (en-US), Hindi (hi-IN) and "
    "Telugu (te-IN) into one JSON object.\n\n"
    "Return exactly one JSON object with this shape:\n"
    '{"intent":"<intent>","slots":[{"slot":"<slot>","value":"<value>"}]}\n\n'
    "Rules:\n"
    "- intent must be exactly one label from the allowed intents list.\n"
    "- each slot must be exactly one label from the allowed slots list.\n"
    "- each value must be an exact substring copied from the utterance, "
    "preserving its script and spelling.\n"
    "- list slots in the order they appear in the utterance; use [] when there "
    "are no slots.\n"
    "- output only the JSON object: no markdown fences, commentary, or extra keys.\n"
)


class PromptAPIError(RuntimeError):
    """Base error for System 4 API failures."""


class RetryableAPIError(PromptAPIError):
    """Transient API failure (rate limit, 5xx, network); safe to retry."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status = status


class FatalAPIError(PromptAPIError):
    """Non-retryable API failure (bad request, auth, malformed response)."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SpendCapExceeded(PromptAPIError):
    """Raised before a request that would violate the $0 or request-count cap."""


# ---------------------------------------------------------------------------
# Hashing and sampling


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def examples_hash(examples: Sequence[Example]) -> str:
    """Stable fingerprint of a fixed example set, keyed by locale and id."""
    lines = "".join(f"{example.locale}:{example.id}\n" for example in examples)
    return sha256_text(lines)


def request_key(endpoint: str, request: dict) -> str:
    return sha256_text(canonical_json({"endpoint": endpoint, "request": request}))


def collect_ontology(examples: Sequence[Example]) -> tuple[list[str], list[str]]:
    """Closed label space from data: sorted unique intents and slot names."""
    intents = sorted({example.intent for example in examples})
    slots = sorted({span.slot for example in examples for span in example.spans})
    if not intents or not slots:
        raise ValueError("cannot derive an empty ontology")
    return intents, slots


def _locale_pool(examples: Sequence[Example], locale: str) -> list[Example]:
    return sorted((ex for ex in examples if ex.locale == locale), key=lambda ex: ex.id)


def sample_locale_examples(
    examples: Sequence[Example],
    *,
    per_locale: int,
    seed: int,
    locales: Sequence[str] = CONFIGS,
) -> list[Example]:
    """Deterministic per-language sample, returned grouped by locale then id."""
    if per_locale <= 0:
        raise ValueError("per_locale must be positive")
    rng = random.Random(seed)
    chosen: list[Example] = []
    for locale in locales:
        pool = _locale_pool(examples, locale)
        if len(pool) < per_locale:
            raise ValueError(
                f"{locale}: requested {per_locale} examples, only {len(pool)} available"
            )
        chosen.extend(rng.sample(pool, k=per_locale))
    order = {locale: index for index, locale in enumerate(locales)}
    return sorted(chosen, key=lambda ex: (order[ex.locale], ex.id))


def select_few_shot(
    train_examples: Sequence[Example],
    *,
    per_language: int,
    seed: int,
    locales: Sequence[str] = CONFIGS,
) -> list[Example]:
    """Deterministic few-shot set with slots and one no-slot example per language."""
    if per_language < 2:
        raise ValueError("per_language must be at least 2")
    rng = random.Random(seed)
    chosen: list[Example] = []
    for locale in locales:
        pool = _locale_pool(train_examples, locale)
        with_slots = [ex for ex in pool if ex.spans]
        without_slots = [ex for ex in pool if not ex.spans]
        n_without = 1 if without_slots else 0
        n_with = per_language - n_without
        if len(with_slots) < n_with or len(without_slots) < n_without:
            raise ValueError(
                f"{locale}: not enough training examples for {per_language} few-shot items"
            )
        chosen.extend(rng.sample(with_slots, k=n_with))
        if n_without:
            chosen.extend(rng.sample(without_slots, k=n_without))
    order = {locale: index for index, locale in enumerate(locales)}
    return sorted(chosen, key=lambda ex: (order[ex.locale], ex.id))


# ---------------------------------------------------------------------------
# Prompt rendering


def frame_json(example: Example) -> str:
    return json.dumps(example.frame(), ensure_ascii=False, separators=(",", ":"))


def build_system_prompt(
    intents: Sequence[str],
    slots: Sequence[str],
    few_shot: Sequence[Example],
) -> str:
    """Frozen system prompt: schema, closed ontology, and few-shot examples."""
    if not intents or not slots:
        raise ValueError("intents and slots must be non-empty")
    if not few_shot:
        raise ValueError("few_shot must be non-empty")
    groups = {
        locale: [ex for ex in few_shot if ex.locale == locale] for locale in CONFIGS
    }
    missing = [locale for locale in CONFIGS if not groups[locale]]
    if missing:
        raise ValueError(f"few-shot examples missing for locales: {missing}")

    lines = [
        SYSTEM_PROMPT_HEADER.rstrip("\n"),
        "",
        f"Allowed intents ({len(intents)}):",
        ", ".join(intents),
        "",
        f"Allowed slots ({len(slots)}):",
        ", ".join(slots),
        "",
        "Examples:",
    ]
    for locale in CONFIGS:
        for example in groups[locale]:
            lines.append(f"[{locale}]")
            lines.append(f"Utterance: {example.text}")
            lines.append(f"JSON: {frame_json(example)}")
    return "\n".join(lines) + "\n"


def target_message(example: Example) -> str:
    return f"Language: {example.locale}\nUtterance: {example.text}"


def build_messages(
    system_prompt: str,
    example: Example,
) -> list[dict[str, str]]:
    """Chat messages for one target utterance on the native v2 Chat API."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": target_message(example)},
    ]


@dataclass(frozen=True)
class Decoding:
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 13
    thinking_token_budget: int = 128
    top_p: float | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.thinking_token_budget <= 0:
            raise ValueError("thinking_token_budget must be positive")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")

    def thinking_dict(self) -> dict:
        return {
            "type": "enabled",
            "token_budget": self.thinking_token_budget,
        }

    def as_dict(self) -> dict:
        data: dict = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "thinking": self.thinking_dict(),
        }
        if self.top_p is not None:
            data["top_p"] = self.top_p
        return data


def build_chat_request(
    model: str,
    messages: Sequence[dict[str, str]],
    decoding: Decoding,
) -> dict:
    """Request body for Cohere's native v2 Chat API."""
    if not model:
        raise ValueError("model must be non-empty")
    if not messages:
        raise ValueError("messages must be non-empty")
    body: dict = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": decoding.temperature,
        "max_tokens": decoding.max_tokens,
        "seed": decoding.seed,
        "response_format": {
            "type": "json_object",
            "schema": copy.deepcopy(FRAME_SCHEMA),
        },
        "thinking": decoding.thinking_dict(),
    }
    if decoding.top_p is not None:
        body["top_p"] = decoding.top_p
    return body


# ---------------------------------------------------------------------------
# Response parsing


def _assistant_message(response: dict) -> dict:
    message = response.get("message")
    if not isinstance(message, dict):
        raise FatalAPIError("response has no message")
    return message


def completion_text(response: dict) -> str:
    """Return only final text blocks; thinking blocks are never scored."""
    message = _assistant_message(response)
    content = message.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        raise FatalAPIError("response message content must be a list")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise FatalAPIError("response content block must be an object")
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block.get("type") == "thinking" and isinstance(block.get("thinking"), str):
            continue
        else:
            raise FatalAPIError(
                f"unexpected response content block: {block.get('type')!r}"
            )
    return "".join(parts)


def _first_int(*values: object) -> int | None:
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
    return None


def normalize_usage(response: dict) -> dict:
    """Normalize native v2 (and legacy) Cohere usage blocks."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
            "billed_input_tokens": None,
            "billed_output_tokens": None,
            "raw": {},
        }
    billed = usage.get("billed_units")
    billed = billed if isinstance(billed, dict) else {}
    tokens = usage.get("tokens")
    tokens = tokens if isinstance(tokens, dict) else {}

    input_tokens = _first_int(
        usage.get("prompt_tokens"),
        tokens.get("input_tokens"),
        billed.get("input_tokens"),
    )
    output_tokens = _first_int(
        usage.get("completion_tokens"),
        tokens.get("output_tokens"),
        billed.get("output_tokens"),
    )
    reasoning_tokens = _first_int(
        tokens.get("reasoning_tokens"), usage.get("reasoning_tokens")
    )
    billed_input = _first_int(billed.get("input_tokens"))
    billed_output = _first_int(billed.get("output_tokens"))
    total_tokens = _first_int(usage.get("total_tokens"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "billed_input_tokens": billed_input,
        "billed_output_tokens": billed_output,
        "raw": usage,
    }


# ---------------------------------------------------------------------------
# Disk cache and hard request ledger


class ResponseCache:
    """Append-only JSONL cache; a cached request never reaches the network."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._records: dict[str, dict] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        with self.path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise RuntimeError(
                        f"corrupt cache line {lineno} in {self.path}: {exc}"
                    ) from None
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("key"), str)
                    or not isinstance(record.get("result"), dict)
                ):
                    raise RuntimeError(
                        f"corrupt cache record at line {lineno} in {self.path}"
                    )
                self._records[record["key"]] = record

    def __len__(self) -> int:
        return len(self._records)

    def get(self, key: str) -> dict | None:
        return self._records.get(key)

    def put(self, key: str, *, endpoint: str, request: dict, result: dict) -> None:
        if key in self._records:
            raise RuntimeError(f"duplicate cache write for key {key}")
        record = {"key": key, "endpoint": endpoint, "request": request, "result": result}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._records[key] = record


class SpendGuard:
    """Hard request cap written to disk before every network attempt.

    Free-trial mode bills $0, so the only spend control needed is a strict cap
    on requests. Any config that is not a free trial is refused outright: a $0
    budget cannot fund paid calls.
    """

    def __init__(
        self,
        ledger_path: Path,
        *,
        max_requests: int,
        free_trial: bool,
        budget_usd: float,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if budget_usd < 0:
            raise ValueError("budget_usd must be non-negative")
        if not free_trial:
            raise SpendCapExceeded(
                "paid API access is disabled: System 4 requires a free-trial key "
                "because the project budget is $0"
            )
        self.ledger_path = Path(ledger_path)
        self.max_requests = int(max_requests)
        self.free_trial = True
        self.budget_usd = float(budget_usd)
        self._entries = self._load()

    def _load(self) -> list[dict]:
        if not self.ledger_path.exists():
            return []
        entries: list[dict] = []
        with self.ledger_path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError as exc:
                    raise RuntimeError(
                        f"corrupt spend ledger line {lineno} in {self.ledger_path}: {exc}"
                    ) from None
                if not isinstance(entry, dict) or "utc" not in entry:
                    raise RuntimeError(
                        f"corrupt spend ledger entry at line {lineno} in {self.ledger_path}"
                    )
                entries.append(entry)
        return entries

    @property
    def total_requests(self) -> int:
        return len(self._entries)

    @property
    def remaining(self) -> int:
        return max(0, self.max_requests - len(self._entries))

    def check(self) -> None:
        if len(self._entries) >= self.max_requests:
            raise SpendCapExceeded(
                f"hard API request cap reached: {len(self._entries)}/"
                f"{self.max_requests} attempts already sent"
            )

    def claim(self, *, endpoint: str, model: str, cache_key: str) -> None:
        """Fail closed or record one network attempt before it is sent."""
        self.check()
        entry = {
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": endpoint,
            "model": model,
            "cache_key": cache_key,
        }
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._entries.append(entry)


# ---------------------------------------------------------------------------
# API client


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict
    finish_reason: str | None
    response_id: str | None
    response_model: str | None
    refusal: str | None
    latency_seconds: float
    attempts: int
    cached: bool = False


class PromptClient:
    """Cache-first chat client with rate pacing, retries, and the spend ledger."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        cache: ResponseCache,
        guard: SpendGuard,
        transport: Transport,
        min_interval_seconds: float = 3.05,
        max_attempts: int = 4,
        max_backoff_seconds: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if max_backoff_seconds < 0:
            raise ValueError("max_backoff_seconds must be non-negative")
        self.endpoint = endpoint
        self.model = model
        self.cache = cache
        self.guard = guard
        self.transport = transport
        self.min_interval_seconds = float(min_interval_seconds)
        self.max_attempts = int(max_attempts)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_attempt_started: float | None = None

    def _pace(self) -> None:
        if self._last_attempt_started is None or self.min_interval_seconds <= 0:
            return
        wait = self.min_interval_seconds - (
            self._monotonic() - self._last_attempt_started
        )
        if wait > 0:
            self._sleep(wait)

    def complete(self, request: dict) -> Completion:
        key = request_key(self.endpoint, request)
        hit = self.cache.get(key)
        if hit is not None:
            return Completion(**hit["result"], cached=True)

        last_error: RetryableAPIError | None = None
        for attempt in range(1, self.max_attempts + 1):
            self._pace()
            self.guard.claim(
                endpoint=self.endpoint,
                model=str(request.get("model", "")),
                cache_key=key,
            )
            self._last_attempt_started = self._monotonic()
            started = time.perf_counter()
            try:
                response = self.transport(request)
            except RetryableAPIError as exc:
                last_error = exc
                if attempt >= self.max_attempts:
                    raise
                if exc.retry_after is not None:
                    backoff = max(0.0, float(exc.retry_after))
                else:
                    backoff = min(60.0, float(2 ** attempt))
                self._sleep(min(backoff, self.max_backoff_seconds))
                continue

            latency_seconds = time.perf_counter() - started
            message = _assistant_message(response)
            refusal = message.get("refusal")
            result = {
                "text": completion_text(response),
                "usage": normalize_usage(response),
                "finish_reason": response.get("finish_reason"),
                "response_id": response.get("id"),
                "response_model": response.get("model"),
                "refusal": refusal if isinstance(refusal, str) else None,
                "latency_seconds": latency_seconds,
                "attempts": attempt,
            }
            self.cache.put(key, endpoint=self.endpoint, request=request, result=result)
            return Completion(**result, cached=False)

        if last_error is not None:
            raise last_error
        raise PromptAPIError("request failed without a response")


# ---------------------------------------------------------------------------
# HTTP transport and key lookup


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if seconds != seconds or seconds < 0:
        return None
    return seconds


def make_http_transport(
    endpoint: str,
    api_key: str,
    *,
    timeout: float = 120.0,
) -> Transport:
    """POST JSON to a Cohere native v2 chat endpoint."""
    if not endpoint:
        raise ValueError("endpoint must be non-empty")
    if not api_key:
        raise ValueError("API key must be non-empty")

    def transport(request: dict) -> dict:
        data = json.dumps(request, ensure_ascii=False).encode("utf-8")
        http_request = urllib.request.Request(
            endpoint,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "indicparse/0.1 (research evaluation)",
            },
        )
        try:
            with urllib.request.urlopen(http_request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            finally:
                exc.close()
            detail = body[:300]
            if exc.code in (408, 409, 429) or exc.code >= 500:
                retry_after = None
                if exc.headers is not None:
                    retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
                raise RetryableAPIError(
                    f"HTTP {exc.code}: {detail}",
                    retry_after=retry_after,
                    status=exc.code,
                ) from None
            raise FatalAPIError(f"HTTP {exc.code}: {detail}", status=exc.code) from None
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise RetryableAPIError(
                f"network error: {type(exc).__name__}: {exc}"
            ) from None
        try:
            payload = json.loads(body)
        except ValueError:
            raise FatalAPIError("API returned a non-JSON body") from None
        if not isinstance(payload, dict):
            raise FatalAPIError("API returned a non-object JSON body")
        return payload

    return transport


def resolve_api_key(
    env_name: str,
    *,
    env_path: Path = Path(".env"),
) -> str:
    """Read the key from the environment, falling back to a local .env file."""
    value = os.environ.get(env_name)
    if value and value.strip():
        return value.strip()
    path = Path(env_path)
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            name, _, raw_value = line.partition("=")
            if name.strip() != env_name:
                continue
            candidate = raw_value.strip()
            if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in {'"', "'"}:
                candidate = candidate[1:-1]
            if candidate.strip():
                return candidate.strip()
    raise RuntimeError(
        f"{env_name} is not set in the environment or in {path}"
    )


def http_transport_from_env(
    endpoint: str,
    env_name: str,
    *,
    timeout: float = 120.0,
    env_path: Path = Path(".env"),
) -> Transport:
    """Resolve the key lazily so cache-only reruns need no credentials."""
    sender: Transport | None = None

    def transport(request: dict) -> dict:
        nonlocal sender
        if sender is None:
            sender = make_http_transport(
                endpoint,
                resolve_api_key(env_name, env_path=env_path),
                timeout=timeout,
            )
        return sender(request)

    return transport

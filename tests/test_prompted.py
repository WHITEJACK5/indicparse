from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from indicparse.baselines.prompted import (
    FRAME_SCHEMA,
    Decoding,
    FatalAPIError,
    PromptClient,
    ResponseCache,
    RetryableAPIError,
    SpendCapExceeded,
    SpendGuard,
    build_chat_request,
    build_messages,
    build_system_prompt,
    collect_ontology,
    completion_text,
    examples_hash,
    normalize_usage,
    request_key,
    resolve_api_key,
    sample_locale_examples,
    select_few_shot,
)
from indicparse.data.json_target import parse_annotation
from indicparse.data.massive import CONFIGS, Example

ENDPOINT = "https://api.cohere.ai/v2/chat"
MODEL = "command-a-plus-05-2026"
GOOD_FRAME = '{"intent":"alarm_set","slots":[{"slot":"time","value":"seven"}]}'


def make_example(
    locale: str = "en-US",
    ident: str = "1",
    *,
    with_slot: bool = True,
    intent: str = "alarm_set",
) -> Example:
    if with_slot:
        text, spans = parse_annotation(f"set an alarm for [time : s{ident}]")
    else:
        text, spans = parse_annotation("remind me")
    return Example(id=ident, locale=locale, intent=intent, text=text, spans=spans)


def make_corpus() -> list[Example]:
    rows: list[Example] = []
    for locale in CONFIGS:
        for index in range(12):
            rows.append(
                make_example(
                    locale,
                    f"{locale}-w{index:02d}",
                    with_slot=True,
                    intent="alarm_set" if index % 2 == 0 else "reminder",
                )
            )
        for index in range(3):
            rows.append(
                make_example(
                    locale,
                    f"{locale}-n{index:02d}",
                    with_slot=False,
                    intent="reminder",
                )
            )
    return rows


def make_request(text: str = "sys") -> dict:
    return build_chat_request(
        MODEL,
        [{"role": "system", "content": text}, {"role": "user", "content": "utterance"}],
        Decoding(),
    )


def fake_response(text: str = GOOD_FRAME) -> dict:
    return {
        "id": "resp-1",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "The utterance sets an alarm."},
                {"type": "text", "text": text},
            ],
        },
        "finish_reason": "COMPLETE",
        "usage": {
            "billed_units": {"input_tokens": 100, "output_tokens": 12},
            "tokens": {
                "input_tokens": 100,
                "output_tokens": 12,
                "reasoning_tokens": 5,
            },
        },
    }


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeTransport:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, request: dict) -> dict:
        self.calls += 1
        if not self.outcomes:
            raise AssertionError("transport called more times than expected")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def build_client(
    tmp_path: Path,
    transport: FakeTransport,
    *,
    max_requests: int = 10,
    min_interval: float = 0.0,
    max_attempts: int = 4,
    clock: FakeClock | None = None,
    cache: ResponseCache | None = None,
    guard: SpendGuard | None = None,
) -> tuple[PromptClient, ResponseCache, SpendGuard, FakeClock]:
    clock = clock or FakeClock()
    cache = cache or ResponseCache(tmp_path / "cache.jsonl")
    guard = guard or SpendGuard(
        tmp_path / "ledger.jsonl",
        max_requests=max_requests,
        free_trial=True,
        budget_usd=0.0,
    )
    client = PromptClient(
        endpoint=ENDPOINT,
        model=MODEL,
        cache=cache,
        guard=guard,
        transport=transport,
        min_interval_seconds=min_interval,
        max_attempts=max_attempts,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    return client, cache, guard, clock


# ---------------------------------------------------------------------------
# Prompt construction and sampling


def test_collect_ontology_is_sorted_and_unique() -> None:
    rows = [
        make_example("en-US", "1", intent="reminder"),
        make_example("hi-IN", "2", intent="alarm_set"),
        make_example("te-IN", "3", intent="alarm_set", with_slot=False),
    ]
    intents, slots = collect_ontology(rows)
    assert intents == ["alarm_set", "reminder"]
    assert slots == ["time"]


def test_sample_locale_examples_is_deterministic_grouped_and_bounded() -> None:
    rows = make_corpus()
    first = sample_locale_examples(rows, per_locale=4, seed=13)
    second = sample_locale_examples(rows, per_locale=4, seed=13)
    assert [example.id for example in first] == [example.id for example in second]
    assert len(first) == 12
    for locale in CONFIGS:
        group = [example for example in first if example.locale == locale]
        assert len(group) == 4
        assert [example.id for example in group] == sorted(example.id for example in group)
    assert len({(example.locale, example.id) for example in first}) == 12
    assert [example.locale for example in first] == sorted(
        (example.locale for example in first), key=CONFIGS.index
    )
    with pytest.raises(ValueError, match="requested"):
        sample_locale_examples(rows, per_locale=100, seed=13)


def test_select_few_shot_is_balanced_and_deterministic() -> None:
    rows = make_corpus()
    first = select_few_shot(rows, per_language=5, seed=13)
    second = select_few_shot(rows, per_language=5, seed=13)
    assert [(example.locale, example.id) for example in first] == [
        (example.locale, example.id) for example in second
    ]
    assert examples_hash(first) == examples_hash(second)
    assert len(first) == 15
    for locale in CONFIGS:
        group = [example for example in first if example.locale == locale]
        assert len(group) == 5
        assert sum(1 for example in group if example.spans) == 4
        assert sum(1 for example in group if not example.spans) == 1
    with pytest.raises(ValueError, match="at least 2"):
        select_few_shot(rows, per_language=1, seed=13)


def test_build_system_prompt_contains_ontology_and_examples() -> None:
    rows = make_corpus()
    few_shot = select_few_shot(rows, per_language=5, seed=13)
    intents, slots = collect_ontology(rows)
    prompt = build_system_prompt(intents, slots, few_shot)
    assert "Allowed intents (2):" in prompt
    assert "Allowed slots (1):" in prompt
    assert prompt.count("JSON: ") == 15
    for locale in CONFIGS:
        assert prompt.count(f"[{locale}]") == 5
    for example in few_shot:
        assert f"Utterance: {example.text}" in prompt
    with pytest.raises(ValueError, match="missing"):
        build_system_prompt(intents, slots, few_shot[:5])


def test_build_messages_uses_system_role_and_target_language() -> None:
    example = make_example("hi-IN", "7")
    messages = build_messages("system text", example)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == "system text"
    assert "Language: hi-IN" in messages[1]["content"]
    assert example.text in messages[1]["content"]


# ---------------------------------------------------------------------------
# Request encoding and decoding config


def test_decoding_validation_and_request_body() -> None:
    decoding = Decoding(
        temperature=0.0,
        max_tokens=512,
        seed=7,
        thinking_token_budget=128,
    )
    request = build_chat_request(MODEL, [{"role": "user", "content": "hi"}], decoding)
    assert request["model"] == MODEL
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 512
    assert request["seed"] == 7
    assert request["thinking"] == {"type": "enabled", "token_budget": 128}
    assert "top_p" not in request
    assert request["response_format"] == {
        "type": "json_object",
        "schema": FRAME_SCHEMA,
    }

    with_top_p = build_chat_request(
        MODEL,
        [{"role": "user", "content": "hi"}],
        Decoding(top_p=0.9),
    )
    assert with_top_p["top_p"] == 0.9
    assert with_top_p["thinking"] == {"type": "enabled", "token_budget": 128}

    with pytest.raises(ValueError, match="thinking_token_budget"):
        Decoding(thinking_token_budget=0)
    with pytest.raises(ValueError, match="top_p"):
        Decoding(top_p=0.0)
    with pytest.raises(ValueError, match="temperature"):
        Decoding(temperature=-1.0)
    with pytest.raises(ValueError, match="model"):
        build_chat_request("", [{"role": "user", "content": "hi"}], Decoding())
    with pytest.raises(ValueError, match="messages"):
        build_chat_request(MODEL, [], Decoding())


def test_response_format_schema_is_not_shared_mutable_state() -> None:
    request = make_request()
    request["response_format"]["type"] = "mutated"
    request["response_format"]["schema"]["properties"]["extra"] = {"type": "string"}
    assert "extra" not in FRAME_SCHEMA["properties"]
    fresh = make_request()
    assert fresh["response_format"] == {
        "type": "json_object",
        "schema": FRAME_SCHEMA,
    }


def test_request_key_is_stable_and_sensitive() -> None:
    request = make_request()
    key = request_key(ENDPOINT, request)
    assert key == request_key(ENDPOINT, make_request())
    assert key != request_key(ENDPOINT, make_request("other system"))
    assert key != request_key("https://example.invalid/v2/chat", request)
    changed = dict(request)
    changed["temperature"] = 0.5
    assert key != request_key(ENDPOINT, changed)
    changed_thinking = make_request()
    changed_thinking["thinking"]["token_budget"] = 64
    assert key != request_key(ENDPOINT, changed_thinking)


def test_normalize_usage_handles_native_and_billed_shapes() -> None:
    native = normalize_usage(fake_response())
    assert native["input_tokens"] == 100
    assert native["output_tokens"] == 12
    assert native["total_tokens"] == 112
    assert native["reasoning_tokens"] == 5
    assert native["billed_input_tokens"] == 100
    assert native["billed_output_tokens"] == 12

    cohere = normalize_usage(
        {"usage": {"billed_units": {"input_tokens": 20, "output_tokens": 5}}}
    )
    assert cohere["input_tokens"] == 20
    assert cohere["output_tokens"] == 5
    assert cohere["total_tokens"] == 25
    assert cohere["reasoning_tokens"] is None

    tokens_only = normalize_usage(
        {
            "usage": {
                "tokens": {
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "reasoning_tokens": 2,
                }
            }
        }
    )
    assert tokens_only["input_tokens"] == 7
    assert tokens_only["output_tokens"] == 3
    assert tokens_only["reasoning_tokens"] == 2

    missing = normalize_usage({})
    assert missing["input_tokens"] is None
    assert missing["output_tokens"] is None
    assert missing["reasoning_tokens"] is None


# ---------------------------------------------------------------------------
# Cache, ledger, client behaviour


def test_response_cache_roundtrip_reload_and_corruption(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    cache = ResponseCache(path)
    request = make_request()
    key = request_key(ENDPOINT, request)
    cache.put(key, endpoint=ENDPOINT, request=request, result={"text": "x"})
    assert len(cache) == 1
    assert cache.get(key)["result"]["text"] == "x"

    reloaded = ResponseCache(path)
    assert reloaded.get(key)["request"] == request
    with pytest.raises(RuntimeError, match="duplicate cache write"):
        reloaded.put(key, endpoint=ENDPOINT, request=request, result={"text": "y"})

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt cache line"):
        ResponseCache(bad)

    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text('{"key":"k"}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt cache record"):
        ResponseCache(incomplete)


def test_client_uses_cache_without_consuming_ledger_or_transport(tmp_path: Path) -> None:
    transport = FakeTransport([fake_response()])
    client, cache, guard, _ = build_client(tmp_path, transport)
    first = client.complete(make_request())
    assert first.cached is False
    assert first.text == GOOD_FRAME
    assert first.attempts == 1
    assert first.usage["input_tokens"] == 100
    assert first.usage["reasoning_tokens"] == 5
    assert first.finish_reason == "COMPLETE"
    assert first.response_id == "resp-1"
    assert transport.calls == 1
    assert guard.total_requests == 1

    second = client.complete(make_request())
    assert second.cached is True
    assert second.text == GOOD_FRAME
    assert second.latency_seconds == first.latency_seconds
    assert transport.calls == 1
    assert guard.total_requests == 1

    reloaded_cache = ResponseCache(tmp_path / "cache.jsonl")
    reloaded_guard = SpendGuard(
        tmp_path / "ledger.jsonl",
        max_requests=10,
        free_trial=True,
        budget_usd=0.0,
    )
    assert reloaded_guard.total_requests == 1
    second_client = PromptClient(
        endpoint=ENDPOINT,
        model=MODEL,
        cache=reloaded_cache,
        guard=reloaded_guard,
        transport=FakeTransport([]),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )
    third = second_client.complete(make_request())
    assert third.cached is True
    assert reloaded_guard.total_requests == 1


def test_client_retries_retryable_errors_and_claims_each_attempt(tmp_path: Path) -> None:
    transport = FakeTransport(
        [
            RetryableAPIError("429", retry_after=2.0, status=429),
            RetryableAPIError("503", status=503),
            fake_response(),
        ]
    )
    client, cache, guard, clock = build_client(tmp_path, transport, max_requests=5)
    completion = client.complete(make_request())
    assert completion.attempts == 3
    assert completion.cached is False
    assert transport.calls == 3
    assert guard.total_requests == 3
    assert clock.sleeps == [2.0, 4.0]
    assert len(cache) == 1

    ledger_lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 3


def test_client_raises_after_max_attempts_and_caches_nothing(tmp_path: Path) -> None:
    transport = FakeTransport(
        [RetryableAPIError("429", retry_after=0.0, status=429) for _ in range(3)]
    )
    client, cache, guard, _ = build_client(tmp_path, transport, max_attempts=3)
    with pytest.raises(RetryableAPIError):
        client.complete(make_request())
    assert transport.calls == 3
    assert guard.total_requests == 3
    assert len(cache) == 0


def test_fatal_api_error_is_not_retried_or_cached(tmp_path: Path) -> None:
    transport = FakeTransport([FatalAPIError("HTTP 401: unauthorized", status=401)])
    client, cache, guard, _ = build_client(tmp_path, transport, max_attempts=4)
    with pytest.raises(FatalAPIError, match="401"):
        client.complete(make_request())
    assert transport.calls == 1
    assert guard.total_requests == 1
    assert len(cache) == 0


def test_client_rejects_malformed_success_response_without_caching(tmp_path: Path) -> None:
    transport = FakeTransport([{"id": "x"}])
    client, cache, guard, _ = build_client(tmp_path, transport)
    with pytest.raises(FatalAPIError, match="message"):
        client.complete(make_request())
    assert guard.total_requests == 1
    assert len(cache) == 0

    bad_content = fake_response()
    bad_content["message"]["content"] = [{"type": "unexpected", "text": "x"}]
    transport = FakeTransport([bad_content])
    client, cache, guard, _ = build_client(tmp_path / "bad-content", transport)
    with pytest.raises(FatalAPIError, match="unexpected response content block"):
        client.complete(make_request())
    assert guard.total_requests == 1
    assert len(cache) == 0


def test_completion_text_scores_only_text_blocks() -> None:
    response = fake_response()
    response["message"]["content"] = [
        {"type": "thinking", "thinking": "private reasoning"},
        {"type": "text", "text": '{"intent":"a",'},
        {"type": "thinking", "thinking": "more reasoning"},
        {"type": "text", "text": '"slots":[]}'},
    ]
    assert (
        completion_text(response)
        == '{"intent":"a","slots":[]}'
    )
    response["message"]["content"] = [{"type": "thinking", "thinking": "only thinking"}]
    assert completion_text(response) == ""


def test_client_paces_attempts_by_min_interval(tmp_path: Path) -> None:
    clock = FakeClock()
    transport = FakeTransport([fake_response(), fake_response()])
    client, _, guard, _ = build_client(
        tmp_path, transport, min_interval=3.05, clock=clock
    )
    client.complete(make_request("first"))
    assert clock.sleeps == []
    client.complete(make_request("second"))
    assert clock.sleeps == [pytest.approx(3.05)]
    assert clock.now == pytest.approx(3.05)
    assert guard.total_requests == 2


def test_spend_guard_blocks_paid_mode_and_enforces_hard_cap(tmp_path: Path) -> None:
    with pytest.raises(SpendCapExceeded, match="free-trial"):
        SpendGuard(
            tmp_path / "ledger.jsonl",
            max_requests=10,
            free_trial=False,
            budget_usd=0.0,
        )
    with pytest.raises(ValueError, match="max_requests"):
        SpendGuard(
            tmp_path / "ledger.jsonl", max_requests=0, free_trial=True, budget_usd=0.0
        )
    with pytest.raises(ValueError, match="budget_usd"):
        SpendGuard(
            tmp_path / "ledger.jsonl", max_requests=2, free_trial=True, budget_usd=-1.0
        )

    guard = SpendGuard(
        tmp_path / "ledger.jsonl",
        max_requests=2,
        free_trial=True,
        budget_usd=0.0,
    )
    guard.claim(endpoint=ENDPOINT, model=MODEL, cache_key="a")
    guard.claim(endpoint=ENDPOINT, model=MODEL, cache_key="b")
    assert guard.total_requests == 2
    assert guard.remaining == 0
    with pytest.raises(SpendCapExceeded, match="hard API request cap"):
        guard.claim(endpoint=ENDPOINT, model=MODEL, cache_key="c")

    reloaded = SpendGuard(
        tmp_path / "ledger.jsonl",
        max_requests=2,
        free_trial=True,
        budget_usd=0.0,
    )
    assert reloaded.total_requests == 2
    assert len((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_client_stops_before_transport_when_cap_is_reached(tmp_path: Path) -> None:
    transport = FakeTransport([fake_response(), fake_response()])
    client, _, guard, _ = build_client(tmp_path, transport, max_requests=2)
    client.complete(make_request("one"))
    client.complete(make_request("two"))
    with pytest.raises(SpendCapExceeded, match="hard API request cap"):
        client.complete(make_request("three"))
    assert transport.calls == 2
    assert guard.total_requests == 2
    assert len((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_corrupt_ledger_fails_closed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("{broken}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt spend ledger"):
        SpendGuard(ledger, max_requests=2, free_trial=True, budget_usd=0.0)


# ---------------------------------------------------------------------------
# Credentials and checked-in config


def test_resolve_api_key_prefers_environment_then_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('export COHERE_API_KEY="dotenv-key"\n', encoding="utf-8")
    assert resolve_api_key("COHERE_API_KEY", env_path=env_file) == "dotenv-key"

    monkeypatch.setenv("COHERE_API_KEY", "env-key")
    assert resolve_api_key("COHERE_API_KEY", env_path=env_file) == "env-key"

    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        resolve_api_key("COHERE_API_KEY", env_path=tmp_path / "missing.env")


def test_prompt_config_is_zero_budget_and_fixed_300_sample() -> None:
    cfg = yaml.safe_load(Path("configs/prompt.yaml").read_text(encoding="utf-8"))
    assert cfg["provider"] == "cohere"
    assert cfg["model"] == "command-a-plus-05-2026"
    assert cfg["endpoint"] == ENDPOINT
    assert cfg["billing"]["free_trial"] is True
    assert cfg["billing"]["budget_usd"] == 0.0
    # Pre-D11 amendment: 306 ledger entries after D10 + 300 D11 test-sample
    # calls + 100 code-mixed calls must fit under the 1,000-call trial limit.
    assert 306 + 300 + 100 <= cfg["billing"]["max_requests"] < 1000
    assert cfg["sample"]["split"] == "validation"
    assert cfg["sample"]["per_locale"] == 100
    assert cfg["sample"]["per_locale"] * len(CONFIGS) == 300
    assert 5 <= cfg["prompt"]["few_shot_per_language"] <= 10
    assert cfg["prompt"]["system_role"] == "system"
    assert cfg["prompt"]["thinking"] == {"type": "enabled", "token_budget": 128}
    assert cfg["prompt"]["max_tokens"] == 512
    assert "reasoning_effort" not in cfg["prompt"]
    assert cfg["ontology"]["expected_intents"] == 60
    assert cfg["ontology"]["expected_slots"] == 55

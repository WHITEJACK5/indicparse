# D11 held-out evaluation protocol

Requirement mapping: SPEC §7 ("the test split is read once per final system, after every choice is frozen on validation. Log the commit and date of each test run"), §9 D11 ("single test run for every system; record commits"), §10 ("Evaluation integrity: one test run per final system; leak test in CI").

This note fixes the D11 procedure before the held-out split is used. Final numbers are added to `docs/results.md` only after the single pass.

## What is frozen first

`scripts/build_d11_freeze.py --write` creates `docs/d11_freeze.json` from measured validation artifacts. It refuses to write if any artifact is missing or inconsistent. The freeze records:

- SHA-256 of `configs/baseline.yaml`, `configs/encoder.yaml`, `configs/qlora.yaml` and `configs/prompt.yaml` (the pre-D11 amended prompt config).
- SHA-256 of `docs/data_manifest.json` and `docs/d10_manifest.json`, plus the D10 prompt, ontology, few-shot, predictions and metrics hashes copied from the D10 manifest.
- The D11 sample rule: 100 examples per locale (300 total), seed 13, drawn from the test split with `sample_locale_examples` (the same rule and seed used for the D10 validation sample). System 4 runs on this fixed sample; Systems 1-3 run on the full test split and are later compared with System 4 on the paired 300-example subset.
- System 1: deterministic TF-IDF + logistic regression refit on train; no saved checkpoint.
- System 2: the three validation-trained seeds 13, 14, 15, each with `model.pt`, `label_maps.json` and `metrics.json` hashes. The primary seed is selected on validation by highest `frame_em`, then `slot_f1`, `intent_accuracy`, lower seed (seed 13 wins: frame EM 0.6058, slot F1 0.6813). All three seeds are evaluated on test and reported with seed spread.
- System 3: selected variant `r32`, adapter directory and artifact hashes, and its validation `metrics.json`.
- System 4: provider/model/endpoint/prompt version, `expected_n = 300`, minimum ledger cap 900, minimum remaining requests 400 (300 test-sample calls plus 100 code-mixed calls reserved).

A change to any frozen file, prompt asset or model artifact after the freeze makes preflight fail and the test split is not read.

## Single pass and one-time locks

`scripts/run_eval.py` is the only audited held-out entry point; `tests/test_no_test_leak.py` keeps the exception limited to that one filename. The order in `main()` is:

1. Verify freeze and preflight all requested systems without touching test data (`--preflight` stops here).
2. Refuse if any requested system has an existing lock under `runs/final/locks/`.
3. Create one lock file per requested system (`<system>.started.json`) with UTC time, command, git commit and dirty-path list, and freeze hash.
4. Load the test split once through `load_split(..., "test", allow_test=True)` inside `load_heldout_examples`, compute the full-test and fixed-sample hashes, and verify `runs/final/test_sample.json` if it already exists.
5. Run the requested systems and write predictions, metrics, latency records and manifests under `runs/final/<system>/`.

Locks are never removed automatically. A second attempt is refused before the test split is loaded. A failed system leaves its lock in place deliberately; completing a missing system from a clean clone is a separate documented reproduction, not a retry on this machine.

## Outputs per system

- `predictions.jsonl`: one record per evaluated example, including `intent_correct`, `slot_tp`, `slot_fp`, `slot_fn`, `frame_correct` and (generative systems) `json_valid` and hallucinated slot values.
- `metrics.json`: overall and per-language metrics plus operational fields.
- `latency.json`: per-example batch-size-1 timings with the shared nearest-rank summary and context (hardware, warm-up/exclusion rule).
- `manifest.json`: git state, environment, dataset hashes, sample items, artifact hashes and freeze hash.
- System 2 additionally writes per-seed `seed{N}/predictions.jsonl`, `seed{N}/metrics.json` and `summary.json` with seed mean/SD. System 3 runs full-test generation at the configured batch size, but its latency artifact is measured separately at batch size 1 after a one-example warm-up.

## Commands

```powershell
uv run python scripts/build_d11_freeze.py --write
uv run python scripts/run_eval.py --preflight
uv run python scripts/run_eval.py --systems all
```

Do not run `scripts/run_eval.py` without `--preflight` passing, and run the full pass once.

# Results

Every number here is measured, never estimated. Validation numbers are free to
inspect; test numbers appear once, after the D11 freeze.

## System 1 — TF-IDF char n-grams + logistic regression (intent only)

Config: `configs/baseline.yaml` · Split: validation · Data: MASSIVE revision ed58ac4
Trained jointly on en-US + hi-IN + te-IN train (34,542 utterances).

| language | n    | intent_acc | slot_f1 | frame_em |
| -------- | ---- | ---------- | ------- | -------- |
| en-US    | 2033 | 0.8165     | n/a     | n/a      |
| hi-IN    | 2033 | 0.8047     | n/a     | n/a      |
| te-IN    | 2033 | 0.7905     | n/a     | n/a      |
| all      | 6099 | 0.8039     | n/a     | n/a      |

Train intent accuracy 0.8733 (gap to validation: 0.069).
slot_f1 and frame_em are n/a by construction: this system has no slot head.

## Tokenizer survey (D4 pre-flight)

Measured on the validation split, 2,033 utterances per language, no truncation.

|                       | FacebookAI/xlm-roberta-base | google/muril-base-cased |
| --------------------- | --------------------------- | ----------------------- |
| licence               | mit                         | apache-2.0              |
| vocab_size            | 250,002                     | 197,258                 |
| en tokens/word        | 1.177                       | 1.126                   |
| hi tokens/word        | 1.294                       | 1.127                   |
| te tokens/word        | 1.916                       | 1.736                   |
| te/en fertility ratio | 1.63x                       | 1.54x                   |
| en tokens/utterance   | 8.08                        | 7.74                    |
| hi tokens/utterance   | 9.59                        | 8.36                    |
| te tokens/utterance   | 10.96                       | 9.93                    |
| te/en cost ratio      | 1.36x                       | 1.28x                   |

Fertility is tokens per whitespace word. Telugu is agglutinative and uses fewer
whitespace words per utterance, so fertility overstates Telugu's per-request
cost. The cost ratio (tokens per utterance) is the number that feeds D13.

Decision: `google/muril-base-cased`. Lower tokens per utterance on all three
languages despite a 21% smaller vocabulary; both licences permissive.

The Hub model card declares no `language` field (`languages: None` from the API),
so why MuRIL tokenizes Telugu more cheaply than a 250k-vocabulary model is not
documented anywhere citable. The selection rests on the measurements above —
tokens per utterance on this corpus — and not on any claim about training data.

## BIO alignment audit (D4 pre-flight)

Tokenizer `google/muril-base-cased`, fast, vocab 197,258, licence apache-2.0.
Audited on the train split with `max_length` 64. Script: `scripts/audit_alignment.py`.

| language | n     | max_tok | p99 | trunc | spans | misaligned | lost | split | overlaps | exact |
| -------- | ----- | ------- | --- | ----- | ----- | ---------- | ---- | ----- | -------- | ----- |
| en-US    | 11514 | 42      | 22  | 0     | 11344 | 0          | 0    | 0     | 0        | 1.000 |
| hi-IN    | 11514 | 44      | 24  | 0     | 11324 | 0          | 0    | 0     | 0        | 1.000 |
| te-IN    | 11514 | 55      | 28  | 0     | 11278 | 0          | 0    | 0     | 0        | 1.000 |
| all      | 34542 |         |     | 0     | 33946 | 0          | 0    | 0     | 0        | 1.000 |

No truncation at 64 tokens. No overlapping gold spans, so one tag per token is
sufficient. Every gold span converts to token tags and back exactly.

Before the zero-width repair, 89 Telugu spans were unreachable (0.79% of Telugu
spans) while English and Hindi were exact. The cause was not morphology: every
affected span ended at U+200C, which MuRIL's normaliser strips before computing
offsets, leaving token ends one character short of the gold span end. Telugu
train contains 2,414 U+200C characters; English and Hindi contain none. Token
ranges now absorb adjacent zero-width characters, so gold values are
reproducible without altering the text that any system reads.

## Encoder smoke run (D4, plumbing only)

`scripts/smoke_encoder.py`: real MuRIL tokenizer, randomly initialised 2-layer
backbone with the MuRIL vocabulary, 512 en-US train utterances, 256 validation,
3 epochs, CPU.

| check                     | result                                                                  |
| ------------------------- | ----------------------------------------------------------------------- |
| gold ids -> tags -> spans | 1.0000 exact, 256/256                                                   |
| label space               | 60 intents, 111 BIO labels                                              |
| training loss             | 6.2899 -> 4.5387 -> 4.2279                                              |
| dump                      | 256 records, all required keys, counts reconcile with `eval/metrics.py` |

These are not results. The backbone was random, so intent accuracy 0.1719 and
slot F1 0.0586 show only that gradients reach both heads and that decoding works;
they say nothing about MuRIL. The first System 2 numbers come from the GPU run of
`configs/encoder.yaml` on seeds 13, 14, 15.

## System 2 — joint MuRIL encoder (D5)

Config: `configs/encoder.yaml` (commit `7ae7263`) · Split: validation · Data: MASSIVE revision ed58ac4
One shared `google/muril-base-cased` backbone for en-US + hi-IN + te-IN, a `[CLS]`
intent head and a per-token BIO slot head. 34,542 train utterances, 60 intents,
111 BIO labels. 10 epochs, batch 32, learning rate 3e-5 for backbone and heads,
10% warmup, weight decay 0.01, `max_length` 64. No early stopping: the reported
epoch is the final one, so the validation number is not a maximum over epochs.
Test split untouched.

| seed      | intent_acc      | slot_f1         | frame_em        | train_intent    |
| --------- | --------------- | --------------- | --------------- | --------------- |
| 13        | 0.8600          | 0.6813          | 0.6058          | 0.9705          |
| 14        | 0.8570          | 0.6510          | 0.5919          | 0.9599          |
| 15        | 0.8603          | 0.6525          | 0.5924          | 0.9682          |
| mean (SD) | 0.8591 (0.0018) | 0.6616 (0.0171) | 0.5967 (0.0079) | 0.9662 (0.0056) |

Seed 13's slot F1 is 0.030 above seed 14's; seeds 14 and 15 agree to 0.0015.
Intent and frame EM are stable across seeds.

Per-language, mean across the three seeds (n = 2,033 per language per seed):

| language | intent_acc | slot_f1 | frame_em |
| -------- | ---------- | ------- | -------- |
| en-US    | 0.8782     | 0.7246  | 0.6499   |
| hi-IN    | 0.8598     | 0.6478  | 0.5867   |
| te-IN    | 0.8393     | 0.6133  | 0.5535   |

The pooled overall is scored over all 6,099 records; per-language rows are
scored separately, so their mean need not equal the pooled value. The ordering
en > hi > te holds on all three metrics in every seed; the te/en gap is 0.039
intent, 0.111 slot F1 and 0.096 frame EM.

Runtime: 39 minutes per seed on one T4; seeds 14 and 15 ran concurrently on the
two T4s.

### Recipe diagnostics (not results)

Two seed-13 runs selected the recipe. They are recorded so they are not
repeated.

- **5 epochs, same rate:** intent 0.8396, slot_f1 0.2654, frame_em 0.3056.
  `slot_acc_non_o` was 0.0004, 0.0000, 0.0000 for epochs 1-3 and 0.1021 at
  epoch 5: the head was on the label marginal, not the tokens. Ten epochs
  moved it to 0.7955 non-`O` accuracy and slot_f1 0.6813.
- **Heads at 1e-3, backbone at 3e-5:** one epoch gave intent 0.1294, slot_f1
  0.0040. The heads outran the features and converged on the class prior. The
  separate `head_learning_rate` key remains in the config, set equal to the
  backbone rate.

At 10 epochs train intent is 0.96-0.97 against 0.86 validation: the extra epochs
the slot head needed also overfit intent. Early stopping would trade the slot
gain for a higher intent number and turn the validation result into a maximum
over epochs, so the fixed schedule stands.

## System 3 — QLoRA model choice and smoke test (D7)

### Model choice (measured before committing)

Candidates were checked on the Hugging Face Hub and tokenizer fertility was
measured on validation (2,033 utterances per language). Tokens per word are
whitespace-word based; the last columns are Telugu tokens per utterance.

| model                                                     | licence    | params | en tok/word | hi tok/word | te tok/word | te tok/utt | te p95 / max |
| --------------------------------------------------------- | ---------- | ------ | ----------- | ----------- | ----------- | ---------- | ------------ |
| zenteiq-ai/Dhir-2B                                        | apache-2.0 | 2.03B  | 0.9903      | 1.3923      | 2.1450      | 12.27      | 23 / 52      |
| Qwen/Qwen3.5-2B                                           | apache-2.0 | 2.27B  | 1.0758      | 2.0260      | 4.0378      | 23.09      | 43 / 89      |
| Qwen/Qwen3-1.7B                                           | apache-2.0 | 2.03B  | 1.0782      | 4.3280      | 9.9962      | 57.17      | 104 / 223    |
| Qwen/Qwen2.5-1.5B-Instruct                                | apache-2.0 | 1.54B  | 1.0782      | 4.3280      | 9.9962      | 57.17      | 104 / 223    |
| Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0 | other      | 2B     | 1.0670      | 1.7867      | 3.9911      | 22.83      | 43 / 86      |

`CohereLabs/tiny-aya-global` (auto-gated, cc-by-nc-4.0, 3.35B),
`google/gemma-3-1b-it` (manual-gated) and `google/gemma-4-E2B-it` (5.12B stored,
any-to-any multimodal, outside the compact target) were excluded before
training. `Qwen/Qwen3.5-2B` is the first fallback (much better Telugu fertility
than Qwen3-1.7B, but multimodal/hybrid attention adds QLoRA risk);
`Qwen/Qwen3-1.7B` is the safe text-only fallback; the Indic-gemma model has an
`other` licence, an old Gemma-2B backbone and no chat template.

Decision: `zenteiq-ai/Dhir-2B` at revision
`7cbe444cd1e45e25197cfa0f683b2cb575858169`. Apache-2.0 (`LICENSE` and `NOTICE`
verified), ungated, 2.03B parameters, explicitly lists Hindi and Telugu, no-think
chat template, instruction-tuned (SFT + GRPO). It needs
`trust_remote_code=True` for its custom `configuration_dhir.py` /
`modeling_dhir.py`; the code was reviewed (standard PyTorch/Transformers, no
network or file side effects) and the revision is pinned.

### Formatting (instruction + utterance + JSON target)

Messages are `system` (fixed instruction), `user` (utterance) and `assistant`
(compact JSON from the fixed `Example.frame()`); prompt tokens are masked from
the loss (`-100`). `scripts/check_qlora_formatting.py` encoded all 40,641 train
and validation examples with the real Dhir tokenizer, and every target
round-tripped through the fixed `json_target` format. Test split untouched.

| split      | n     | full mean | p95 | p99 | max | over 256 |
| ---------- | ----- | --------- | --- | --- | --- | -------- |
| train      | 34542 | 109.11    | 138 | 156 | 236 | 0        |
| validation | 6099  | 108.92    | 136 | 153 | 183 | 0        |

`max_length: 256` truncates no example.

### 100-step smoke test (plumbing only, not a result)

Config `configs/qlora_smoke.yaml`, script `scripts/smoke_qlora.py`. 900 train
examples (300 per locale), 4-bit NF4 base + double quantization, fp16 compute,
LoRA r=16 / alpha=32 / dropout=0.05 on `q_proj,k_proj,v_proj,o_proj`, effective
batch 8, 100 steps, lr 1e-4, warmup 10, max length 256, seed 13. One Tesla T4
(14.56 GB), torch 2.15.0+cu132, transformers 5.27.0, peft 0.22.0, bitsandbytes
0.51.0, mlflow-skinny 3.19.0.

| check          | measured                                                                                                                 |
| -------------- | ------------------------------------------------------------------------------------------------------------------------ |
| model load     | 5.63 s, 1.87 GB allocated after load                                                                                     |
| training speed | 1.3345 s/step mean (100 steps, 800 examples, 86,327 tokens)                                                              |
| peak memory    | 4.20 GB allocated / 4.29 GB reserved; 0 OOM skips                                                                        |
| checkpoints    | saved at step 50 and step 100; resume from step 50 restored optimizer state and reached 100                              |
| generation     | 6/6 schema-valid JSON on 2 examples per language; 6/6 gold intents; 1.98 s/example sequential greedy (64 max new tokens) |

Runtime quirk found and fixed: transformers 5.27's `GenerationMixin` passes the
KV cache as `cache=...`, while the pinned Dhir forward reads `past_key_values`.
Without an alias every decode step after prefill used an empty cache (`0/6`
valid JSON, logged as run `fdf25558737c4ddaaa0ab7b040f6f33e`);
`install_dhir_cache_alias` in `scripts/smoke_qlora.py` maps `cache` to
`past_key_values`, and the corrected run `96c795af52a14b86a39c68fecb6707a3`
(generation 6/6, `eval/json_validity=1.0`) is the D7 smoke record. Both runs are
kept in the MLflow experiment `indicparse-qlora-smoke`.

## System 3 - QLoRA fine-tuning and rank selection (D8-D9)

Config: `configs/qlora.yaml` (commit `79be3ef`) - Split: validation (6,099 examples, 2,033 per locale) - Data: MASSIVE revision `ed58ac4`
Base model: `zenteiq-ai/Dhir-2B` at revision `7cbe444cd1e45e25197cfa0f683b2cb575858169` (Apache-2.0), loaded 4-bit NF4 with double quantization (`compute_dtype: float16`, `attn_implementation: sdpa`). LoRA is applied to `q_proj,k_proj,v_proj,o_proj` (dropout 0.05, bias none, `lora_alpha = 2r`). Three pre-registered configurations (the maximum allowed) were trained before validation: r=8, 16 and 32. One epoch, micro batch 2, gradient accumulation 4, learning rate 1e-4, weight decay 0.01, max grad norm 1.0, 3% linear warmup then linear decay, `max_length` 256, seed 13, checkpoint every 500 steps (keep 2), `max_new_tokens` 160, `generation_batch_size` 8. Targets use the fixed `json_target` format. Test split untouched.

All variants completed 4,317/4,317 steps on the 34,542 training examples (6 examples dropped by the final incomplete batch), on one Tesla T4 (14.56 GB). Runs were logged to MLflow experiment `indicparse-qlora`.

| variant | r / alpha | trainable params (%) | train (s) | eval (s) | eval s/ex | train peak alloc / reserved (GB) | OOM skips / splits | MLflow run |
| ------- | --------- | -------------------- | --------- | -------- | --------- | -------------------------------- | ------------------- | ---------- |
| r8      | 8 / 16    | 3,211,264 (0.2786%)  | 5,845.3   | 3,037.6  | 0.4980    | 5.09 / 5.40                      | 0 / 0               | `1dcf4b6062774eeb9470025c567af0b8` |
| r16     | 16 / 32   | 6,422,528 (0.5557%)  | 5,871.1   | 3,081.7  | 0.5053    | 5.14 / 5.45                      | 0 / 0               | `ae83af648dd644e9bfd16c756c2909a6` |
| r32     | 32 / 64   | 12,845,056 (1.1052%) | 5,828.2   | 3,061.0  | 0.5019    | 5.23 / 5.55                      | 0 / 0               | `c5168443140642ddba7d05c40d60663d` |

Validation results overall (n = 6,099):

| variant | JSON validity | intent_acc | slot_f1 | frame_em | hallucinated slot rate |
| ------- | ------------- | ---------- | ------- | -------- | ---------------------- |
| r8      | 0.9998        | 0.8642     | 0.7311  | 0.6263   | 0.0035                 |
| r16     | 0.9995        | 0.8693     | 0.7454  | 0.6390   | 0.0038                 |
| r32     | 0.9997        | 0.8756     | 0.7540  | 0.6532   | 0.0038                 |

Post-hoc hallucinated slot-value check: r8 had 21 hallucinated predicted slots across 20 examples (rate per predicted slot 0.003521, per example 0.003279); r16 had 23 across 23 examples (0.003847 / 0.003771); r32 had 23 across 23 examples (0.003817 / 0.003771).

Per-language validation metrics (n = 2,033 per locale):

| variant | locale | JSON validity | intent_acc | slot_f1 | frame_em | hallucinated slot rate |
| ------- | ------ | ------------- | ---------- | ------- | -------- | ---------------------- |
| r8      | en-US  | 0.9995        | 0.8790     | 0.7670  | 0.6621   | 0.0030                 |
| r8      | hi-IN  | 1.0000        | 0.8637     | 0.7166  | 0.6188   | 0.0035                 |
| r8      | te-IN  | 1.0000        | 0.8500     | 0.7094  | 0.5981   | 0.0040                 |
| r16     | en-US  | 0.9990        | 0.8844     | 0.7883  | 0.6793   | 0.0025                 |
| r16     | hi-IN  | 0.9995        | 0.8687     | 0.7277  | 0.6281   | 0.0030                 |
| r16     | te-IN  | 1.0000        | 0.8549     | 0.7197  | 0.6094   | 0.0060                 |
| r32     | en-US  | 0.9990        | 0.8883     | 0.7906  | 0.6886   | 0.0025                 |
| r32     | hi-IN  | 1.0000        | 0.8751     | 0.7412  | 0.6444   | 0.0035                 |
| r32     | te-IN  | 1.0000        | 0.8633     | 0.7300  | 0.6267   | 0.0055                 |

Pre-registered selection on validation chose **`r32`** (highest `frame_em`, 0.653222, vs 0.638957 for r16 and 0.626332 for r8). No tie-breakers were needed (ordering: `frame_em`, then `slot_f1`, `intent_accuracy`, lower LoRA rank, name). `scripts/train_qlora.py --select` wrote `selection.json`. The test split was not evaluated and remains locked for the single D11 pass.

Artifacts (`metrics.json`, `predictions.jsonl`, `adapter_config.json`, `adapter_model.safetensors`) for all three variants are preserved in the private Kaggle datasets `whitejack5/indicparse-qlora-r8-artifacts`, `whitejack5/indicparse-qlora-r16-artifacts` and `whitejack5/indicparse-qlora-r32-artifacts`; per-file sha256 matched after upload.

## Code-mixed evaluation set (D6)

Files: `data/codemixed/codemixed.jsonl`, `data/codemixed/blind30.jsonl`, `data/codemixed/independent_labels.ai-proxy.jsonl`; protocol `docs/codemixed_protocol.md`; labeler guide `docs/codemixed_labeling_guide.md`.

Dataset: 100 original code-mixed utterances (50 `hinglish` in Latin script, 50 `telugu-english` with Telugu script and English tokens), using the closed MASSIVE ontology (60 intents, 55 slot types). `scripts/check_codemixed.py --labels data/codemixed/independent_labels.ai-proxy.jsonl` validates 100 records, 50/50 languages, and 30 independent labels. Dataset frozen before any system output was viewed; no system has been scored on this set (single pass after the D11 freeze).

Frozen SHA-256 checksums:

- `data/codemixed/codemixed.jsonl`: `444A96B1D708B8D33D3406DB8035E801F0B48859AFB84EB284D74D488F831D10`
- `data/codemixed/blind30.jsonl`: `8C637ECD1DB7A0E6EE9B42FB510C5CB20907F1EA114F57903FE233688DFE6404`
- `data/codemixed/independent_labels.ai-proxy.jsonl`: `32535E78A73E63CF54C5360FDD951894B46C643B5292494F6F35B3D0984BEC00`

**Provenance deviations (must be disclosed in the final audit and limitations):**

1. **Authorship:** the 100 utterances were AI-drafted at the project owner's request and saved/accepted by the owner. They are original and not copied or translated from MASSIVE, but they were not literally hand-written by the owner.
2. **Second annotator:** no human friend or other second person was available. The 30 blind items were labeled by a fresh independent AI annotator session that received only the blind items and the ontology and had no access to owner labels, model outputs, or repository files. Its output is stored as `independent_labels.ai-proxy.jsonl` (not `independent_labels.jsonl`). The canonical "ask one friend to label 30 independently" requirement therefore remains **PARTIAL/UNMET**; these numbers are AI-surrogate agreement, not human inter-annotator agreement and must not be reported as human IAA.

**Agreement (AI surrogate, not human IAA; owner labels as reference, 30 blind items):**

| Group | n | Intent agreement | Cohen's kappa | Frame exact | Slot-set exact | Slot-pair micro F1 | TP / FP / FN |
| --------------- | -- | ---------------- | ------------- | ----------- | -------------- | ------------------ | ------------ |
| Overall | 30 | 0.9667 | 0.9649 | 0.7000 | 0.7000 | 0.8438 | 27 / 9 / 1 |
| Hinglish | 15 | 1.0000 | 1.0000 | 0.7333 | 0.7333 | 0.8824 | 15 / 4 / 0 |
| Telugu-English | 15 | 0.9333 | 0.9289 | 0.6667 | 0.6667 | 0.8000 | 12 / 5 / 1 |

Disagreements are mainly extra slots marked by the surrogate (e.g. `song`, `coffee`, `abhi` as slot values) plus one intent-and-slot disagreement (`cm_079`). Surrogate labels were left unedited. A human second labeler can replace the proxy before the single D11 scoring pass and agreement can be recomputed.

## System 4 - prompted frontier baseline on validation (D10)

Config: `configs/prompt.yaml` (D10 commit `c66b83b`) - Split: validation - Data: MASSIVE revision `ed58ac4`
Provider/model: Cohere native v2 Chat API, `command-a-plus-05-2026` at `https://api.cohere.ai/v2/chat`. The key is a free trial key; budget is $0.

Design frozen before the held-out pass:

- Prompt version `prompted-v1`, `system` role, closed MASSIVE ontology (60 intents, 55 slot types).
- 5 few-shot examples per language (15 total; 4 with slots and 1 without per language), sampled from train with seed 13.
- 300 validation examples, 100 per language, sampled with seed 13; the same sampling rule and seed are fixed for the D11 test sample.
- `temperature: 0.0`, `seed: 13`, `max_tokens: 512`, thinking enabled with a 128-token budget, and `response_format` type `json_object` with a frame schema. Only the final `text` block is scored; thinking blocks are never scored.

Validation results (n = 300; 100 per language):

| locale | n | intent_acc | slot_F1 | frame_EM | JSON valid | hallucinated slots / predicted | per-example hallucination rate |
| ------ | --- | ---------- | ------- | -------- | ---------- | ------------------------------- | ------------------------------ |
| en-US  | 100 | 0.8000 | 0.4929 | 0.4000 | 1.0000 | 1 / 109 | 0.0100 |
| hi-IN  | 100 | 0.7600 | 0.4475 | 0.3000 | 1.0000 | 1 / 119 | 0.0100 |
| te-IN  | 100 | 0.7700 | 0.3819 | 0.3100 | 1.0000 | 7 / 105 | 0.0700 |
| all    | 300 | 0.7767 | 0.4420 | 0.3367 | 1.0000 | 9 / 333 | 0.0300 |

Slot precision is 0.4174 and recall is 0.4696 overall (TP 139, FP 194, FN 157). The hallucination post-hoc check flags 9 predicted slot values that do not occur verbatim in the utterance; 9 examples contain at least one such value. The full precision/recall breakdown and per-language hallucination figures are in `runs/prompt/metrics.json` and `docs/d10_manifest.json`.

Operational measurements:

| item | measured |
| ---- | -------- |
| examples / live calls / cache hits | 300 / 297 / 3 (3 validation smoke responses reused from cache) |
| network attempts during the full run | 298 (one retry) |
| ledger total after D10 | 306 of 650 cap; 344 remaining |
| latency mean / p50 / p95 / max (s) | 2.1007 / 1.8834 / 3.8010 / 7.6921 |
| input / output / reasoning tokens | 443,925 / 46,351 / 38,295 |
| billed input / output tokens | 399,825 / 45,143 |
| actual spend | $0 (Cohere free trial) |

The full-run response cache is `runs/prompt/cache.jsonl`; the append-only request ledger is `runs/prompt/spend_ledger.jsonl`. The manifest `docs/d10_manifest.json` has SHA-256 `A80DDCF81B4797428EA30B51A37969BAA06AE172F80EF08FD2582B991309A039`. Frozen assets: system prompt `05668E10B780F0D74B28C7193AA055A015695E9025E9573499F9770ABB15F781`; ontology `5C774E5FE3F1285D02F4BFA3606355932F066A1D5F0FC1D4900BE3737F1D056B`; few-shot set `D73D5F94F907485A295D2F7D4DE4D128E25D2E4E552D907A3B50CD745B23A00E`; validation sample `BE48D1FD79C1D1F2174FAE8E29967DB71721FFCAA480771FE2D2B85441305A77`. Prediction dump `runs/prompt/predictions.jsonl` hashes to `2770C2232F16676B063B3849B8F53E74E9F9395F178D8476B6E31EE01CBB2A3B`; metrics to `B40FC7A6FD5B6DBA84FC915F0B08A544A3D65F9059FEE7A5E27C9D98703E4C9E`.

Caveats: the trial key is free and rate-limited, is not intended for production, and Cohere logs prompts/generations for 30 days; training can be opted out in Data Controls. Actual spend is $0 only because of the trial; list-price cost is reported separately in D13. The JSON schema constrains the frame shape, not the ontology labels or slot values. Prompt generation was run after the test split was already locked by the loader; no test example was read for prompt construction, few-shot selection or sampling.

## Tokenizer fertility for all systems (D13)

Measured on the validation split (2,033 raw utterances per locale, no special tokens, no truncation) by `scripts/tokenizer_fertility.py`; full JSON in `docs/fertility.json`.

| tokenizer | en tok/word | hi tok/word | te tok/word | en tok/utt | hi tok/utt | te tok/utt | te/en fertility | te/en token cost (per utterance) |
| --------- | ----------- | ----------- | ----------- | ---------- | ---------- | ---------- | --------------- | -------------------------------- |
| XLM-R base (candidate) | 1.1766 | 1.2940 | 1.9162 | 8.08 | 9.59 | 10.96 | 1.63x | 1.36x |
| MuRIL base (System 2) | 1.1263 | 1.1273 | 1.7361 | 7.74 | 8.36 | 9.93 | 1.54x | 1.28x |
| Dhir-2B (System 3) | 0.9903 | 1.3923 | 2.1450 | 6.80 | 10.32 | 12.27 | 2.17x | 1.80x |

System 1 uses character n-grams and has no learned subword tokenizer (n/a). System 4's tokenizer is not directly comparable on raw utterance fertility because every API request includes the fixed system prompt and few-shot examples; its measured billed token usage is reported in the System 4 operational table instead. Telugu p95 utterance token counts are 21 (XLM-R), 19 (MuRIL) and 23 (Dhir-2B); maxima are 38, 36 and 52. Fertility ratios and per-utterance cost ratios differ because Telugu uses fewer whitespace words per utterance.

## Pre-D11 operational note (2 January 2027)

Before the held-out pass, `configs/prompt.yaml` raised `billing.max_requests` from 650 to 900. The D10 run left 306 ledger entries (D10 used 297 live calls plus 3 cached smoke hits; earlier failed probes and smoke are also in the ledger), and D11 still needs 300 System 4 test-sample calls plus about 100 System 4 code-mixed calls. A cap of 650 would stop those runs; 900 stays below the 1,000-call monthly trial limit with margin for retries and the unlogged manual probes. No prompt text, ontology, few-shot examples, decoding setting, model, endpoint, sample rule or D10 prediction changed. The D10 manifest `docs/d10_manifest.json` remains the frozen record of the run at commit `c66b83b` with the original config hash `F6F48872687C07B4F2668B90691F5684A48742DDC0A68E7CF77058606B54C3AB`; the D11 freeze records the amended config hash and separately rechecks the D10 prompt-asset hashes.

The D11 freeze cannot be created yet: the System 2 final checkpoints (`runs/final/models/system2/seed{13,14,15}/model.pt` with label maps and validation metrics) and the System 3 selected `r32` adapter (`runs/final/models/system3_r32/` with `adapter_config.json`, `adapter_model.*` and validation `metrics.json`) are not present locally. The checkpoints were not saved during the original D5 GPU run, and the QLoRA artifacts live in private Kaggle datasets without local credentials. Until the artifacts are supplied, System 2 and System 3 held-out results are `UNVERIFIED — Additional evidence is required.` and `scripts/build_d11_freeze.py` refuses to write a freeze.
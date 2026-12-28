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

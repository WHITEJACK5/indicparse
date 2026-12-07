# IndicParse - <the decision this repo makes: small encoder vs QLoRA LLM for en/hi/te intent parsing>

Live: <pending> - Model: <pending> - Blog: <pending>

Status: D1 of 15. No measurements exist yet. Every cell below stays empty until a
logged test run produces it.

## Problem
Who is worse off today; what this changes.

## Result

| System | Intent acc (en / hi / te) | Slot F1 | Frame EM | JSON valid | p95 latency | Cost per 1k |
|---|---|---|---|---|---|---|
| TF-IDF + LR | | n/a | n/a | n/a | | |
| Joint encoder (3 seeds) | | | | n/a | | |
| QLoRA small LLM | | | | | | |
| Prompted frontier (n=300) | | | | | | |

## Architecture
Diagram + three bullets on the data path.

## Why these choices
Model sizes, LoRA rank, why three seeds, why one test run.

## Run it
Three commands.

## Evaluation
Protocol, leak test, significance test.

## Limitations
Three real ones, no hedging.

## Cost and ops
GPU hours used; cost per 1,000 requests; where it breaks.

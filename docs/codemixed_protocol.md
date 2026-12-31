# Code-mixed evaluation set — D6 protocol

Requirement mapping: SPEC §7 ("Your own set"), §9 D6, §11 DoD ("Code-mixed test set scored once"); Guide §7 ("Your own test set"), §10 Week 1.

## Purpose

This is an out-of-distribution test set of hand-written Hinglish and Telugu-English
commands. It measures whether the four systems generalise beyond the MASSIVE
utterances they were trained and selected on. It is never used for training,
prompt selection, threshold tuning or model choice.

## Decisions frozen for this project

- Ontology: the closed MASSIVE ontology from the training split — 60 intents and
  55 slot types. No new intent or slot labels are introduced.
- Size and composition: exactly 100 utterances, 50 `hinglish` (Hindi in Latin
  script mixed with English) and 50 `telugu-english` (Telugu script mixed with
  English tokens).
- Authorship: written and labelled by the project owner, not copied from MASSIVE
  or any other dataset and not scraped. No private data: no real personal names,
  phone numbers, email addresses or home addresses.
- Independent labels: one friend labels 30 utterances (15 per language) without
  seeing the owner's labels; agreement is reported, not used to tune systems.
- Storage: the two hand-authored JSONL files below are committed (small,
  original, non-private). MASSIVE raw files remain ignored by git.
- Freeze and one scoring pass: labels are frozen before any system output on the
  set is inspected. The set is scored once after the D11 freeze; outputs never
  feed back into labels or prompts.

## Files and schema

`data/codemixed/codemixed.jsonl` — one UTF-8 JSON object per line:

    {"id":"cm_001","language":"hinglish","text":"...","intent":"...","slots":[{"slot":"...","value":"..."}]}

Rules: IDs `cm_001`..`cm_100`; language is `hinglish` or `telugu-english`; text
is one line, trimmed; intent is one of the 60; each slot name is one of the 55;
each value is a non-empty verbatim substring of `text`; no duplicate pairs; no
duplicate texts; slots may be empty. Order slots as they appear in the text.

`data/codemixed/blind30.jsonl` — generated with:

    .\.venv\Scripts\python.exe scripts\check_codemixed.py --write-blind data\codemixed\blind30.jsonl

Contains only `id`, `language`, `text` for a deterministic 15+15 sample
(seed 13), so the friend sees no labels.

`data/codemixed/independent_labels.jsonl` — 30 lines keyed by id:

    {"id":"cm_001","intent":"...","slots":[{"slot":"...","value":"..."}]}

Same ontology and verbatim-value rules; IDs must be exactly the blind30 ids.

## Labeling procedure

1. Write an utterance in natural code-mixed speech as a single command; do not
   translate a MASSIVE sentence word-for-word.
2. Choose the single MASSIVE intent that best describes the request as written.
3. Mark every slot-bearing span with its MASSIVE slot type and its exact value
   copied from the text. If the utterance cannot be labelled with the ontology,
   rewrite it rather than inventing a label.
4. Label the author's 100 records first, then generate the blind 30-item sheet.
5. Ask one friend to label blind30 independently, without seeing owner labels,
   model outputs or this chat's discussion of labels.
6. Keep the friend's file untouched; do not edit it after seeing agreement.

## Inter-annotator agreement (project-defined)

`scripts/check_codemixed.py` reports, overall and for the 30 labelled items by
language:
- intent agreement (fraction exact) and Cohen's kappa;
- frame exact agreement (same intent and same slot set);
- slot-set exact agreement (same slot set);
- slot-pair micro F1 between the two label sets (owner as reference; 1.0 when
  neither annotator marked any slot).

No official threshold exists; report all values honestly. Gold labels for
scoring remain the owner's frozen labels.

## Commands

Draft validation while authoring:

    .\.venv\Scripts\python.exe scripts\check_codemixed.py --draft

Final validation (100 records + 30 independent labels):

    .\.venv\Scripts\python.exe scripts\check_codemixed.py

Generate blind sheet:

    .\.venv\Scripts\python.exe scripts\check_codemixed.py --write-blind data\codemixed\blind30.jsonl

## Freeze checklist

- [ ] 100 records pass `check_codemixed.py` final gate with 50/50 languages.
- [ ] `blind30.jsonl` generated and given to the friend; friend labels returned
      as `independent_labels.jsonl` with 30 records.
- [ ] Agreement report pasted into `docs/results.md` (or saved beside the data).
- [ ] SHA-256 checksums of `codemixed.jsonl` and `independent_labels.jsonl`
      recorded before the single scoring pass.
- [ ] No model was trained, prompted, tuned or scored on these files before freeze.
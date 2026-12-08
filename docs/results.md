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
Vocabulary size is an allocation question, not a coverage question: XLM-R
spreads 250k tokens over 100 languages, MuRIL's 197k over Indian languages.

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

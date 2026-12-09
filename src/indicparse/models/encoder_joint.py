"""Joint encoder: one shared backbone, an intent head and a BIO slot head.

Spec section 6, models/encoder_joint. Pooling is [CLS], which is correct for the
BERT-family backbones the spec allows (XLM-R, MuRIL); sentence-transformers mean
pooling does not apply here.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel


class JointEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_intents: int,
        num_labels: int,
        dropout: float = 0.1,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backbone = (
            backbone if backbone is not None else AutoModel.from_pretrained(model_name)
        )
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, num_intents)
        self.slot_head = nn.Linear(hidden, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        sequence = outputs.last_hidden_state
        pooled = self.dropout(sequence[:, 0])
        return self.intent_head(pooled), self.slot_head(self.dropout(sequence))
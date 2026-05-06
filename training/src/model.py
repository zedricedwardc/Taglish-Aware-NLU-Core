"""
Joint Intent Classification + Slot Extraction Model.

Architecture (from thesis):
  Encoder (mBERT / XLM-R / mT5) → Intent Head + Slot Head
  Joint Loss: λ₁·L_intent + λ₂·L_slot + λ₃·L_cs
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoConfig,
    T5EncoderModel,
)

from src.config import (
    INTENT_LABELS, BIO_TAGS,
    LAMBDA_INTENT, LAMBDA_SLOT, LAMBDA_CS,
    MT5_MODEL_NAME,
)


class JointNLUModel(nn.Module):
    """
    Joint Intent Classification and Slot Extraction model.

    Uses a shared encoder with two task-specific heads:
      - Intent head: [CLS] → linear → softmax over intent classes
      - Slot head: per-token → linear → softmax over BIO tags

    Loss = λ₁ * CrossEntropy(intent) + λ₂ * CrossEntropy(slots) + λ₃ * CS_consistency
    """

    def __init__(
        self,
        model_name: str,
        num_intents: int = len(INTENT_LABELS),
        num_slot_labels: int = len(BIO_TAGS),
        dropout_rate: float = 0.1,
        lambda_intent: float = LAMBDA_INTENT,
        lambda_slot: float = LAMBDA_SLOT,
        lambda_cs: float = LAMBDA_CS,
        intent_class_weights: 'torch.Tensor | None' = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_intents = num_intents
        self.num_slot_labels = num_slot_labels
        self.lambda_intent = lambda_intent
        self.lambda_slot = lambda_slot
        self.lambda_cs = lambda_cs

        # Load encoder
        self.is_t5 = "t5" in model_name.lower()
        if self.is_t5:
            self.encoder = T5EncoderModel.from_pretrained(model_name)
            hidden_size = self.encoder.config.d_model
        else:
            self.encoder = AutoModel.from_pretrained(model_name)
            hidden_size = self.encoder.config.hidden_size

        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout_rate)

        # Intent classification head (from [CLS] token)
        self.intent_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_intents),
        )

        # Slot extraction head (per-token BIO classification)
        self.slot_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_slot_labels),
        )

        # Loss functions (intent uses class weights to address imbalance)
        self.intent_loss_fn = nn.CrossEntropyLoss(weight=intent_class_weights)
        self.slot_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        intent_label=None,
        slot_labels=None,
    ):
        # Encode
        if self.is_t5:
            encoder_output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            sequence_output = encoder_output.last_hidden_state
        else:
            encoder_output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            sequence_output = encoder_output.last_hidden_state

        # [CLS] representation for intent
        cls_output = sequence_output[:, 0, :]
        cls_output = self.dropout(cls_output)

        # Intent logits
        intent_logits = self.intent_classifier(cls_output)

        # Slot logits (per-token)
        slot_output = self.dropout(sequence_output)
        slot_logits = self.slot_classifier(slot_output)

        # Compute loss if labels are provided
        total_loss = None
        intent_loss = None
        slot_loss = None

        if intent_label is not None:
            intent_loss = self.intent_loss_fn(intent_logits, intent_label)

        if slot_labels is not None:
            # Reshape for cross entropy: (batch * seq_len, num_labels) vs (batch * seq_len,)
            slot_loss = self.slot_loss_fn(
                slot_logits.view(-1, self.num_slot_labels),
                slot_labels.view(-1),
            )

        if intent_loss is not None and slot_loss is not None:
            # Joint loss: λ₁ * intent + λ₂ * slot
            total_loss = self.lambda_intent * intent_loss + self.lambda_slot * slot_loss

            # CS consistency regularization (optional)
            # Encourages consistent predictions across code-switched variants
            # Implemented as L2 norm of intent logits (mild regularization)
            if self.lambda_cs > 0:
                cs_reg = self.lambda_cs * torch.mean(intent_logits ** 2)
                total_loss = total_loss + cs_reg

        return {
            "loss": total_loss,
            "intent_loss": intent_loss,
            "slot_loss": slot_loss,
            "intent_logits": intent_logits,
            "slot_logits": slot_logits,
        }

    def predict(self, input_ids, attention_mask, token_type_ids=None):
        """Run inference and return predicted intent and slot labels."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
        slot_preds = torch.argmax(outputs["slot_logits"], dim=-1)
        return intent_preds, slot_preds

    @classmethod
    def from_pretrained_encoder(cls, checkpoint_path: str, model_name: str, **kwargs):
        """
        Load a model with the encoder initialized from a checkpoint
        (e.g., after DAPT/TAPT) and freshly initialized task heads.
        """
        model = cls(model_name=model_name, **kwargs)
        # Load only encoder weights from the checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        encoder_state = {
            k.replace("encoder.", ""): v
            for k, v in checkpoint.items()
            if k.startswith("encoder.")
        }
        if encoder_state:
            model.encoder.load_state_dict(encoder_state, strict=False)
        else:
            # Try loading directly (if checkpoint is just the encoder)
            model.encoder.load_state_dict(checkpoint, strict=False)
        return model

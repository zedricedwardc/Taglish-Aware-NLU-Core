"""
PyTorch Dataset classes for the Taglish NLU training pipeline.

Provides:
  - NLUDataset: for joint intent classification + slot extraction
  - MLMDataset: for DAPT/TAPT masked language modeling
"""

import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.config import (
    BIO_TAG_TO_ID, INTENT_TO_ID, FT_MAX_SEQ_LENGTH, MLM_MAX_SEQ_LENGTH,
)


class NLUDataset(Dataset):
    """
    Dataset for joint intent classification and slot extraction.

    Each sample contains:
      - input_ids, attention_mask, token_type_ids (encoder inputs)
      - intent_label (single int)
      - slot_labels (token-level BIO tag ids, aligned to subwords)
      - cs_level (string, for stratified evaluation)
    """

    def __init__(self, data_path: str, tokenizer_name: str, max_length: int = FT_MAX_SEQ_LENGTH):
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Load preprocessed data
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item["tokens"]
        bio_tags = item["bio_tags"]
        intent_id = item["intent_id"]
        cs_level = item["cs_level"]

        # Tokenize with subword alignment
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align BIO tags to subword tokens
        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                # Special tokens ([CLS], [SEP], [PAD])
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                # First subword of a new word → use original BIO tag
                if word_id < len(bio_tags):
                    aligned_labels.append(BIO_TAG_TO_ID.get(bio_tags[word_id], 0))
                else:
                    aligned_labels.append(-100)
            else:
                # Subsequent subwords → propagate I- tag or use -100
                if word_id < len(bio_tags):
                    original_tag = bio_tags[word_id]
                    if original_tag.startswith("B-"):
                        # Propagate as I- tag
                        i_tag = "I-" + original_tag[2:]
                        aligned_labels.append(BIO_TAG_TO_ID.get(i_tag, 0))
                    else:
                        aligned_labels.append(BIO_TAG_TO_ID.get(original_tag, 0))
                else:
                    aligned_labels.append(-100)
            previous_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"])).squeeze(0),
            "intent_label": torch.tensor(intent_id, dtype=torch.long),
            "slot_labels": torch.tensor(aligned_labels, dtype=torch.long),
            "cs_level": cs_level,
        }


class MLMDataset(Dataset):
    """
    Dataset for Masked Language Modeling (DAPT/TAPT).

    Loads plain text sentences and tokenizes them.
    Masking is applied during collation (see MLMCollator).
    """

    def __init__(self, corpus_path: str, tokenizer_name: str, max_length: int = MLM_MAX_SEQ_LENGTH):
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        with open(corpus_path, "r", encoding="utf-8") as f:
            self.sentences = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.sentences[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding.get("token_type_ids", torch.zeros_like(encoding["input_ids"])).squeeze(0),
        }


class MLMCollator:
    """
    Data collator that applies dynamic masking for MLM.

    Following BERT:
      - 15% of tokens are selected for masking
      - Of those: 80% replaced with [MASK], 10% random, 10% unchanged
    """

    def __init__(self, tokenizer_name: str, mlm_probability: float = 0.15):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.mlm_probability = mlm_probability

    def __call__(self, batch):
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        token_type_ids = torch.stack([item["token_type_ids"] for item in batch])

        labels = input_ids.clone()

        # Create masking probability matrix
        probability_matrix = torch.full(labels.shape, self.mlm_probability)

        # Don't mask special tokens
        special_tokens_mask = [
            self.tokenizer.get_special_tokens_mask(val.tolist(), already_has_special_tokens=True)
            for val in labels
        ]
        special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

        # Don't mask padding
        padding_mask = (attention_mask == 0)
        probability_matrix.masked_fill_(padding_mask, value=0.0)

        # Sample masked indices
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # Only compute loss on masked tokens

        # 80% of the time, replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        # 10% of the time, replace with random token
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # The rest (10%) keep the original token

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": labels,
        }


def nlu_collate_fn(batch):
    """Collate function for NLUDataset that handles cs_level strings."""
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "token_type_ids": torch.stack([item["token_type_ids"] for item in batch]),
        "intent_label": torch.stack([item["intent_label"] for item in batch]),
        "slot_labels": torch.stack([item["slot_labels"] for item in batch]),
        "cs_level": [item["cs_level"] for item in batch],
    }

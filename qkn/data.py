"""Token batches from a streamed text dataset.

The first ``heldout_docs`` long-enough documents are reserved for evaluation and never
seen in training.
"""
from __future__ import annotations

from typing import Iterator

import torch


def _texts(dataset: str, name: str | None, split: str, field: str, data_files=None) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(dataset, name, split=split, streaming=True, data_files=data_files)
    for row in ds:
        yield row[field]


def heldout_and_train(tok, dataset: str, name: str | None, split: str, field: str,
                      seq_len: int, heldout_docs: int, data_files=None):
    """Returns (heldout ids of shape (heldout_docs, seq_len), iterator over training documents)."""
    it = _texts(dataset, name, split, field, data_files)
    held = []
    while len(held) < heldout_docs:
        ids = tok(next(it), add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len:
            held.append(ids[:seq_len])
    return torch.tensor(held), it


def batches(tok, texts: Iterator[str], seq_len: int, batch: int) -> Iterator[torch.Tensor]:
    """Contiguous seq_len chunks cut from each document, grouped into batches."""
    rows = []
    for text in texts:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for s in range(0, len(ids) - seq_len + 1, seq_len):
            rows.append(ids[s:s + seq_len])
            if len(rows) == batch:
                yield torch.tensor(rows)
                rows = []

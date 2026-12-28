"""Block inputs of one layer, saved to disk so training runs need not recompute them.

A cache directory holds
    h.f16            block inputs, float16 memmap of shape (n_seq, seq_len, d_model)
    ids.i32          the token ids of each sequence, int32 memmap of shape (n_seq, seq_len)
    pos.pt           rotary (cos, sin) for one sequence; they depend on position only
    heldout_ids.pt   held-out token ids, never part of h.f16
    meta.json        what was cached, and ``n_done``: how many sequences are safely on disk
Only the first ``n_done`` sequences are valid; the rest of the files may be unwritten.
"""
from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

F16_LIMIT = 32_000.0  # float16 overflows at 65,504; refuse anything past about half of that


def to_float16(h: torch.Tensor) -> torch.Tensor:
    """Cast to float16, refusing values that would overflow or are already broken."""
    if not torch.isfinite(h).all():
        raise ValueError("block inputs contain NaN or inf; not caching them")
    top = h.abs().max().item()
    if top > F16_LIMIT:
        raise ValueError(f"block inputs reach {top:.0f}, too close to the float16 limit of 65504")
    return h.to(torch.float16)


def open_maps(path: Path, n_seq: int, seq_len: int, d_model: int, write: bool = False):
    """(h, ids) memmaps. With ``write``, the files are created or grown to n_seq sequences."""
    maps = []
    for name, dtype, shape in (("h.f16", np.float16, (n_seq, seq_len, d_model)),
                               ("ids.i32", np.int32, (n_seq, seq_len))):
        file = path / name
        if write:
            size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
            file.touch()
            if file.stat().st_size < size:
                os.truncate(file, size)
        maps.append(np.memmap(file, dtype=dtype, mode="r+" if write else "r", shape=shape))
    return maps


def write_meta(path: Path, meta: dict) -> None:
    """Replace meta.json in one step, so an interruption cannot leave half a file."""
    tmp = path / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(path / "meta.json")


class ActCache:
    """Read side: the sequences finished at the time of opening."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.n_seq, self.seq_len = self.meta["n_done"], self.meta["seq_len"]
        if self.n_seq == 0:
            raise ValueError(f"cache {self.path} has no finished sequences")
        self.h, self.ids = open_maps(self.path, self.n_seq, self.seq_len, self.meta["d_model"])
        self.pos = torch.load(self.path / "pos.pt")
        self.heldout = torch.load(self.path / "heldout_ids.pt")

    @property
    def tokens(self) -> int:
        return self.n_seq * self.seq_len

    def read(self, rows) -> torch.Tensor:
        """The given sequences as a float16 CPU tensor (len(rows), seq_len, d_model)."""
        return torch.from_numpy(np.stack([self.h[i] for i in rows]))

    def shuffled(self, batch: int, n_batches: int, seed: int) -> Iterator[torch.Tensor]:
        """n_batches batches, in a new random order each epoch. A batch may span two epochs.

        A background thread reads ahead, so the training step does not wait for the disk.
        """
        def rows():
            rng = np.random.default_rng(seed)
            while True:
                yield from rng.permutation(self.n_seq)

        ready: queue.Queue = queue.Queue(maxsize=4)

        def fill():
            try:
                order = rows()
                for _ in range(n_batches):
                    ready.put(self.read([next(order) for _ in range(batch)]))
            except Exception as err:  # hand it to the training loop instead of hanging it
                ready.put(err)

        threading.Thread(target=fill, daemon=True).start()
        for _ in range(n_batches):
            item = ready.get()
            if isinstance(item, Exception):
                raise item
            yield item

    def shuffled_ids(self, batch: int, n_batches: int, seed: int) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
        """(rows, token ids as a long tensor (batch, seq_len)) in the same order ``shuffled`` reads block inputs."""
        rng = np.random.default_rng(seed)
        order: list[int] = []
        for _ in range(n_batches):
            while len(order) < batch:
                order.extend(rng.permutation(self.n_seq).tolist())
            rows, order = np.array(order[:batch]), order[batch:]
            yield rows, torch.from_numpy(np.stack([self.ids[i] for i in rows])).long()

"""Save the inputs of one attention layer to disk, for `train.py --cache`.

Runs the frozen model up to the layer once and stores what the attention block receives
as float16 (2 bytes x d_model per token; about 4 KB per token for Qwen3-1.7B). Rerun the
same command to resume an interrupted cache, or raise --tokens to extend a finished one.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import torch
from transformers import AutoTokenizer

from qkn.attn import block_inputs, get_attn
from qkn.cache import open_maps, to_float16, write_meta
from qkn.data import batches, heldout_and_train
from train import load_model, pick_device

# a resumed cache must agree with the first run on all of these
FIXED = ["model", "layer", "dataset", "dataset_name", "data_files", "split", "text_field", "seq_len",
         "heldout_docs", "dtype"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--layer", type=int, default=12, help="0-indexed decoder layer")
    ap.add_argument("--tokens", type=float, required=True, help="tokens to cache")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--dataset-name", default="sample-10BT")
    ap.add_argument("--data-files", default=None, help="local files, e.g. with --dataset text --dataset-name ''")
    ap.add_argument("--split", default="train")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--heldout-docs", type=int, default=24)
    ap.add_argument("--flush-every", type=int, default=32, help="batches between flushes and progress lines")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--out", default=None, help="default: ~/.cache/qkn/<model name>_L<layer>")
    args = ap.parse_args()

    out = Path(args.out or f"~/.cache/qkn/{args.model.rstrip('/').split('/')[-1]}_L{args.layer}").expanduser()
    if out.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise SystemExit(f"{out} is inside the repo; keep caches outside it")
    out.mkdir(parents=True, exist_ok=True)
    n_seq = int(args.tokens // args.seq_len)
    if n_seq == 0:
        raise SystemExit("--tokens is less than one sequence")

    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else None
    done = 0
    if old:
        diff = {k: (old[k], getattr(args, k)) for k in FIXED if old[k] != getattr(args, k)}
        if diff:
            raise SystemExit(f"{out} holds a different cache (cached, requested): {diff}")
        done = old["n_done"]
        print(f"resuming {out}: {done} sequences already cached")
    if done >= n_seq:
        print(f"nothing to do: {done * args.seq_len} tokens cached, {n_seq * args.seq_len} requested")
        return

    dev = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, getattr(torch, args.dtype)).to(dev).eval()
    model.requires_grad_(False)
    d_model = get_attn(model, args.layer).k_proj.in_features

    need = (n_seq - done) * args.seq_len * (2 * d_model + 4)
    free = shutil.disk_usage(out).free
    print(f"device={dev}  {n_seq} sequences x {args.seq_len} tokens x {d_model}d -> {out}  "
          f"({need / 1e9:.1f} GB to write, {free / 1e9:.0f} GB free)", flush=True)
    if need > 0.95 * free:
        raise SystemExit("not enough disk space")

    held, texts = heldout_and_train(tok, args.dataset, args.dataset_name or None, args.split, args.text_field,
                                    args.seq_len, args.heldout_docs, args.data_files)
    if old:
        if not torch.equal(held, torch.load(out / "heldout_ids.pt")):
            raise SystemExit("the dataset stream now gives different held-out documents; not resuming")
    else:
        torch.save(held, out / "heldout_ids.pt")

    meta = {k: getattr(args, k) for k in FIXED}
    meta |= {"d_model": d_model, "n_seq": n_seq, "n_done": done, "stored_dtype": "float16",
             "date": date.today().isoformat(), "command": f"python {' '.join(sys.argv)}"}
    h_map, ids_map = open_maps(out, n_seq, args.seq_len, d_model, write=True)

    def save() -> None:
        # data first, then the count, so n_done never covers unwritten sequences
        h_map.flush()
        ids_map.flush()
        write_meta(out, meta)

    pos = [p.to(dev) for p in torch.load(out / "pos.pt")] if old else None
    start, at, t0 = done, 0, time.time()  # `at`: sequences read from the stream so far
    for n_batch, ids in enumerate(batches(tok, texts, args.seq_len, args.batch)):
        ids = ids[: n_seq - at]
        skip = min(max(done - at, 0), len(ids))
        if skip and not torch.equal(ids[:skip].int(), torch.from_numpy(ids_map[at:at + skip].copy())):
            raise SystemExit(f"the dataset stream no longer matches the cached tokens at sequence {at}; not resuming")
        at += len(ids)
        ids = ids[skip:]
        if len(ids) == 0:
            t0 = time.time()  # do not count skipping in the speed
            continue
        h, new_pos = block_inputs(model, args.layer, ids.to(dev))
        if pos is None:
            # keep one row, after checking that other tokens give the same embeddings
            _, other = block_inputs(model, args.layer, ids.flip(1).to(dev))
            if not all(torch.equal(a, b) for a, b in zip(new_pos, other)):
                raise SystemExit("position embeddings depend on the tokens; this cache format does not apply")
            pos = [p[:1].clone() for p in new_pos]
            torch.save(tuple(p.cpu() for p in pos), out / "pos.pt")
        if not all(torch.equal(a, b.expand_as(a)) for a, b in zip(new_pos, pos)):
            raise SystemExit("position embeddings differ between batches; this cache format does not apply")
        n = meta["n_done"]
        h_map[n:n + len(ids)] = to_float16(h).cpu().numpy()
        ids_map[n:n + len(ids)] = ids.numpy()
        meta["n_done"] = n = n + len(ids)
        if (n_batch + 1) % args.flush_every == 0 or n >= n_seq:
            save()
            rate = (n - start) * args.seq_len / (time.time() - t0)
            print(f"{n}/{n_seq} sequences  {n * args.seq_len / 1e6:.2f}M tokens  {rate:.0f} tok/s  "
                  f"ETA {(n_seq - n) * args.seq_len / rate / 60:.1f} min", flush=True)
        if n >= n_seq:
            break
    else:
        save()
        print(f"the dataset ran out: {meta['n_done']} of {n_seq} sequences cached")
    print(f"done. {meta['n_done'] * args.seq_len} tokens in {out}")


if __name__ == "__main__":
    main()
    # Everything is flushed. A half-read streamed dataset can leave an Arrow thread that makes a
    # normal interpreter exit hang forever, so leave without waiting for it.
    sys.stdout.flush()
    os._exit(0)

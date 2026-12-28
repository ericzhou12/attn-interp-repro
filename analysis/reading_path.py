"""Three looks at how the neurons could read their input more cheaply. No training; CPU only.

    python analysis/reading_path.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 --full RUN_DIR [--out runs/reading_path.json]

squeeze  The ORIGINAL layer with its query and key projections squeezed through fewer input directions, scored by
         attention-pattern KL against the untouched layer on the held-out documents (query positions >= 32).
           own R     each head keeps the top R directions of its own vectors (what --enc-rank R --freeze-proj uses)
           shared R  ONE projection of R directions for every head of the layer: the best linear bottleneck of all
                     heads' vectors (reduced-rank regression), each head's vector scaled to unit variance first
         Also with only the queries or only the keys squeezed. This is what a reading path loses before any neuron
         is trained; training can win some of it back.
reads    For a trained full-reader run (--full): the share of each neuron's pre-activation variance that a linear
         read of (1) its own head's native vector, (2) a shared projection, can reproduce.
pairs    For the same run: cosine between the read directions of the two neurons that started as the + and - side
         of one ICA axis. -1 means they could share one read direction.
Directions and variances come from 64 cached training sequences; the squeeze is scored on held-out text.
Numbers from a tiny random test model are toy and say nothing about real models.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.neurons import refuse_experts, refuse_hidden, refuse_lateral  # noqa: E402

SKIP = 32


def top_directions(Mh: torch.Tensor, Ch: torch.Tensor, R: int) -> torch.Tensor:
    """One head's projection with only the top R directions of its vectors kept (uncentred second moment Ch)."""
    V = torch.linalg.eigh(Ch).eigenvectors[:, -R:]
    return V @ V.T @ Mh


def per_head(M: torch.Tensor, C: torch.Tensor, R: int, hd: int) -> torch.Tensor:
    return torch.cat([top_directions(M[i:i + hd], C[i:i + hd, i:i + hd], R) for i in range(0, len(M), hd)])


def shared_basis(C: torch.Tensor, hd: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvectors (largest first) of the heads' joint second moment after each head is scaled to unit variance,
    and that scale per row."""
    scale = torch.stack([C[i:i + hd, i:i + hd].diagonal().sum() for i in range(0, len(C), hd)]).rsqrt().repeat_interleave(hd)
    E = torch.linalg.eigh(C * scale[:, None] * scale[None, :]).eigenvectors.flip(1)
    return E, scale


def shared(M: torch.Tensor, E: torch.Tensor, scale: torch.Tensor, R: int) -> torch.Tensor:
    """Every head's projection rebuilt from one R-direction projection of the input."""
    return (E[:, :R] @ (E[:, :R].T @ (scale[:, None] * M))) / scale[:, None]


def explained(W: torch.Tensor, B: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Share of the variance of each row of W x that a linear read of B x reproduces (S: covariance of x)."""
    G, cross = B @ S @ B.T, W @ S @ B.T
    ridge = 1e-9 * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype)
    sol = torch.linalg.lstsq(G + ridge, cross.T).solution.T
    return ((sol * cross).sum(-1) / ((W @ S) * W).sum(-1)).clamp(0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--full", help="a trained full-reader run folder (its ckpt_last.pt), for the reads and pairs parts")
    ap.add_argument("--own", type=int, nargs="*", default=[32, 64, 96])
    ap.add_argument("--shared", type=int, nargs="*", default=[128, 256, 384, 512, 768])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "runs" / "reading_path.json"))
    a = ap.parse_args()
    if a.full:  # before any work: W x is not the whole read of a neuron with a hidden encoder layer or routed blocks
        full = Path(a.full)
        ck = torch.load(full / "ckpt_last.pt" if full.is_dir() else full, map_location="cpu", weights_only=False)
        refuse_hidden(ck, "reading_path.py")
        refuse_experts(ck, "reading_path.py --full")
        refuse_lateral(ck, "reading_path.py --full")
    torch.set_num_threads(a.threads)
    cache = ActCache(a.cache)
    name, layer = cache.meta["model"], cache.meta["layer"]
    toy = Path(name).exists()
    tag = "toy: " if toy else ""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1)
    model.eval().requires_grad_(False)
    attn = get_attn(model, layer)
    hd = attn.head_dim
    Wq, Wk = query_weight(attn).detach().double(), attn.k_proj.weight.detach().double()
    M, nq, d = torch.cat([Wq, Wk]), len(Wq), Wq.shape[1]
    H = len(M) // hd
    x = cache.read(range(0, min(64, cache.n_seq)))
    x = (x[0] if isinstance(x, tuple) else x)[:, 16:].flatten(0, 1).double()
    S = x.T @ x / len(x)
    C = M @ S @ M.T
    E, scale = shared_basis(C, hd)
    variants = {f"own {R}": (per_head(M, C, R, hd), H * R * d) for R in a.own if R < hd}
    variants.update({f"shared {R}": (shared(M, E, scale, R), R * d) for R in a.shared if R < len(M)})
    tot = {k: [0.0, 0.0, 0.0] for k in variants}
    with torch.no_grad():
        for doc in cache.heldout:
            h, pos = block_inputs(model, layer, doc[None])
            h, pos = h.float(), tuple(p.float() for p in pos)
            lp0 = attn_forward(attn, h, pos)[1]
            for k, (Mv, _) in variants.items():
                q_fn = lambda z, W=Mv[:nq].float(): z @ W.T  # noqa: E731
                k_fn = lambda z, W=Mv[nq:].float(): z @ W.T  # noqa: E731
                for i, fns in enumerate(((q_fn, k_fn), (q_fn, None), (None, k_fn))):
                    tot[k][i] += pattern_kl(lp0, attn_forward(attn, h, pos, *fns)[1])[:, :, SKIP:].mean().item()
    n = len(cache.heldout)
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "tokens_for_directions": len(x),
           "heldout_docs": n, "squeeze": {}}
    print(f"{tag}squeeze: attention-pattern KL of the original layer read through fewer directions")
    print(f"{tag}{'reading path':12s} {'projection, % of native Q+K':>28s} {'both':>8s} {'queries only':>13s} {'keys only':>10s}")
    for k, (_, size) in variants.items():
        both, q_only, k_only = (v / n for v in tot[k])
        res["squeeze"][k] = {"projection_share_of_native": size / (H * hd * d), "kl_both": both, "kl_queries_only": q_only,
                             "kl_keys_only": k_only}
        print(f"{tag}{k:12s} {100 * size / (H * hd * d):27.1f}% {both:8.4f} {q_only:13.4f} {k_only:10.4f}")
    if a.full:
        path = Path(a.full)
        xc = x - x.mean(0)                           # a neuron's bias takes care of the mean
        Sc = xc.T @ xc / len(xc)
        res["full_run"] = str(a.full).replace(str(Path.home()), "~")
        res["reads"], res["pairs"] = {}, {}
        for side, off in (("qn", 0), ("kn", nq // hd)):
            W = ck[side]["W"].double()
            own = torch.cat([explained(W[h], M[(off + h) * hd:(off + h + 1) * hd], Sc) for h in range(len(W))])
            row = {"own_head_median": own.median().item(), "own_head_p10": own.quantile(0.1).item()}
            for R in a.shared:
                if R < len(M):
                    P = E[:, :R].T @ (scale[:, None] * M)
                    row[f"shared_{R}_median"] = torch.cat([explained(W[h], P, Sc) for h in range(len(W))]).median().item()
            half = W.shape[1] // 2
            cos = torch.nn.functional.cosine_similarity(W[:, :half], W[:, half:], dim=-1)
            res["reads"][side] = row
            res["pairs"][side] = {"read_cos_median": cos.median().item(), "read_cos_p10": cos.quantile(0.1).item(),
                                  "read_cos_p90": cos.quantile(0.9).item(), "share_below_-0.9": (cos < -0.9).double().mean().item()}
            print(f"{tag}reads {side}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()))
            print(f"{tag}pairs {side}: " + ", ".join(f"{k} {v:.3f}" for k, v in res["pairs"][side].items()))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

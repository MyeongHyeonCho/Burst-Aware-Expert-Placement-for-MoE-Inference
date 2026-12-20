"""Compare two recorded OLMoE runs without loading the model or accessing a GPU.

Decode step t routes the just-generated token t. A comparison at the same
step need not have the same input, so report matched generated prefixes too.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REQUESTS, STEPS, LAYERS, TOP_K = 512, 64, 16, 8


def load_run(folder, digest):
    meta = json.loads((folder / "collector.json").read_text())
    trace = folder / "trace.npz"
    if meta["prompt_sha256"] != digest:
        raise ValueError(f"Prompt digest mismatch in {folder}")
    if hashlib.sha256(trace.read_bytes()).hexdigest() != meta["trace_sha256"]:
        raise ValueError(f"Trace digest mismatch in {folder}")
    if (meta["n_requests"], meta["steps"], meta["prefill_tokens"]) != (REQUESTS, STEPS, 24):
        raise ValueError(f"Unexpected collection dimensions in {folder}")
    with np.load(trace, allow_pickle=False) as data:
        tokens, experts = data["tokens"], data["experts"]
    if (
        tokens.shape != (REQUESTS, STEPS)
        or tokens.dtype.kind not in "iu"
        or tokens.min() < 0
        or tokens.max() >= 50304
        or experts.shape != (REQUESTS, STEPS, LAYERS, TOP_K)
        or experts.dtype.kind not in "iu"
        or experts.size != meta["assignments"]
        or experts.min() < 0
        or experts.max() >= 64
        or (np.diff(np.sort(experts, axis=-1), axis=-1) == 0).any()
    ):
        raise ValueError(f"Malformed token or top-8 trace in {folder}")
    return meta, tokens, experts


def summarize(tokens_a, tokens_b, experts_a, experts_b):
    same_token = tokens_a == tokens_b
    same_prefix = np.logical_and.accumulate(same_token, axis=1)
    ordered = (experts_a == experts_b).all(axis=-1)
    # Each row has eight distinct IDs. Count intersections regardless of order.
    overlap = (experts_a[..., :, None] == experts_b[..., None, :]).any(axis=-1).sum(axis=-1)

    def routes(mask):
        shared = overlap[mask]
        count = shared.size
        total = int(shared.sum())
        return {
            "router_count": count,
            "ordered_matches": int(ordered[mask].sum()),
            "set_matches": int((shared == TOP_K).sum()),
            "overlap_count": total,
            "mean_overlap": total / count if count else None,
            "overlap_fraction": total / (TOP_K * count) if count else None,
        }

    first = np.zeros_like(same_token)
    first[:, 0] = True
    return {
        "requests": len(tokens_a),
        "first_token_matches": int(same_token[:, 0].sum()),
        "token_count": same_token.size,
        "token_matches": int(same_token.sum()),
        "exact_requests": int(same_prefix[:, -1].sum()),
        "first_step": routes(first),
        "first_step_same_token": routes(first & same_prefix),
        "same_prefix": routes(same_prefix),
        "all_steps": routes(np.ones_like(same_token)),
    }


def compare(root=ROOT):
    data = root / "data"
    raw = (data / "prompts.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = list(map(json.loads, raw.splitlines()))
    if (
        [r["id"] for r in rows] != list(range(REQUESTS))
        or any(len(r["tokens"]) != 24 for r in rows)
        or len({tuple(r["tokens"]) for r in rows}) != REQUESTS
    ):
        raise ValueError("Expected 512 distinct ordered prompts of 24 tokens")
    domains = np.array([r["domain"] for r in rows])
    a, ta, ea = load_run(data / "cpu_reference", digest)
    b, tb, eb = load_run(data, digest)
    if a["device"] != "cpu" or b["device"] not in ("cpu", "cuda"):
        raise ValueError("Expected a CPU reference and a CPU or CUDA comparison")
    common = ("model", "revision", "n_params", "dtype", "decode", "attention", "kv_cache")
    for key in common:
        if a[key] != b[key]:
            raise ValueError(f"Collection mismatch for {key}")
    if a["model"] != "allenai/OLMoE-1B-7B-0924":
        raise ValueError("Expected OLMoE-1B-7B-0924")

    def describe(meta):
        fields = ("device", "backend", "batch", "torch", "transformers", "trace_sha256")
        return {key: meta[key] for key in fields}

    return {
        **{key: a[key] for key in common},
        "prompt_sha256": digest,
        "steps": STEPS,
        "prefill_tokens": 24,
        "reference": describe(a),
        "current": describe(b),
        "different_devices": a["device"] != b["device"],
        "different_batches": a["batch"] != b["batch"],
        "overall": summarize(ta, tb, ea, eb),
        "by_domain": {
            name: summarize(*(x[domains == name] for x in (ta, tb, ea, eb)))
            for name in sorted(set(domains.tolist()))
        },
    }


def main(root=ROOT, dest=None):
    comparison = compare(root)
    out = (dest if dest is not None else root / "results") / "devices.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    devices = [comparison[key]["device"] for key in ("reference", "current")]
    print("Saved", out, "for", " vs ".join(devices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(dest=parser.parse_args().out)

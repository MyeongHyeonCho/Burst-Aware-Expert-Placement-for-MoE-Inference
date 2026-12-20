"""Validate greedy decode directly against OLMoE's returned top-k indices.

Use the device and collection batch size recorded in each collector.json.
Replay the entire pilot and every CUDA decode step. CPU checks use two steps.
"""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
STEPS = 2


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(folder, prompts_sha):
    meta = json.loads((folder / "collector.json").read_text())
    path = folder / "trace.npz"
    if sha256(path) != meta["trace_sha256"] or prompts_sha != meta["prompt_sha256"]:
        raise ValueError(f"Unexpected trace or prompt digest in {folder}")
    if (
        meta["device"] not in ("cpu", "cuda")
        or meta["dtype"] != "bfloat16"
        or meta["attention"] != "sdpa"
        or not meta["kv_cache"]
        or meta["batch"] < 1
        or meta["steps"] < 1
        or meta["n_requests"] < 1
    ):
        raise ValueError(f"Unsupported collection configuration in {folder}")
    with np.load(path, allow_pickle=False) as arrays:
        tokens, experts = arrays["tokens"], arrays["experts"]
    shape = (meta["n_requests"], meta["steps"])
    if tokens.shape != shape or experts.shape != (*shape, 16, 8):
        raise ValueError(f"Unexpected trace shape in {folder}")
    return meta, (tokens, experts)


@torch.inference_mode()
def capture(model, inputs, steps=STEPS):
    batch = len(inputs)
    output = model(inputs, use_cache=True, output_router_logits=False, logits_to_keep=1)
    generated, selections = [], []
    original_topk = torch.topk
    layers = {layer.mlp: i for i, layer in enumerate(model.model.layers)}
    active = None

    def enter(block, args):
        nonlocal active
        active = layers[block]

    def leave(block, args, result):
        nonlocal active
        active = None

    def observe(*args, **kwargs):
        actual = original_topk(*args, **kwargs)
        scores = args[0] if args else kwargs["input"]
        if (
            active is not None
            and scores.shape == (batch, 64)
            and actual.indices.shape == (batch, 8)
        ):
            if active in calls:
                raise RuntimeError(f"Ambiguous router calls in layer {active}")
            calls[active] = actual.indices.clone()
        return actual

    # Scope observations to individual MoE blocks, excluding prefill, attention
    # and language model output, even if those stages use topk with the same k.
    with ExitStack() as stack:
        for block in layers:
            stack.enter_context(block.register_forward_pre_hook(enter))
            stack.enter_context(block.register_forward_hook(leave))
        stack.enter_context(patch.object(torch, "topk", observe))
        for _ in range(steps):
            calls = {}
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token[:, 0])
            output = model(
                token,
                use_cache=True,
                past_key_values=output.past_key_values,
                output_router_logits=False,
                logits_to_keep=1,
            )
            if len(calls) != 16:
                raise RuntimeError(f"Expected 16 router calls, saw {len(calls)}")
            selections.append(torch.stack([calls[i] for i in range(16)], dim=1))
    return torch.stack(generated, dim=1).cpu().numpy(), torch.stack(selections, dim=1).cpu().numpy()


def replay(model, inputs, meta, steps):
    """Keep collection batch boundaries, including a final partial batch."""
    n = meta["n_requests"]
    if n > len(inputs) or not 1 <= steps <= meta["steps"]:
        raise ValueError("Requested replay exceeds saved inputs or decode steps")
    device = meta["device"]
    torch.set_num_threads(meta["threads"])
    model.to(device)
    batches = inputs[:n].split(meta["batch"])
    rows = [capture(model, batch.to(device), steps) for batch in batches]
    return tuple(np.concatenate(parts) for parts in zip(*rows)), len(rows)


def compare(observed, saved):
    ids, choices = observed
    tokens, experts = saved
    if ids.shape != tokens.shape or choices.shape != experts.shape:
        raise ValueError("Observed and reference shapes differ")
    keep = choices == experts
    ordered = keep.all(axis=-1)
    sets = (np.sort(choices, axis=-1) == np.sort(experts, axis=-1)).all(axis=-1)
    return {
        "token_count": ids.size,
        "token_matches": int((ids == tokens).sum()),
        "router_count": ordered.size,
        "ordered_top8_matches": int(ordered.sum()),
        "unordered_top8_matches": int(sets.sum()),
        "expert_id_count": keep.size,
        "expert_id_matches_at_same_position": int(keep.sum()),
        "exact": bool((ids == tokens).all() and keep.all()),
    }


def main():
    prompts = ROOT / "data/prompts.jsonl"
    prompt_sha = sha256(prompts)
    inputs = torch.tensor([json.loads(p)["tokens"] for p in prompts.read_text().splitlines()])
    pilot, pilot_ref = reference(ROOT / "data/pilot", prompt_sha)
    meta, main_ref = reference(ROOT / "data", prompt_sha)
    if tuple(inputs.shape) != (512, 24) or meta["steps"] < STEPS:
        raise ValueError("Expected 512 prompts of 24 tokens and at least two main steps")
    if (pilot["model"], pilot["revision"]) != (meta["model"], meta["revision"]):
        raise ValueError("Pilot and main checkpoints must match")

    main_steps = meta["steps"] if meta["device"] == "cuda" else STEPS
    torch.set_num_threads(pilot["threads"])
    torch.manual_seed(20261214)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        ROOT / ".work/model",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    checks = {
        "method": "Observe returned torch.topk indices in model during greedy decode",
        "main_batch": meta["batch"],
        "steps_per_request": main_steps,
        "pilot_steps_per_request": pilot["steps"],
        "pilot_batch": pilot["batch"],
        "pilot_device": pilot["device"],
        "pilot_threads": pilot["threads"],
        "prompt_sha256": prompt_sha,
        "pilot_sha256": pilot["trace_sha256"],
        "main_sha256": meta["trace_sha256"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": meta["threads"],
        "device": meta["device"],
        "dtype": "bfloat16",
        "attention": "sdpa",
    }
    # Preserve the original small CPU pilot's pre-optimization layout check.
    # Never run the unoptimized final projection on a large batch.
    is_eight = pilot["n_requests"] == pilot["batch"] == 8
    if is_eight and pilot["device"] == "cpu":
        unmodified, _ = replay(model, inputs, pilot, pilot["steps"])
        checks["batch8_vs_pilot"] = compare(unmodified, pilot_ref)

    model.lm_head.register_forward_pre_hook(lambda m, args: (args[0].contiguous(),))
    checks["main_contiguous_lm_head"] = True
    small, checks["pilot_batches_verified"] = replay(model, inputs, pilot, pilot["steps"])
    checks["pilot_requests_verified"] = len(small[0])
    checks["matched_pilot"] = compare(small, pilot_ref)
    if is_eight:
        checks["batch8_contiguous_lm_head_vs_pilot"] = checks["matched_pilot"]
        checks.setdefault("batch8_vs_pilot", checks["matched_pilot"])
        # A cross-batch comparison is diagnostic only. BF16 can be shape-sensitive.
        if meta["n_requests"] >= 8:
            common = min(STEPS, pilot["steps"])
            checks["batch8_vs_main_first8"] = compare(
                tuple(a[:, :common] for a in small), tuple(a[:8, :common] for a in main_ref)
            )
    matched, checks["main_batches_verified"] = replay(model, inputs, meta, main_steps)
    checks["main_requests_verified"] = len(matched[0])
    checks["matched_main_batch_vs_main"] = compare(
        matched, tuple(a[:, :main_steps] for a in main_ref)
    )
    checks["matched_shape_pass"] = (
        checks["matched_pilot"]["exact"] and checks["matched_main_batch_vs_main"]["exact"]
    )
    out = ROOT / "results/route_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2), flush=True)
    if not checks["matched_shape_pass"]:
        raise SystemExit("A matched-shape verification failed. Inspect results/route_check.json.")


if __name__ == "__main__":
    main()

"""Check archived CUDA collection evidence offline, before fitting placements.

Only NumPy is needed. Verify the complete trace structure and the saved
independent forward-pass comparison (all 64 main decode steps per request). These
consistency checks cannot authenticate the provenance of edited archives.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = "4a35be7fd2b2aec9d5e29b76c239f06ac370b6746ee939c3e2ec94cc78f9b23e"
PARAMS = 6_919_161_856
WEIGHTS_MIB = 2 * PARAMS / 2**20
PHASES = ("load", "expert", "prefill", "decode", "export")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expect(record, label, **fields):
    for key, expected in fields.items():
        value = record.get(key)
        check(
            type(value) is type(expected) and value == expected,
            f"{label}.{key} expected {expected!r}, got {value!r}",
        )


def positive(value, label):
    check(
        type(value) in (int, float) and math.isfinite(value) and value > 0,
        f"{label} must be positive and finite",
    )
    return value


def timings(values, count, label):
    check(isinstance(values, list) and len(values) == count, f"{label} needs {count} samples")
    return sum(positive(x, label) for x in values)


def gpu_info(meta, label, require_5090):
    gpu = meta["gpu"]
    expect(gpu, label + ".gpu", native_bf16=True, name=meta["backend"])
    check(isinstance(gpu["name"], str) and gpu["name"].strip(), f"{label} GPU name missing")
    if require_5090:
        check(re.search(r"\bRTX 5090\b", gpu["name"], re.I), f"{label} requires an RTX 5090")
    check(type(gpu["device_index"]) is int and gpu["device_index"] >= 0, f"{label} device index")
    check(
        type(gpu["multiprocessor_count"]) is int and gpu["multiprocessor_count"] > 0,
        f"{label} multiprocessor count",
    )
    for key in ("compute_capability", "torch_cuda_version"):
        check(re.fullmatch(r"\d+\.\d+(?:\.\d+)?", gpu[key]), f"{label} invalid {key}")
    check(int(gpu["compute_capability"].split(".")[0]) >= 8, f"{label} requires native BF16")
    check(
        gpu["cudnn_version"] is None
        or (type(gpu["cudnn_version"]) is int and gpu["cudnn_version"] > 0),
        f"{label} invalid cuDNN version",
    )
    total = positive(gpu["total_memory_MiB"], label + ".total_memory_MiB")
    for key in ("torch", "python", "transformers", "numpy"):
        check(isinstance(meta[key], str) and meta[key].strip(), f"{label} missing {key} version")
    check("+cpu" not in meta["torch"].lower(), f"{label} used CPU PyTorch")
    return total


def memory(record, prefix, total, label):
    used = positive(record[prefix + "peak_allocated_MiB"], label + " allocated")
    reserved = positive(record[prefix + "peak_reserved_MiB"], label + " reserved")
    check(
        WEIGHTS_MIB <= used <= reserved <= total,
        f"{label} inconsistent BF16 weight, allocated, reserved or physical memory",
    )
    return used, reserved


def measurements(meta, label, total):
    n, width, steps = meta["n_requests"], meta["batch"], meta["steps"]
    check(type(width) is int and 1 <= width <= n, f"{label} invalid batch size")
    check(type(meta["threads"]) is int and meta["threads"] > 0, f"{label} invalid thread count")
    positive(meta["peak_rss_MiB"], label + ".peak_rss_MiB")
    measured = positive(meta["load_s"], label + ".load_s")
    for key, repeats in (("expert_L8_E0_us", 1), ("expert_L8_E0_cuda_event_us", 32)):
        for size in ("2", "8", "64"):
            measured += timings(meta[key][size], 30, f"{label}.{key}.{size}") * repeats * 1e-6

    peaks = {s: memory(meta, s + "_", total, f"{label}.{s}") for s in PHASES}
    check(
        memory(meta, "", total, label) == tuple(map(max, zip(*peaks.values()))),
        f"{label} global peaks do not match phases",
    )
    batches = meta["batches"]
    check(len(batches) == math.ceil(n / width), f"{label} incomplete batch log")
    by_phase = {"prefill": [], "decode": []}
    for i, row in enumerate(batches):
        loc = f"{label}.batches[{i}]"
        expect(
            row, loc, batch_index=i, first_request=i * width, batch_size=min(width, n - i * width)
        )
        measured += positive(row["prefill_s"], loc + ".prefill_s")
        measured += timings(row["decode_s"], steps, loc + ".decode_s")
        for s in by_phase:
            by_phase[s].append(memory(row, s + "_", total, f"{loc}.{s}"))
    for s, values in by_phase.items():
        check(peaks[s] == tuple(map(max, zip(*values))), f"{label}.{s} inconsistent batch peaks")
    check(
        measured <= positive(meta["elapsed_s"], label + ".elapsed_s") * 1.01,
        f"{label} recorded sequential work exceeds elapsed time",
    )


def collection(folder, pilot, require_5090):
    n, steps, label = (8, 2, "pilot") if pilot else (512, 64, "main")
    meta = json.loads((folder / "collector.json").read_text())
    expect(
        meta,
        label,
        device="cuda",
        model="allenai/OLMoE-1B-7B-0924",
        revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5",
        n_params=PARAMS,
        dtype="bfloat16",
        attention="sdpa",
        kv_cache=True,
        decode="greedy fixed length; EOS retained",
        prefill_tokens=24,
        prompt_sha256=PROMPTS,
        n_requests=n,
        steps=steps,
        assignments=n * steps * 16 * 8,
        expert_warmup=5,
        expert_samples=30,
        expert_cuda_event_calls_per_sample=32,
    )
    if pilot:
        expect(meta, label, batch=8)
    measurements(meta, label, gpu_info(meta, label, require_5090))
    trace = folder / "trace.npz"
    expect(meta, label, trace_sha256=sha256(trace.read_bytes()).hexdigest())
    with np.load(trace, allow_pickle=False) as arrays:
        ids, tokens = arrays["experts"], arrays["tokens"]
    check(
        ids.shape == (n, steps, 16, 8) and ids.dtype == np.uint8,
        f"{label} expected [request, step, 16 layers, top-8] uint8",
    )
    check(
        ids.max() < 64 and np.all(np.diff(np.sort(ids, axis=-1), axis=-1) > 0),
        f"{label} invalid or repeated expert IDs",
    )
    check(
        tokens.shape == (n, steps)
        and tokens.dtype == np.int32
        and tokens.min() >= 0
        and tokens.max() < 50304,
        f"{label} invalid token IDs",
    )
    expect(meta, label, requests_with_eos=int((tokens == 50279).any(axis=1).sum()))
    return meta


def verify(root=ROOT, require_5090=False):
    """Read only the supplied run directory. No device, model or driver calls."""
    data = Path(root) / "data"
    check(
        sha256((data / "prompts.jsonl").read_bytes()).hexdigest() == PROMPTS,
        "Input differs from the fixed set of 512 prompts",
    )
    pilot = collection(data / "pilot", True, require_5090)
    main = collection(data, False, require_5090)
    for key in ("gpu", "torch", "transformers"):
        check(main[key] == pilot[key], f"Pilot and main disagree on {key}")
    routes = json.loads((Path(root) / "results/route_check.json").read_text())
    expect(
        routes,
        "route_check",
        device="cuda",
        pilot_device="cuda",
        matched_shape_pass=True,
        dtype="bfloat16",
        attention="sdpa",
        main_contiguous_lm_head=True,
        torch=main["torch"],
        transformers=main["transformers"],
        prompt_sha256=PROMPTS,
        pilot_sha256=pilot["trace_sha256"],
        main_sha256=main["trace_sha256"],
        pilot_batch=8,
        main_batch=main["batch"],
        pilot_threads=pilot["threads"],
        threads=main["threads"],
        pilot_steps_per_request=2,
        steps_per_request=main["steps"],
        pilot_requests_verified=8,
        main_requests_verified=512,
        pilot_batches_verified=1,
        main_batches_verified=len(main["batches"]),
    )
    # Different collection shapes can induce different BF16 rounding. Require
    # exact within-shape checks, never equality between different batch sizes.
    for key, meta in (("matched_pilot", pilot), ("matched_main_batch_vs_main", main)):
        tokens = meta["n_requests"] * meta["steps"]
        routers = tokens * 16
        expect(
            routes[key],
            key,
            exact=True,
            token_count=tokens,
            token_matches=tokens,
            router_count=routers,
            ordered_top8_matches=routers,
            unordered_top8_matches=routers,
            expert_id_count=routers * 8,
            expert_id_matches_at_same_position=routers * 8,
        )
    return dict(
        status="pass",
        device="cuda",
        gpu=main["gpu"]["name"],
        batch=main["batch"],
        pilot_trace_sha256=pilot["trace_sha256"],
        main_trace_sha256=main["trace_sha256"],
        main_assignments=main["assignments"],
        main_batches=len(main["batches"]),
        replay_steps_per_request=main["steps"],
        pilot_router_checks=256,
        main_router_checks=main["assignments"] // 8,
        peak_allocated_MiB=main["peak_allocated_MiB"],
        peak_reserved_MiB=main["peak_reserved_MiB"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Directory containing data/ and results/"
    )
    parser.add_argument(
        "--require-5090", action="store_true", help="Require an RTX 5090 model name"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.root, args.require_5090), indent=2))
    except (ValueError, TypeError, KeyError, OSError, AttributeError, BadZipFile) as exc:
        raise SystemExit(f"CUDA archive validation FAILED: {exc}") from exc

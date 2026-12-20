"""Collect actual greedy decode choices. No router changes, teacher forcing or prefill in the trace."""

import argparse
import hashlib
import json
import os
import platform
import resource
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

REVISION = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MODEL = "allenai/OLMoE-1B-7B-0924"
WARMUP = 5
SAMPLES = 30
EVENT_CALLS = 32


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def gpu_metadata():
    index = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(index)
    return dict(
        device_index=index,
        name=prop.name,
        compute_capability=f"{prop.major}.{prop.minor}",
        multiprocessor_count=prop.multi_processor_count,
        total_memory_MiB=prop.total_memory / 2**20,
        torch_cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(),
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
    )


def record_peaks(info, phase, batch=None):
    """Save absolute allocator peaks, including weights and cached blocks.

    Closing each phase resets the counters, not the allocator. Retain the
    maximum across all phases as well as per-phase and per-batch maxima.
    """
    for key, value in (
        ("peak_allocated_MiB", torch.cuda.max_memory_allocated() / 2**20),
        ("peak_reserved_MiB", torch.cuda.max_memory_reserved() / 2**20),
    ):
        field = f"{phase}_{key}"
        info[key] = max(info.get(key, 0), value)
        info[field] = max(info.get(field, 0), value)
        if batch is not None:
            batch[field] = value
    torch.cuda.reset_peak_memory_stats()


def expert_timings(expert, info):
    """Time a local hot expert. No router, host transfer or network is included."""
    dev = info["device"]
    info.update(expert_L8_E0_us={}, expert_warmup=WARMUP, expert_samples=SAMPLES)
    if dev == "cuda":
        info.update(expert_L8_E0_cuda_event_us={}, expert_cuda_event_calls_per_sample=EVENT_CALLS)
    for size in (2, 8, 64):
        x = torch.randn(size, 2048, dtype=torch.bfloat16, device=dev)
        host = []
        for _ in range(WARMUP + SAMPLES):
            sync(dev)
            start = perf_counter()
            expert(x)
            sync(dev)
            host.append(1e6 * (perf_counter() - start))
        info["expert_L8_E0_us"][str(size)] = host[WARMUP:]
        if dev == "cuda":
            # Separate pass to keep event instrumentation out of the host
            # timings. Stream elapsed time includes any launch-induced gaps.
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(WARMUP + SAMPLES):
                begin.record()
                for _ in range(EVENT_CALLS):
                    expert(x)
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) * 1000 / EVENT_CALLS)
            info["expert_L8_E0_cuda_event_us"][str(size)] = samples[WARMUP:]


def save_run(dst, ids, tokens, info, started):
    """Publish complete files without replacing another run's output."""
    with TemporaryDirectory(dir=dst) as temp:
        trace = Path(temp) / "trace.npz"
        meta = Path(temp) / "collector.json"
        np.savez_compressed(trace, experts=ids, tokens=tokens)
        info.update(
            trace_sha256=sha(trace),
            assignments=ids.size,
            peak_rss_MiB=rss(),
            elapsed_s=perf_counter() - started,
        )
        meta.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        # Hard links install each file atomically and reject concurrent writers.
        os.link(trace, dst / trace.name)
        try:
            os.link(meta, dst / meta.name)
        except OSError:
            (dst / trace.name).unlink()
            raise


@torch.inference_mode()
def run(args):
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the device and CUDA PyTorch installation.")
    if not 1 <= args.count <= 512 or min(args.batch, args.threads, args.steps) < 1:
        raise ValueError("Require 1–512 requests and positive batch, thread and step counts.")
    dst = Path(args.out)
    if any((dst / name).exists() for name in ("trace.npz", "collector.json")):
        raise FileExistsError(
            f"Collection already exists in {dst}. Choose a fresh --out directory."
        )
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261214)
    dst.mkdir(exist_ok=True, parents=True)
    prompts = Path("data/prompts.jsonl")
    rows = list(map(json.loads, prompts.read_text().splitlines()))
    assert [p["id"] for p in rows] == list(range(512))
    assert len(set(tuple(p["tokens"]) for p in rows)) == 512
    inputs = torch.tensor([p["tokens"] for p in rows][: args.count], dtype=torch.long)
    assert inputs.shape == (args.count, 24)
    if dev == "cuda":
        gpu = gpu_metadata()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to(dev)
    )
    # Avoid materializing a batch of transposed 50,304 x 2,048 matrices on CPU
    # when the last position of the prefill tensor has a non-contiguous stride.
    model.lm_head.register_forward_pre_hook(lambda m, arg: (arg[0].contiguous(),))
    config = model.config
    assert (
        config.hidden_size,
        config.num_experts,
        config.num_hidden_layers,
        config.num_experts_per_tok,
        config.norm_topk_prob,
    ) == (2048, 64, 16, 8, False)
    pcount = sum(p.numel() for p in model.parameters())
    assert pcount == 6919161856
    sync(dev)
    load_seconds = perf_counter() - t0
    info = dict(
        model=MODEL,
        revision=REVISION,
        n_params=pcount,
        dtype="bfloat16",
        device=dev,
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
        backend=torch.cuda.get_device_name()
        if dev == "cuda"
        else next(
            s.split(":")[-1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        threads=args.threads,
        steps=args.steps,
        batch=args.batch,
        n_requests=len(inputs),
        prompt_sha256=sha(prompts),
        prefill_tokens=24,
        load_s=load_seconds,
        decode="greedy fixed length; EOS retained",
        attention="sdpa",
        kv_cache=True,
        batches=[],
    )
    if dev == "cuda":
        info["gpu"] = gpu
        record_peaks(info, "load")
    print(json.dumps(info), flush=True)
    expert_timings(model.model.layers[8].mlp.experts[0], info)
    if dev == "cuda":
        record_peaks(info, "expert")
    all_ids, all_tokens = [], []
    batches = inputs.split(args.batch)
    for batch_i, x in enumerate(batches):
        first = batch_i * args.batch
        print(f"batch {batch_i + 1}/{len(batches)} prefill {len(x)} requests", flush=True)
        sync(dev)
        t = perf_counter()
        out = model(x.to(dev), use_cache=True, logits_to_keep=1)
        sync(dev)
        t1 = perf_counter()
        timings = dict(
            batch_index=batch_i,
            first_request=first,
            batch_size=len(x),
            prefill_s=t1 - t,
            decode_s=[],
        )
        if dev == "cuda":
            record_peaks(info, "prefill", timings)
        print("prefill s", t1 - t, "RSS(MiB)", rss(), flush=True)
        route, tokens = [], []
        # Avoid invoking the optional training-only auxiliary loss on CPU.
        # Hooks observe each gate once per decode pass and never mutate its output.
        logits = []
        hooks = [
            layer.mlp.gate.register_forward_hook(lambda m, args, value: logits.append(value))
            for layer in model.model.layers
        ]
        try:
            for step in range(args.steps):
                logits.clear()
                start = perf_counter()
                y = out.logits[:, -1].argmax(-1, keepdim=True)
                tokens.append(y[:, 0])
                # Request only final-position logits, with actual generated IDs as next input.
                out = model(
                    y,
                    past_key_values=out.past_key_values,
                    use_cache=True,
                    output_router_logits=False,
                    logits_to_keep=1,
                )
                assert len(logits) == 16
                # Match Transformers OlmoeSparseMoeBlock.forward, including BF16 ties.
                ids = torch.stack(
                    [
                        torch.topk(logit.softmax(dim=1, dtype=torch.float32), 8, dim=-1).indices
                        for logit in logits
                    ],
                    1,
                )
                assert ids.shape == (len(x), 16, 8)
                route.append(ids.byte())
                sync(dev)
                timings["decode_s"].append(perf_counter() - start)
                print(
                    "decode",
                    batch_i,
                    step + 1,
                    round(timings["decode_s"][-1], 4),
                    "s",
                    "RSS(MiB)",
                    round(rss()),
                    flush=True,
                )
        finally:
            for hook in hooks:
                hook.remove()
        if dev == "cuda":
            record_peaks(info, "decode", timings)
        all_ids.append(torch.stack(route, 1).cpu().numpy())
        all_tokens.append(torch.stack(tokens, 1).cpu().numpy().astype(np.int32))
        if dev == "cuda":
            record_peaks(info, "export")
        logits.clear()
        del out, route, tokens, ids, y
        info["batches"].append(timings)
        print(f"completed {first + len(x)}/{len(inputs)} requests", flush=True)
    ids, tokens = np.concatenate(all_ids), np.concatenate(all_tokens)
    assert ids.shape == (len(inputs), args.steps, 16, 8)
    assert tokens.shape == (len(inputs), args.steps)
    assert ids.max() < 64 and (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all()
    info["requests_with_eos"] = int((tokens == config.eos_token_id).any(1).sum())
    save_run(dst, ids, tokens, info, t0)
    print("completed", info["trace_sha256"], info["elapsed_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--model", default=".work/model")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--out", default="data")
    run(p.parse_args())

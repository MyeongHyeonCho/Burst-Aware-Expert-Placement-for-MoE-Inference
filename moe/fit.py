"""Fit on calibration, choose one whole-model seed on validation. No test metrics here."""

import argparse
from pathlib import Path
from time import perf_counter, process_time
import json
import numpy as np
import pandas as pd

from .design import (
    METHODS,
    SCENARIOS,
    SEEDS,
    ROOT,
    cut,
    partition,
    pct,
    sources,
    tail,
    trace,
    windows,
)
from .network import topology, traffic, replay
from .search import load_only, guard_value, search, proxy, GUARD


def candidate(n, topo, method, seed):
    if method == "rr":
        return np.arange(64) % 4, {}
    if method == "load":
        return load_only(n), {}
    if method == "cut":
        return cut(n)
    mode, obj = method.split("_")
    return search(n, topo, obj, mode, seed, steps=64, swaps=256 if mode == "ste" else 320)


def fit(ids, requests, out):
    all_candidates, selected = [], []
    for src, B, fabric in SCENARIOS:
        cal = windows(ids, requests["cal"], src, B)
        val = windows(ids, requests["val"], src, B)
        topo = topology(fabric)
        print("fit", src, B, fabric, flush=True)
        ref = [guard_value(n, load_only(n)) for n in cal]
        for method in METHODS:
            if method == "cut" and fabric == "uniform":
                continue
            options = []
            for seed in SEEDS if "_" in method else (0,):
                trials = []
                for layer, (n, v) in enumerate(zip(cal, val)):
                    t, cpu_start = perf_counter(), process_time()
                    owner, audit = candidate(n, topo, method, seed)
                    elapsed = perf_counter() - t
                    cpu = process_time() - cpu_start
                    g = guard_value(n, owner)
                    assert np.array_equal(np.bincount(owner, minlength=4), [16] * 4)
                    # Report raw round-robin even where it fails the guard, never use it
                    # as an input to optimization or as a deployment recommendation.
                    assert method == "rr" or g <= ref[layer] * GUARD
                    z = proxy(n, owner, topo)
                    dispatch, combine = replay(traffic(v, owner), topo)
                    latency = dispatch + combine
                    trials.append(
                        dict(
                            policy=src,
                            batch=B,
                            fabric=fabric,
                            method=method,
                            seed=seed,
                            layer=layer,
                            owner="".join(map(str, owner)),
                            search_s=elapsed,
                            search_cpu_s=cpu,
                            guard_ref=ref[layer],
                            guard_limit=ref[layer] * GUARD,
                            guard_final=g,
                            feasible=g <= ref[layer] * GUARD,
                            cal_z_mean=z.mean(),
                            cal_z_p95=pct(z),
                            cal_z_cvar=tail(z),
                            val_p95=pct(latency),
                            val_mean=latency.mean(),
                        )
                        | audit
                    )
                options.append(trials)
            winner = min(
                options,
                key=lambda ts: (
                    round(float(np.mean([t["val_p95"] for t in ts])), 10),
                    round(float(np.mean([t["val_mean"] for t in ts])), 10),
                    ts[0]["seed"],
                ),
            )
            for ts in options:
                for trial in ts:
                    trial["selected"] = ts is winner
                    all_candidates.append(trial)
            selected += winner
    frame = pd.DataFrame(all_candidates)
    frame.to_csv(out / "search.csv", index=False)
    # Include a machine-readable table with one unambiguous integer per expert.
    frame = pd.DataFrame(selected)
    cols = ["policy", "batch", "fabric", "method", "seed", "layer", "feasible"]
    table = pd.DataFrame(
        [list(map(int, s)) for s in frame.owner], columns=[f"E{i}" for i in range(64)]
    )
    pd.concat([frame[cols], table], axis=1).to_csv(out / "placements.csv", index=False)
    (out / "split.json").write_text(
        json.dumps({s: r.tolist() for s, r in requests.items()}, indent=1) + "\n"
    )
    rows = [
        dict(
            split=s,
            request=int(req),
            batch16=i // 16,
            batch64=i // 64,
            mixed=int(sources(8, "mixed")[i % 8]),
            pinned=int(sources(8, "pinned")[i % 8]),
        )
        for s, rr in requests.items()
        for i, req in enumerate(rr)
    ]
    pd.DataFrame(rows).to_csv(out / "requests.csv", index=False)
    print("selected", len(frame), "from", len(all_candidates), "layer placements", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    fit(trace(), partition(), out)

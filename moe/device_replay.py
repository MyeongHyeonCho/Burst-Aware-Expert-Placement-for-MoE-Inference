"""Freeze all placements selected on CUDA. Change only the held-out routing trace."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from moe.design import ROOT, SCENARIOS, partition, pct, sources, windows
from moe.network import replay, topology, traffic
from scripts.audit import messages, phase
from scripts.compare_devices import compare


def run(folder):
    comparison = compare(ROOT)
    if (comparison["reference"]["device"], comparison["current"]["device"]) != ("cpu", "cuda"):
        raise ValueError("The fixed-placement control requires distinct CPU and CUDA traces")
    chosen = pd.read_csv(folder / "placements.csv")
    main = pd.read_csv(folder / "summary.csv").set_index(["policy", "batch", "fabric", "method"])
    traces = {}
    for name, loc in (("gpu", "data"), ("cpu", "data/cpu_reference")):
        with np.load(ROOT / loc / "trace.npz") as archive:
            traces[name] = archive["experts"]
    test = partition()["test"]
    results = []
    for policy, batch, fabric in SCENARIOS:
        subset = chosen.query("policy==@policy and batch==@batch and fabric==@fabric")
        cols = [f"E{i}" for i in range(64)]
        topo = topology(fabric)
        for device, trace in traces.items():
            ns = windows(trace, test, policy, batch)
            for method in ("ste_demand", "ste_mean", "ste_tail"):
                group = subset[subset.method == method].sort_values("layer")
                if group.layer.tolist() != list(range(16)) or not group.feasible.all():
                    raise ValueError("Expected a feasible mapping at every layer")
                owners = group[cols].to_numpy()
                counts = np.stack([traffic(n, o) for n, o in zip(ns, owners)])
                d, c = replay(counts.reshape(-1, 4, 4), topo)
                latencies = (d + c).reshape(16, -1)
                # Reconstruct messages and flow rates independently for both input traces.
                check, _, _ = messages(trace[test], sources(len(test), policy), owners, batch)
                np.testing.assert_array_equal(counts, check)
                np.testing.assert_allclose(
                    latencies, 2 * phase(check, fabric == "shared"), atol=1e-9, rtol=0
                )
                latency = pct(latencies).mean()
                if device == "gpu":
                    base = main.loc[(policy, batch, fabric, method)]
                    np.testing.assert_allclose(latency, base.p95_us, atol=1e-9, rtol=0)
                results.append(
                    dict(
                        policy=policy,
                        batch=batch,
                        fabric=fabric,
                        method=method,
                        trace=device,
                        seed=int(group.seed.iloc[0]),
                        p95_us=latency,
                        step_p95_us=pct(latencies.sum(0)),
                    )
                )
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frame = run(args.out)
    if args.check:
        pd.testing.assert_frame_equal(
            frame, pd.read_csv(ROOT / "results/device_replay.csv"), rtol=0, atol=1e-9
        )
        print("PASS: fixed-placement device replay, 48 measurements")
    frame.to_csv(args.out / "device_replay.csv", index=False)

"""Reconstruct the main comparison and the shared-link example from replay windows."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = tuple(product(("mixed", "pinned"), (16, 64), ("uniform", "shared")))
METHODS = ("rr", "load", "ste_demand", "ste_mean", "ste_tail")


def p95(latency):
    """Nearest-rank percentile over windows, separately for each layer."""
    return np.quantile(latency, 0.95, axis=1, method="inverted_cdf")


def comparison(folder, raw):
    summary = pd.read_csv(folder / "summary.csv").set_index(
        ["policy", "batch", "fabric", "method"], verify_integrity=True
    )
    pairs = pd.read_csv(folder / "paired.csv").set_index(
        ["policy", "batch", "fabric", "reference", "alternative"], verify_integrity=True
    )
    print("Mean per-layer p95 (us)                                    Tail vs Demand")
    print("Policy    B Fabric       RR    Load  Demand   Trace    Tail     Gain   95% interval")
    for policy, batch, fabric in SCENARIOS:
        scenario = (policy, batch, fabric)
        values = {}
        for method in METHODS:
            dispatch, combine = raw[f"{policy}_{batch}_{fabric}_{method}"][:2]
            value = p95(dispatch + combine).mean()
            np.testing.assert_allclose(
                value, summary.loc[(*scenario, method), "p95_us"], atol=1e-9, rtol=0
            )
            values[method] = value
        gain = 100 * (1 - values["ste_tail"] / values["ste_demand"])
        pair = pairs.loc[(*scenario, "ste_demand", "ste_tail")]
        np.testing.assert_allclose(gain, pair.improvement_pct, atol=1e-9, rtol=0)
        row = " ".join(f"{x:7.3f}" for x in values.values())
        print(
            f"{policy:7} {batch:3} {fabric:7} {row} {gain:7.2f}% "
            f"[{pair.lo_pct:.2f}, {pair.hi_pct:.2f}]%"
        )


def example(folder, raw):
    # Select the largest layer reduction, then the first window at Demand's p95.
    times = {m: raw[f"pinned_64_shared_{m}"][:2].sum(0) for m in ("ste_demand", "ste_tail")}
    demand = p95(times["ste_demand"])
    gains = 1 - p95(times["ste_tail"]) / demand
    layer = np.flatnonzero(gains >= gains.max() - 1e-10)[0]
    window = np.flatnonzero(times["ste_demand"][layer] == demand[layer])[0]
    batch, step = divmod(int(window), 64)
    requests = pd.read_csv(folder / "requests.csv").query("split == 'test' and batch64 == @batch")
    owners = pd.read_csv(folder / "placements.csv").query(
        "policy == 'pinned' and batch == 64 and fabric == 'shared' and layer == @layer"
    ).set_index("method")
    # A new model capture carries its own input data next to its results.
    trace_path = folder.resolve().parent / "data/trace.npz"
    with np.load(trace_path if trace_path.exists() else ROOT / "data/trace.npz") as trace:
        experts = trace["experts"][requests.request.to_numpy(), step, layer]
    src = np.repeat(requests.pinned.to_numpy(), 8)
    print(f"\nPinned, shared, B=64, L{layer}, batch {batch+1}, decode step {step+1}")
    print("Remote dispatch counts (rows = source ranks, columns = expert owners)")
    for method, time in times.items():
        dst = owners.loc[method, [f"E{i}" for i in range(64)]].to_numpy(int)[experts.ravel()]
        matrix = np.bincount(4 * src + dst, minlength=16).reshape(4, 4)
        np.fill_diagonal(matrix, 0)
        ab, ba = matrix[:2, 2:].sum(), matrix[2:, :2].sum()
        sends, peak = raw[f"pinned_64_shared_{method}"][3:5, layer, window]
        if matrix.sum() != sends or max(ab, ba, matrix.sum(0).max(), matrix.sum(1).max()) != peak:
            raise ValueError("The example's routing trace does not match the replay.")
        print(f"{method}: A->B {ab}, B->A {ba}, dispatch + combine {time[layer, window]:.5f} us")
        print(matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with np.load(args.folder / "windows.npz") as arrays:
        comparison(args.folder, arrays)
        example(args.folder, arrays)

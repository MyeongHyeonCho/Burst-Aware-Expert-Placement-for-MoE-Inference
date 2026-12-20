"""Replay fixed mappings. Save every layer, all seeds, a matched bootstrap and sensitivity controls."""

import argparse
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .design import ROOT, partition, pct, tail, trace, windows, SCENARIOS
from .network import replay, topology, traffic

KEY = ["policy", "batch", "fabric", "method"]
PAIRS = [
    ("ste_demand", "ste_tail"),
    ("ste_mean", "ste_tail"),
    ("load", "ste_tail"),
    ("rr", "ste_tail"),
    ("swap_tail", "ste_tail"),
    ("swap_demand", "swap_tail"),
    ("load", "ste_demand"),
    ("load", "cut"),
    ("ste_demand", "cut"),
]


def measurements(n, owner, topo, startup=2.0):
    paths, cap, names = topo
    counts = traffic(n, owner)
    dispatch, combine = replay(counts, topo, startup=startup)
    latency = dispatch + combine
    remote = counts.sum((1, 2))
    link = counts.reshape(len(n), 16) @ paths.reshape(16, -1)
    t = link * (4.096 / cap)
    # All evaluated topologies have symmetric directed paths/capacities.
    z = 2 * t.max(-1)
    penalty = latency - z - 2 * startup * (remote > 0)
    if penalty.min() < -1e-8 or not np.allclose(dispatch, combine):
        raise AssertionError("violated the link lower bound or reversal symmetry")
    penalty[abs(penalty) < 1e-8] = 0
    work = n.sum(1) @ np.eye(4, dtype=int)[owner]
    ratio = work.max(-1) / work.mean(-1)
    top = t.argmax(1)
    loads = link.max(-1)
    up = (t[:, 8:].max(-1) > t[:, :8].max(-1) + 1e-10) if len(cap) > 8 else np.zeros(len(n), bool)
    both = (
        np.isclose(t[:, 8:].max(-1), t[:, :8].max(-1)) if len(cap) > 8 else np.zeros(len(n), bool)
    )
    row = dict(
        mean_us=latency.mean(),
        p50_us=pct(latency, 50),
        p95_us=pct(latency),
        cvar_us=tail(latency),
        remote_bytes=int(remote.sum() * 8192),
        remote_pct=100 * remote.sum() / n.sum(),
        busiest_KiB=pct(loads) * 4,
        bottleneck_us=pct(z) / 2,
        up_strict_pct=100 * up.mean(),
        up_tie_pct=100 * both.mean(),
        cross_KiB=(4 * link[:, 8:].sum(-1).mean() if len(cap) > 8 else 0),
        max_work_p95=pct(work.max(-1)),
        imbalance_p95=pct(ratio),
        gap_us=penalty.mean(),
        gap_p95_us=pct(penalty),
        gap_pct=100 * np.mean(penalty > 1e-8),
        test_z_cvar=tail(z),
        test_z_p95=pct(z),
        busiest_name=names[np.bincount(top).argmax()],
    )
    return row, np.stack([dispatch, combine, z, remote, loads, ratio, up])


def bootstrap(latencies, B, q=95):
    """Resample entire matched request batches. Never resample individual steps or layers."""
    K = 256 // B
    if K == 4:
        draws = np.array(list(product(range(4), repeat=4)))
    else:
        draws = np.random.default_rng(732).integers(0, K, size=(2000, K))
    out = {}
    for method, lat in latencies.items():
        values = []
        by_batch = lat.reshape(16, K, 64)
        for start in range(0, len(draws), 64):
            group = draws[start : start + 64]
            samples = by_batch[:, group, :].reshape(16, len(group), -1)
            values.append(pct(samples, q).mean(0))
        out[method] = np.concatenate(values)
    return out


def median_comparisons(latencies, scenario):
    """Use the same paired batches as p95. A step sums layers before taking p50."""
    tail = "ste_tail"
    references = ("ste_demand", "ste_mean")
    times = {m: latencies[m] for m in (*references, tail)}
    draws = bootstrap(times, scenario["batch"], q=50)
    for ref in references:
        a, b = (pct(times[m], 50).mean() for m in (ref, tail))
        effect = 100 * (1 - draws[tail] / draws[ref])
        lo, hi = np.quantile(effect, [0.025, 0.975], method="inverted_cdf")
        yield dict(
            **scenario,
            reference=ref,
            alternative=tail,
            reference_layer_p50_mean_us=a,
            tail_layer_p50_mean_us=b,
            improvement_pct=100 * (1 - b / a),
            lo_pct=lo,
            hi_pct=hi,
            draws=len(effect),
            reference_step_p50_us=pct(times[ref].sum(0), 50),
            tail_step_p50_us=pct(times[tail].sum(0), 50),
        )


def evaluate(out):
    ids = trace()
    splits = json.loads((out / "split.json").read_text())
    assert splits == {s: r.tolist() for s, r in partition().items()}
    test = np.asarray(splits["test"])
    search = pd.read_csv(out / "search.csv", dtype={"owner": str})
    layers, summaries, intervals, runs, sensitivity, raw = [], [], [], [], [], {}
    owner_rows = {}
    medians = []
    for pol, B, fabric in SCENARIOS:
        print("replay", pol, B, fabric, flush=True)
        sc = dict(policy=pol, batch=B, fabric=fabric)
        t = search.query("policy==@pol and batch==@B and fabric==@fabric")
        topo = topology(fabric)
        ns = windows(ids, test, pol, B)
        latencies = {}
        for (method, seed), group in t.groupby(["method", "seed"]):
            key = dict(**sc, method=method, seed=seed)
            chosen = group.selected.all()
            assert list(group.layer) == list(range(16))
            owners = np.array([list(map(int, s)) for s in group.owner])
            scores, stats = [], []
            for layer, (n, owner) in enumerate(zip(ns, owners)):
                row, obs = measurements(n, owner, topo)
                scores.append(obs)
                stats.append(row)
                if chosen:
                    layers.append(dict(**key, layer=layer, **row))
            scores = np.stack(scores, axis=1)
            d, c = scores[:2]
            latency = d + c
            frame = pd.DataFrame(stats)
            macro = frame.mean(numeric_only=True).to_dict()
            macro["remote_bytes"] = int(frame.remote_bytes.sum())
            macro.update(
                step_p95_us=pct(latency.sum(0)),
                search_s=group.search_s.sum(),
                search_cpu_s=group.search_cpu_s.sum(),
                guard_fail=int((~group.feasible).sum()),
                val_p95=group.val_p95.mean(),
                cal_z_cvar=group.cal_z_cvar.mean(),
                cal_z_mean=group.cal_z_mean.mean(),
                guard_ratio_max=(group.guard_final / group.guard_ref).max(),
            )
            runs.append(dict(**key, selected=chosen, **macro))
            if not chosen:
                continue
            assert method not in latencies
            latencies[method] = latency
            raw[f"{pol}_{B}_{fabric}_{method}"] = scores
            owner_rows[pol, B, fabric, method] = owners
            summaries.append(
                dict(
                    **key,
                    search_all_cpu_s=t.loc[t.method == method, "search_cpu_s"].sum(),
                    search_all_s=t.loc[t.method == method, "search_s"].sum(),
                    **macro,
                )
            )
        medians.extend(median_comparisons(latencies, sc))
        draws = bootstrap(latencies, B)
        for ref, alt in PAIRS:
            if alt not in latencies:
                continue
            a, b = pct(latencies[ref]), pct(latencies[alt])
            diff = a - b
            effect = 100 * (1 - draws[alt] / draws[ref])
            lo, hi = np.quantile(effect, [0.025, 0.975], method="inverted_cdf")
            intervals.append(
                dict(
                    **sc,
                    reference=ref,
                    alternative=alt,
                    draws=len(effect),
                    improvement_pct=100 * (1 - b.mean() / a.mean()),
                    lo_pct=lo,
                    hi_pct=hi,
                    wins=(diff > 1e-8).sum(),
                    ties=(abs(diff) <= 1e-8).sum(),
                    losses=(diff < -1e-8).sum(),
                )
            )
        if fabric == "uniform":
            continue
        for src in [pol] if pol == "mixed" else ["pinned", "mixed", "reverse"]:
            ns = windows(ids, test, src, B)
            for method in ("rr", "load", "ste_demand", "ste_mean", "ste_tail", "cut"):
                owner = owner_rows[pol, B, fabric, method]
                m = np.stack([traffic(n, o) for n, o in zip(ns, owner)]).reshape(-1, 4, 4)
                for up in [6.25, 12.5, 25.0, 50.0] if src == pol else [12.5]:
                    top = topology("shared", uplink=up)
                    active = m.sum((1, 2)) > 0
                    d, c = replay(m, top, startup=0.0)
                    flow = m.reshape(-1, 16) @ top[0].reshape(16, -1) * (4.096 / top[1])
                    strict = flow[:, 8:].max(-1) > flow[:, :8].max(-1) + 1e-10
                    for startup in [0.0, 2.0, 10.0] if src == pol else [2.0]:
                        time = (d + c + 2 * startup * active).reshape(16, -1)
                        sensitivity.append(
                            dict(
                                **sc,
                                method=method,
                                test_policy=src,
                                uplink=up,
                                startup=startup,
                                p95_us=pct(time).mean(),
                                step_p95_us=pct(time.sum(0)),
                                mean_us=time.mean(),
                                up_strict_pct=100 * strict.mean(),
                            )
                        )
    for name, rows in [
        ("layers", layers),
        ("summary", summaries),
        ("paired", intervals),
        ("seeds", runs),
        ("sensitivity", sensitivity),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    pd.DataFrame(medians).to_csv(
        out / "p50_comparison.csv", index=False, float_format="%.8f", encoding="utf-8-sig"
    )
    np.savez_compressed(out / "windows.npz", **raw)
    print("finished", len(layers), "layers", len(intervals), "paired intervals", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results")
    evaluate(p.parse_args().out)

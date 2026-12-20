"""Exploratory follow-up after the source reversal stress test.

Train one mapping on a symmetric mixture of source directions. This is a
separate stress experiment and the original placements stay unchanged.
"""

from pathlib import Path
from time import process_time
import argparse
import numpy as np
import pandas as pd
from .design import ROOT, SEEDS, trace, partition, windows, pct
from .network import topology, traffic, replay
from .search import search, guard_value, load_only
from .evaluate import bootstrap


def latency(counts, owners, topo):
    pair = np.vstack([traffic(n, o) for n, o in zip(counts, owners)])
    d, c = replay(pair, topo)
    return (d + c).reshape(16, -1)


def run(out):
    ids, parts = trace(), partition()
    base = pd.read_csv(out / "placements.csv")
    saved, trials, details, safer = [], [], [], []
    topo = topology("shared")
    for B in (16, 64):
        cal = windows(ids, parts["cal"], "pinned", B)
        val = windows(ids, parts["val"], "pinned", B)
        aug = np.concatenate([cal, cal[:, :, [2, 3, 0, 1], :]], axis=1)
        assert np.array_equal(windows(ids, parts["cal"], "reverse", B), aug[:, cal.shape[1] :])
        configs = {}
        for seed in SEEDS:
            start = process_time()
            table = np.stack([search(n, topo, "tail", "ste", seed)[0] for n in aug])
            cpu = process_time() - start
            p = pct(latency(val, table, topo)).mean()
            r = pct(latency(val[:, :, [2, 3, 0, 1], :], table, topo)).mean()
            trials.append(dict(batch=B, seed=seed, val_pinned=p, val_reverse=r, search_cpu_s=cpu))
            configs[seed] = (round(max(p, r), 10), round(p + r, 10), seed, table)
        _, _, seed, mapping = min(configs.values(), key=lambda a: a[:3])
        for layer, (n, o) in enumerate(zip(cal, mapping)):
            limit = 1.10 * guard_value(n, load_only(n))
            assert guard_value(n, o) <= limit and np.all(np.bincount(o) == 16)
            saved.append(
                dict(
                    batch=B,
                    layer=layer,
                    seed=seed,
                    guard_limit=limit,
                    guard_final=guard_value(n, o),
                    **{f"E{i}": e for i, e in enumerate(o)},
                )
            )
        # A feasible version of the raw round-robin reference is also provided.
        for src in ("mixed", "pinned"):
            n = windows(ids, parts["test"], src, B)
            for fabric in ("uniform", "shared"):
                spec = base.query("policy==@src and batch==@B and fabric==@fabric")
                rr = spec.query("method=='rr'").sort_values("layer")
                load = spec.query("method=='load'").sort_values("layer").iloc[:, -64:].to_numpy()
                hybrid = np.where(
                    rr.feasible.to_numpy()[:, None], rr.iloc[:, -64:].to_numpy(), load
                )
                ensure = [
                    guard_value(x, o) <= 1.10 * guard_value(x, load_only(x))
                    for x, o in zip(cal, hybrid)
                ]
                assert all(ensure)
                lat = latency(n, hybrid, topology(fabric))
                safer.append(
                    dict(
                        policy=src,
                        batch=B,
                        fabric=fabric,
                        replaced=int((~rr.feasible).sum()),
                        p95_us=pct(lat).mean(),
                        mean_us=lat.mean(),
                        step_p95_us=pct(lat.sum(0)),
                    )
                )
        for src in ("pinned", "mixed", "reverse"):
            n = windows(ids, parts["test"], src, B)
            latencies = {"symmetric": latency(n, mapping, topo)}
            for method in ("load", "ste_tail"):
                rows = base.query(
                    "policy=='pinned' and batch==@B and fabric=='shared' and method==@method"
                )
                latencies[method] = latency(
                    n, rows.sort_values("layer").iloc[:, -64:].to_numpy(), topo
                )
            draws = bootstrap(latencies, B)
            for m, x in latencies.items():
                diff = 100 * (1 - draws[m] / draws["ste_tail"])
                lo, hi = np.quantile(diff, [0.025, 0.975], method="inverted_cdf")
                details.append(
                    dict(
                        batch=B,
                        method=m,
                        test_policy=src,
                        p95_us=pct(x).mean(),
                        p50_us=pct(x, 50).mean(),
                        mean_us=x.mean(),
                        step_p95_us=pct(x.sum(0)),
                        vs_tail_pct=100 * (1 - pct(x).mean() / pct(latencies["ste_tail"]).mean()),
                        lo_pct=lo,
                        hi_pct=hi,
                    )
                )
    for name, rows in [
        ("robust_placements", saved),
        ("robust_search", trials),
        ("shift", details),
        ("rr_guarded", safer),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    run(parser.parse_args().out)

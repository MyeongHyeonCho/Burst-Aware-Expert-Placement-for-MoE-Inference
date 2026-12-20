"""Within-request cyclic shifts preserve each token's top-8 and each request's average.
Only the alignment across requests changes. The held-out placement remains frozen."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .design import ROOT, partition, pct, trace, windows
from .network import traffic, topology, replay


def rotate(ids, offsets):
    return ids[np.arange(len(ids))[:, None], (np.arange(64) + offsets[:, None]) % 64]


def controls(out):
    ids = trace()
    test = partition()["test"]
    selected = pd.read_csv(out / "placements.csv")
    rows = []
    stats = []
    # Describe compute demand and domain separation without fitting on test.
    for part, requests in partition().items():
        for layer in range(16):
            x = ids[requests, :, layer]
            profiles = np.stack(
                [np.bincount(x[requests // 256 == d].ravel(), minlength=64) for d in (0, 1)]
            )
            profiles = profiles / profiles.sum(1)[:, None]
            stats.append(
                dict(
                    split=part,
                    layer=layer,
                    domain_tv=np.abs(profiles[0] - profiles[1]).sum() / 2,
                    most_common_expert_share=profiles.mean(0).max(),
                )
            )
    pd.DataFrame(stats).to_csv(out / "profiles.csv", index=False)
    for B in (16, 64):
        src = "mixed"
        fabric = "uniform"
        spec = selected.query("policy==@src and batch==@B and fabric==@fabric")
        owners = {
            m: spec.query("method==@m").sort_values("layer").iloc[:, -64:].to_numpy()
            for m in ["load", "ste_demand", "ste_tail"]
        }
        topo = topology(fabric)
        rng = np.random.default_rng(2718)
        baseline = windows(ids, test, src, B)
        for i in range(33):
            ns = (
                baseline
                if i == 0
                else windows(rotate(ids, rng.integers(64, size=len(ids))), test, src, B)
            )
            assert np.array_equal(ns.sum(1), baseline.sum(1))
            for method, mapping in owners.items():
                m = np.vstack([traffic(n, o) for n, o in zip(ns, mapping)])
                a, b = replay(m, topo)
                y = (a + b).reshape(16, -1)
                rows.append(
                    dict(
                        policy=src,
                        batch=B,
                        fabric=fabric,
                        method=method,
                        rotation=i,
                        p95_us=pct(y).mean(),
                        step_p95_us=pct(y.sum(0)),
                        remote_bytes=int(m.sum() * 8192),
                    )
                )
    df = pd.DataFrame(rows)
    assert (df.groupby(["method", "batch"]).remote_bytes.nunique() == 1).all()
    df.to_csv(out / "alignment.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    controls(parser.parse_args().out)

"""Independent consistency checks for published traces, placements and replay.

Run with Python, NumPy and pandas only. Does not import the optimizer, traffic
builder or C++ simulator. Each request's eight expert IDs are looked up in the
published placement directly. All replay phases are recomputed with a NumPy
reference model, including initialization and bandwidth reallocation.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["policy", "batch", "fabric", "method"]
ID = KEY + ["seed", "layer"]
REMOTE = ~np.eye(4, dtype=bool)
BITS = 2 ** np.arange(12)
NAMES = np.array([f"{port}{i}" for port in ("tx", "rx") for i in range(4)] + ["up01_23", "up23_01"])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(x, y, label):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-11, equal_nan=False, err_msg=label)


def pct(x, p=95):
    """One-based rank ceil(N*p/100), sorting each row in full."""
    return np.sort(x, axis=-1)[..., (x.shape[-1] * p + 99) // 100 - 1]


def cvar(x):
    # Fractional weight on the boundary sample when 5% is not an integer.
    mass = x.shape[-1] / 20
    w = np.clip(mass - np.arange(x.shape[-1]), 0, 1)
    return np.sum(np.sort(x, axis=-1)[..., ::-1] * w, axis=-1) / mass


def load_reference(calibration):
    result = []
    for ids in calibration.transpose(2, 0, 1, 3):
        counts = np.bincount(ids.ravel(), minlength=64)
        work, slots = [0] * 4, [0] * 4
        owner = np.zeros(64, dtype=int)
        for expert in sorted(range(64), key=lambda e: (-counts[e], e)):
            rank = min((r for r in range(4) if slots[r] < 16), key=lambda r: (work[r], r))
            owner[expert] = rank
            slots[rank] += 1
            work[rank] += counts[expert]
        result.append(owner)
    return np.array(result)


def messages(ids, src, owners, batch):
    """Count all source/destination pairs before removing the local diagonal."""
    n = len(ids) // batch
    # [layer, batch id, step, request within batch, top-k index]
    experts = ids.reshape(n, batch, 64, 16, 8).transpose(3, 0, 2, 1, 4)
    dst = owners[np.arange(16)[:, None, None, None, None], experts]
    windows = np.arange(16 * n * 64).reshape(16, n, 64, 1, 1)
    bins = 16 * windows + 4 * src.reshape(1, n, 1, batch, 1) + dst
    m = np.bincount(bins.ravel(), minlength=16 * 16 * n * 64).reshape(16, -1, 4, 4)
    check((m.sum(-1) == batch * 2).all(), "source lost assignments")
    work = m.sum(axis=2).max(-1)
    local = np.trace(m, axis1=-2, axis2=-1)
    m[..., np.arange(4), np.arange(4)] = 0
    remote = m.sum(axis=(-2, -1))
    check((remote + local == batch * 8).all(), "local + remote != 8 * batch")
    return m, work, remote


@lru_cache(maxsize=2)
def fair_rates(shared):
    """Independent water filling in units of a 25 GB/s edge link.

    Freeze flows at their absolute fair rate on the most oversubscribed link.
    Deduct those rates from the capacities of the remaining links.
    """
    pairs = list(zip(*np.where(REMOTE)))
    paths = np.zeros((12, 10), dtype=int)
    for i, (s, d) in enumerate(pairs):
        paths[i, [s, d + 4]] = 1
        if shared and (s < 2) != (d < 2):
            paths[i, 8 + s // 2] = 1
    free = (np.arange(4096)[:, None] & BITS) != 0
    rates = np.zeros(free.shape)
    while free.any():
        remaining = np.array([1.0] * 8 + [0.5] * 2) - rates @ paths
        clients = free @ paths
        limit = np.divide(
            remaining, clients, where=clients != 0, out=np.full_like(remaining, np.inf)
        )
        fair = limit.min(axis=1)
        frozen = free & (((limit == fair[:, None]) @ paths.T) > 0)
        i, j = np.nonzero(frozen)
        rates[i, j] = fair[i]
        free[frozen] = False
    return rates


def phase(m, shared):
    # All links have identical reverse capacity, hence transpose symmetry.
    left = m[..., REMOTE].astype(float)
    elapsed = 2.0 * left.any(-1)
    table = fair_rates(shared)
    for _ in range(12):
        masks = (left > 0) @ BITS
        if not masks.any():
            break
        rates = table[masks]
        finish = np.divide(left, rates, where=rates > 0, out=np.full_like(left, np.inf))
        dt = np.where(masks, finish.min(-1), 0.0)
        elapsed += dt * (4096 / 25000)
        left -= rates * dt[..., None]
        left[left < 1e-10] = 0.0
    check(not left.any(), "unfinished flows")
    return elapsed


def links(m, shared):
    # Compute the two directions of the bisection explicitly, in assignment units.
    loads = np.concatenate([m.sum(-1), m.sum(-2)], axis=-1)
    crossing = np.stack([m[..., :2, 2:].sum((-1, -2)), m[..., 2:, :2].sum((-1, -2))], -1)
    if not shared:
        crossing.fill(0)
    raw = np.concatenate([loads, crossing], -1)
    pressure = np.concatenate([loads, 2 * crossing], -1)
    return raw, pressure, pressure.max(-1) * (8192 / 25000)


def observed(m, work, remote, batch, shared, raw):
    """Reconstruct observations, then check every metric from the raw archive."""
    count, pressure, z = links(m, shared)
    cross = pressure[..., 8:].max(-1)
    edge = pressure[..., :8].max(-1)
    expected = phase(m, shared)
    same(
        raw,
        np.stack([expected, expected, z, remote, count.max(-1), work / (2 * batch), cross > edge]),
        "raw observations",
    )
    d, c, proxy, sends, loads, ratio, strict = raw
    latency = d + c
    gap = latency - proxy - 4 * (sends > 0)
    check(gap.min() >= -1e-8, "proxy lower bound violated")
    gap[abs(gap) < 1e-8] = 0
    names = [NAMES[np.bincount(row).argmax()] for row in pressure.argmax(-1)]
    values = dict(
        mean_us=latency.mean(-1),
        p50_us=pct(latency, 50),
        p95_us=pct(latency),
        cvar_us=cvar(latency),
        remote_bytes=sends.sum(-1) * 8192,
        remote_pct=sends.mean(-1) * 100 / (8 * batch),
        busiest_KiB=4 * pct(loads),
        bottleneck_us=pct(proxy) / 2,
        up_strict_pct=strict.mean(-1) * 100,
        up_tie_pct=(cross == edge).mean(-1) * 100 if shared else np.zeros(16),
        cross_KiB=count[..., 8:].sum(-1).mean(-1) * 4,
        max_work_p95=pct(work),
        imbalance_p95=pct(ratio),
        gap_us=gap.mean(-1),
        gap_p95_us=pct(gap),
        gap_pct=(gap > 1e-8).mean(-1) * 100,
        test_z_cvar=cvar(proxy),
        test_z_p95=pct(proxy),
    )
    return values, names, pct(latency.sum(0)), float(np.abs(expected - d).max())


def inputs(out):
    info = json.loads((ROOT / "data/collector.json").read_text())
    path = ROOT / "data/trace.npz"
    prompts = ROOT / "data/prompts.jsonl"
    for file, field in ((path, "trace_sha256"), (prompts, "prompt_sha256")):
        check(sha256(file.read_bytes()).hexdigest() == info[field], f"bad {field}")
    ids = np.load(path)["experts"]
    check(
        ids.shape == (512, 64, 16, 8)
        and ids.dtype == np.uint8
        and ids.max() < 64
        and np.all(np.diff(np.sort(ids, axis=-1)) > 0),
        "invalid top-8 trace",
    )
    rows = [json.loads(s) for s in prompts.read_text().splitlines()]
    check(len({tuple(r["tokens"]) for r in rows}) == 512, "duplicate prompts")
    req = pd.read_csv(out / "requests.csv")
    split = json.loads((out / "split.json").read_text())
    check(sorted(req.request) == list(range(512)), "duplicated or missing request ID")
    traces, sources = {}, {}
    for name, size in (("cal", 192), ("val", 64), ("test", 256)):
        frame = req.loc[req.split == name]
        check(len(frame) == size and frame.request.tolist() == split[name], "inconsistent split")
        check(
            [rows[i]["domain"] for i in frame.request] == ["math", "code"] * (size // 2),
            "domain distribution",
        )
        idx = np.arange(size)
        for batch in (16, 64):
            same(frame[f"batch{batch}"], idx // batch, "batch membership")
        same(frame.mixed, (idx // 2) % 4, "mixed sources")
        same(frame.pinned, (idx % 2) * 2 + (idx // 2) % 2, "pinned sources")
        traces[name] = ids[frame.request]
        sources[name] = frame
    return traces, sources


def audit(out):
    traces, sources = inputs(out)
    reference = load_reference(traces["cal"])
    place = pd.read_csv(out / "placements.csv").sort_values(ID)
    layers = pd.read_csv(out / "layers.csv").sort_values(ID)
    summary = pd.read_csv(out / "summary.csv").set_index(KEY, verify_integrity=True)
    search = pd.read_csv(out / "search.csv", dtype={"owner": str}).sort_values(ID)
    selected = search[search.selected]
    for frame in (layers, selected):
        pd.testing.assert_frame_equal(
            place[ID].reset_index(drop=True), frame[ID].reset_index(drop=True)
        )
    scenarios = list(product(("mixed", "pinned"), (16, 64), ("uniform", "shared")))
    methods = [
        "rr",
        "load",
        "ste_demand",
        "ste_mean",
        "ste_tail",
        "swap_demand",
        "swap_mean",
        "swap_tail",
        "cut",
    ]
    keys = {
        s + (method,)
        for s in scenarios
        for method in methods
        if s[-1] == "shared" or method != "cut"
    }
    raw = np.load(out / "windows.npz")
    check(set(summary.index) == keys == set(place.groupby(KEY).groups), "missing scenarios")
    check(set(raw.files) == {"_".join(map(str, k)) for k in keys}, "missing raw observations")
    layer_groups = layers.groupby(KEY)
    search_groups = search.groupby(KEY)
    max_error, violations, wins = 0.0, 0, 0
    for key, group in place.groupby(KEY):
        policy, batch, fabric, method = key
        shared = fabric == "shared"
        label = "_".join(map(str, key))
        trials = search_groups.get_group(key)
        chosen = trials[trials.selected]
        row = summary.loc[key]
        check(
            group.layer.tolist() == list(range(16)) and (group.seed == row.seed).all(),
            f"{label} missing layers or mismatched seed",
        )
        best = min(
            (round(g.val_p95.mean(), 10), round(g.val_mean.mean(), 10), seed)
            for seed, g in trials.groupby("seed")
        )
        check(best[-1] == row.seed, f"{label} seed selection")
        owners = group[[f"E{i}" for i in range(64)]].to_numpy()
        check(
            owners.dtype.kind in "iu" and (np.sort(owners) == np.repeat(np.arange(4), 16)).all(),
            f"{label} owner slots",
        )
        same(owners, np.array([list(map(int, s)) for s in chosen.owner]), f"{label} ownership")
        if method == "load":
            same(owners, reference, "load-only")
        if method == "rr":
            same(owners, np.tile(np.arange(64) % 4, (16, 1)), "round-robin")

        def matrices(split, mapping=owners):
            return messages(traces[split], sources[split][policy].to_numpy(), mapping, batch)

        cal, work, _ = matrices("cal")
        guard = pct(work)
        base = pct(matrices("cal", reference)[1])
        feasible = 10 * guard <= 11 * base
        if method != "rr":
            check(feasible.all(), f"{label} compute-load guard")
        violations += int((~feasible).sum())
        same(group.feasible, feasible, "placement feasibility")
        cal_z = links(cal, shared)[2]
        val = 2 * phase(matrices("val")[0], shared)
        for col, expected in dict(
            guard_final=guard,
            guard_limit=1.1 * base,
            guard_ref=base,
            feasible=feasible,
            cal_z_mean=cal_z.mean(-1),
            cal_z_p95=pct(cal_z),
            cal_z_cvar=cvar(cal_z),
            val_mean=val.mean(-1),
            val_p95=pct(val),
        ).items():
            same(chosen[col], expected, f"{label} {col}")

        m, work, sends = matrices("test")
        wins += sends.size
        values, names, step, err = observed(m, work, sends, batch, shared, raw[label])
        max_error = max(max_error, err)
        layer = layer_groups.get_group(key)
        check(names == layer.busiest_name.tolist(), f"{label} busiest link")
        for col, vector in values.items():
            same(layer[col], vector, f"{label} layer {col}")
        macro = {k: (v.sum() if k == "remote_bytes" else v.mean()) for k, v in values.items()}
        macro.update(
            step_p95_us=step,
            search_s=chosen.search_s.sum(),
            search_cpu_s=chosen.search_cpu_s.sum(),
            search_all_s=trials.search_s.sum(),
            search_all_cpu_s=trials.search_cpu_s.sum(),
            guard_fail=(~feasible).sum(),
            val_p95=pct(val).mean(),
            cal_z_cvar=cvar(cal_z).mean(),
            cal_z_mean=cal_z.mean(),
            guard_ratio_max=(guard / base).max(),
        )
        for col, value in macro.items():
            same(row[col], value, f"{label} summary {col}")

    return dict(
        status="pass",
        trace_assignments=sum(a.size for a in traces.values()),
        split_requests={s: len(a) for s, a in traces.items()},
        scenarios=len(scenarios),
        selected_mappings=len(keys),
        layer_placements=len(place),
        test_layer_windows=wins,
        guard_failures_except_rr=0,
        rr_guard_failures=violations,
        max_abs_dispatch_error_us=max_error,
        checks=[
            "prompt and trace hashes",
            "disjoint request splits and fixed source ranks",
            "validation seed selection from recorded candidate scores",
            "16 slots per rank",
            "independent load-only baseline and calibration guard",
            "top-8 assignment balance",
            "local exclusion and bidirectional bytes",
            "independent max-min flow replay",
            "all 7 window channels",
            "layer and summary metrics including nearest-rank p95",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    output = parser.parse_args().out
    result = audit(output)
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

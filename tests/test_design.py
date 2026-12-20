"""Independent checks of request design, cut baseline, and seed selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from moe import fit
from moe.evaluate import median_comparisons
from moe.design import ROOT, cut, partition, pct, sources, tail, windows
from moe.network import topology
from moe.search import guard_value, load_only


def test_request_level_splits():
    rows = [json.loads(line) for line in (ROOT / "data/prompts.jsonl").read_text().splitlines()]
    splits = partition()
    assert {k: len(v) for k, v in splits.items()} == {"cal": 192, "val": 64, "test": 256}
    ids = np.concatenate(list(splits.values()))
    np.testing.assert_array_equal(np.sort(ids), np.arange(512))
    assert len({rows[i]["source_id"] for i in ids}) == 512
    assert len({tuple(rows[i]["tokens"]) for i in ids}) == 512
    for name, requests in splits.items():
        np.testing.assert_array_equal(requests, partition()[name])
        assert [rows[i]["domain"] for i in requests] == ["math", "code"] * (len(requests) // 2)


@pytest.mark.parametrize("policy", ["mixed", "pinned", "reverse"])
def test_fixed_source_membership(policy):
    for requests in partition().values():
        fixed = sources(len(requests), policy)
        for batch in (16, 64):
            by_batch = np.tile(sources(batch, policy), len(requests) // batch)
            np.testing.assert_array_equal(fixed, by_batch)
            for rank in range(4):
                selected = (by_batch == rank).reshape(-1, batch)
                assert (selected.sum(axis=1) == batch // 4).all()
                math = (requests < 256).reshape(-1, batch)
                expected = {
                    "mixed": batch // 8,
                    "pinned": (rank < 2) * (batch // 4),
                    "reverse": (rank >= 2) * (batch // 4),
                }[policy]
                assert ((selected & math).sum(axis=1) == expected).all()


@pytest.mark.parametrize("batch,policy", [(16, "mixed"), (64, "pinned")])
def test_counts_preserve_all_axes(batch, policy):
    # Make every request, layer and step distinguishable. Use a nontrivial
    # permutation and accumulate assignments directly with independent loops.
    rng = np.random.default_rng(42)
    base = rng.integers(0, 64, size=(80, 64, 16, 1), dtype=np.uint8)
    ids = (base + np.arange(8, dtype=np.uint8)) % 64
    requests = rng.permutation(80)[:64]
    counts = windows(ids, requests, policy, batch)
    assert counts.shape == (16, 64 * (64 // batch), 4, 64)
    expected = np.zeros_like(counts)
    for pos, req in enumerate(requests):
        group, offset = divmod(pos, batch)
        rank = (offset // 2) % 4 if policy == "mixed" else (offset % 2) * 2 + (offset // 2) % 2
        for layer in range(16):
            target = expected[layer, group * 64 : (group + 1) * 64, rank]
            np.add.at(target, (np.arange(64)[:, None], ids[req, :, layer]), 1)
    np.testing.assert_array_equal(counts, expected)
    assert (counts.sum(axis=(2, 3)) == 8 * batch).all()


def test_discrete_statistics():
    x = np.array([10] * 90 + [20] * 5 + [30, 40, 50, 60, 70])
    assert pct(x) == 20 and tail(x) == 50 and pct(x, 50) == 10
    y = np.arange(1, 26)
    np.testing.assert_array_equal(pct(np.stack([y, -y]), 95), [24, -2])
    np.testing.assert_allclose(tail(np.stack([y, -y])), [24.8, -1.2])
    assert tail(np.array([1, 2, 2])) == 2
    assert pct(np.arange(64)) == 60


def _cut_cost(n, owner):
    # Count crossings directly. Compare with an independent assignment solver
    # using 32 slots for each side, ignoring the compute guard.
    demand = n.sum(axis=0)
    cost = np.stack([demand[2:].sum(axis=0), demand[:2].sum(axis=0)], axis=1)
    matrix = np.repeat(cost, 32, axis=1)
    optimum = matrix[linear_sum_assignment(matrix)].sum()
    observed = cost[np.arange(64), owner // 2].sum()
    return observed, optimum


def test_cut_finds_exact_optimum_when_feasible():
    n = np.ones((20, 4, 64), dtype=np.int16)
    n[:, :2, 1::2] += 2
    n[:, 2:, ::2] += 2
    owner, audit = cut(n)
    assert np.all(np.bincount(owner) == 16)
    actual, optimum = _cut_cost(n, owner)
    assert actual == optimum == 20 * 64 * 2
    assert audit["cut_back"] == audit["cut_regret"] == 0
    assert not audit["cut_fallback"]


def test_cut_repairs_guard_and_reports_crossing_regret():
    # At B=64 each source issues 128 assignments. Group A prefers all
    # high-demand experts. The unconstrained optimum overloads its two ranks.
    n = np.zeros((20, 4, 64), dtype=np.int16)
    n[:, :2, :32] = 4
    n[:, 2:, :] = 2
    owner, audit = cut(n)
    assert np.all(np.bincount(owner) == 16)
    assert guard_value(n, load_only(n)) == 128
    assert guard_value(n, owner) <= 1.10 * 128
    # 13 exchanges leave at least 10 hot experts on one rank (144 > 140.8).
    # At 14 exchanges, 9 hot and 7 cold experts give a feasible 136.
    assert audit["cut_back"] == 14 and not audit["cut_fallback"]
    actual, optimum = _cut_cost(n, owner)
    assert actual - optimum == audit["cut_regret"] == 14 * 8 * 20


def test_controller_matches_budgets(monkeypatch):
    calls = []

    def record(n, topo, objective, mode, seed, steps, swaps):
        calls.append((mode, objective, seed, (steps if mode == "ste" else 0) + swaps))

    monkeypatch.setattr(fit, "search", record)
    for method in fit.METHODS:
        if "_" in method:
            fit.candidate(None, topology("shared"), method, 17)
    assert sorted(calls) == [
        (mode, obj, 17, 320) for mode in ("ste", "swap") for obj in ("demand", "mean", "tail")
    ]


@pytest.mark.parametrize("rule,winning_seed", [("p95", 43), ("mean", 29), ("seed", 17)])
def test_whole_model_selection(monkeypatch, rule, winning_seed):
    # Exercise the real fit loop with a stubbed search and controlled replay.
    # Seed 43 loses one layer but wins the mean of layer p95s in case one.
    splits = partition()
    seeds = list(reversed(fit.SEEDS))
    monkeypatch.setattr(fit, "SEEDS", seeds)
    monkeypatch.setattr(fit, "SCENARIOS", [("mixed", 16, "uniform")])
    monkeypatch.setattr(fit, "METHODS", ["ste_tail"])

    def fake_windows(ids, requests, policy, batch):
        assert requests is splits["cal"] or requests is splits["val"]
        n = np.ones((16, 20, 4, 64), dtype=np.int16)
        if requests is splits["val"]:
            n[:, 0, 0, 0] = np.arange(16)
        return n

    def fake_candidate(n, topo, method, seed):
        assert np.all(n == 1)
        return (np.arange(64) + seeds.index(seed)) % 4, {}

    def fake_replay(pair, topo):
        layer, seed = pair
        values = np.full(20, 10.0)
        if rule == "p95" and seed == 43:
            values[:] = 15 if layer == 0 else 8
        if rule == "p95" and seed == 17:
            values[:18] = 1  # best mean, worse p95
        if rule == "mean" and seed in (29, 43):
            values[:18] = 5
            if seed == 29:
                values[-2:] += 1e-12  # numerical tie to 10 decimal places
        return values, np.zeros_like(values)

    monkeypatch.setattr(fit, "windows", fake_windows)
    monkeypatch.setattr(fit, "candidate", fake_candidate)
    monkeypatch.setattr(fit, "traffic", lambda v, owner: (v[0, 0, 0], seeds[owner[0]]))
    monkeypatch.setattr(fit, "replay", fake_replay)
    with TemporaryDirectory(dir=ROOT) as td:
        out = Path(td)
        fit.fit(None, splits, out)
        placements = pd.read_csv(out / "placements.csv")
        logs = pd.read_csv(out / "search.csv")
        assert len(placements) == 16 and len(logs) == 48
        assert (placements.seed == winning_seed).all()
        assert (logs.selected == (logs.seed == winning_seed)).all()
        assert (placements.E0 == seeds.index(winning_seed)).all()


def test_medians_use_matched_batches_and_distinguish_step_from_layer():
    # Every step contains eight fast layers and eight slow ones, alternating by step.
    odd = np.indices((16, 256)).sum(axis=0) % 2
    x = 1.0 + 2 * odd
    times = {"ste_demand": x, "ste_mean": 2 * x, "ste_tail": x / 2}
    demand, trace_row = median_comparisons(times, {"batch": 64})
    assert demand["reference_layer_p50_mean_us"] == 1.0
    assert demand["reference_step_p50_us"] == 32.0
    assert demand["tail_step_p50_us"] == 16.0
    assert demand["draws"] == 256
    assert demand["lo_pct"] == demand["hi_pct"] == demand["improvement_pct"] == 50
    assert trace_row["improvement_pct"] == 75


@pytest.mark.skipif(not (ROOT / "data/trace.npz").exists(), reason="full trace not collected")
def test_official_trace_consistency():
    from hashlib import sha256
    from moe.design import trace

    ids = trace()
    info = json.loads((ROOT / "data/collector.json").read_text())
    assert info["prompt_sha256"] == sha256((ROOT / "data/prompts.jsonl").read_bytes()).hexdigest()
    assert info["trace_sha256"] == sha256((ROOT / "data/trace.npz").read_bytes()).hexdigest()
    requests = partition()["val"]
    # The two scales group the same fixed sources and requests. Summing four
    # 16-request windows at each step gives exactly one 64-request window.
    for policy in ("mixed", "pinned"):
        small = windows(ids, requests, policy, 16).reshape(16, 4, 64, 4, 64)
        large = windows(ids, requests, policy, 64)
        np.testing.assert_array_equal(small.sum(axis=1), large)
        for rank in range(4):
            expect = np.bincount(ids[requests[sources(64, policy) == rank]].ravel(), minlength=64)
            np.testing.assert_array_equal(large[:, :, rank, :].sum(axis=(0, 1)), expect)

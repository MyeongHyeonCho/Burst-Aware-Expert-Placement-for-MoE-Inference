import json

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from moe.network import topology
from moe.search import _Proxy, _weights, guard_value, load_only, proxy, search


def test_cvar_boundary_and_ties():
    example = np.array([10] * 90 + [20] * 5 + [30, 40, 50, 60, 70])
    assert example @ _weights(example, "tail") == pytest.approx(50.0)
    # 25 windows: full weight to the maximum, 0.25 split between two runners-up.
    tied = np.array([0] * 22 + [4, 4, 9])
    np.testing.assert_allclose(_weights(tied, "tail")[-3:], [0.1, 0.1, 0.8])
    np.testing.assert_allclose(_weights(np.array([1, 2, 2]), "tail"), [0, 0.5, 0.5])


def test_guide_two_ranks():
    # 1 us per assignment. Both sources have identical requests.
    paths = np.zeros((2, 2, 2))
    paths[0, 1, 0] = paths[1, 0, 1] = 1
    topo = paths, np.full(2, 4.096), ["01", "10"]
    pattern = [[6, 6, 0, 0], [2, 2, 8, 0], [2, 2, 0, 8]]
    n = np.repeat(pattern, [50, 75, 75], axis=0)
    n = np.stack([n, n], axis=1)
    for owner, median, tail in (([0, 0, 1, 1], 8, 12), ([0, 1, 0, 1], 10, 10)):
        z = proxy(n, owner, topo)
        assert np.median(z) == 2 * median
        for objective, expected in [("demand", 6), ("mean", 9), ("tail", tail)]:
            p = _Proxy(n, topo, objective)
            assert p.cost(p.counts(np.eye(2)[owner])) == pytest.approx(2 * expected)


def test_guard_local_compute_and_nearest_rank():
    counts = np.zeros((20, 4, 64), dtype=np.uint8)
    counts[:, 0, 0] = np.arange(1, 21)
    owner = np.arange(64) % 4
    assert guard_value(counts, owner) == 19
    assert guard_value(counts[:19], owner) == 19
    assert not proxy(counts, owner, topology("shared")).any()
    assert np.all(np.bincount(load_only(counts)) == 16)


def test_combine_reverses_routes():
    topo = topology("shared")
    topo[1][-1] = 6.25
    counts = np.zeros((1, 4, 4), dtype=np.uint8)
    counts[0, 0, 2] = 5
    expected = 5 * 4096 * (1 / 12.5 + 1 / 6.25) / 1000
    assert proxy(counts, np.arange(4), topo)[0] == pytest.approx(expected)


@pytest.mark.parametrize("objective", ["demand", "mean", "tail"])
def test_ste_backward(objective):
    # Differentiate the soft surrogate at fixed hard traffic and fixed hard
    # tail weights. This checks the intended STE, not a discrete derivative.
    rng = np.random.default_rng(42)
    n = rng.integers(0, 8, size=(33, 4, 8))
    p = _Proxy(n, topology("shared"), objective)
    scores, direction = rng.normal(size=(2, 8, 4))
    hard = np.eye(4)[load_only(n)]
    counts = p.counts(hard)
    z = p.link_times(counts).max(axis=-1).sum(axis=-1)
    weights = _weights(z, objective)
    tau = p.temperature

    def surrogate(delta):
        change = softmax(scores + delta * direction, axis=1) - softmax(scores, axis=1)
        change -= change.mean(axis=0)
        times = p.link_times(p.counts(hard + change))
        return weights @ (tau * logsumexp(times / tau, axis=-1)).sum(axis=1)

    epsilon = 1e-5
    finite_diff = (surrogate(epsilon) - surrogate(-epsilon)) / (2 * epsilon)
    analytic = (p.backward(counts, scores) * direction).sum()
    assert analytic == pytest.approx(finite_diff, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("mode", ["ste", "swap"])
@pytest.mark.parametrize("objective", ["demand", "mean", "tail"])
def test_search(mode, objective):
    rng = np.random.default_rng(123)
    n = rng.multinomial(32, np.ones(64) / 64, size=(125, 4))
    topo = topology("shared")
    args = n, topo, objective, mode, 42
    owner, audit = search(*args, steps=16, swaps=40)
    repeat, again = search(*args, steps=16, swaps=40)
    np.testing.assert_equal(repeat, owner)
    assert audit == again
    json.dumps(audit)
    assert np.all(np.bincount(owner, minlength=4) == 16)
    assert guard_value(n, owner) <= 1.1 * guard_value(n, load_only(n))
    assert audit["final_us"] <= audit["post_ste_us"] <= audit["initial_us"]
    assert audit["ste_steps"] == (16 if mode == "ste" else 0)
    assert audit["swap_steps"] == 40
    if mode == "ste":
        assert audit["ste_unique"] > 1


def test_tail_finds_a_feasible_improvement_without_swaps():
    # Equal average expert loads, with bursts of four experts per source.
    n = np.zeros((20, 4, 16), dtype=int)
    for source in range(4):
        n[:, source, 4 * source : 4 * (source + 1)] = 1
    owner, audit = search(n, topology("shared"), "tail", "ste", 123, swaps=0)
    assert audit["final_us"] < audit["initial_us"]
    assert audit["ste_accepted"] > 0
    assert guard_value(n, owner) == 4


def test_guard_rejects_overloaded_steps_and_swaps():
    rng = np.random.default_rng(2607)
    n = rng.multinomial(128, rng.dirichlet(np.full(64, 0.2)), size=(64, 4))
    owner, audit = search(n, topology("uniform"), "tail", "ste", 123)
    assert audit["ste_rejected"] > 0
    assert audit["swap_rejected"] > 0
    assert guard_value(n, owner) <= audit["guard_limit"]


def test_invalid_inputs():
    n = np.ones((2, 4, 8))
    with pytest.raises(ValueError):
        search(n[:, :, :7], topology("uniform"), "tail", "ste", 123)
    n[0, 0, 0] = -1
    with pytest.raises(ValueError):
        search(n, topology("uniform"), "tail", "ste", 123)

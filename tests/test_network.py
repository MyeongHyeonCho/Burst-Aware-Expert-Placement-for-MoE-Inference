"""Guide examples and independent invariants for the four-rank max-min model."""

import numpy as np
import pytest

from moe.network import _rate_table, replay, topology, traffic


def test_paths_are_directed():
    paths, cap, names = topology("shared", edge=25, uplink=12.5)
    assert paths.shape == (4, 4, 10)
    assert names[-2:] == ["up01_23", "up23_01"]
    np.testing.assert_array_equal(cap, [25] * 8 + [12.5, 12.5])
    assert not paths[0, 0].any()
    assert np.flatnonzero(paths[1, 0]).tolist() == [1, 4]
    assert np.flatnonzero(paths[0, 2]).tolist() == [0, 6, 8]
    assert np.flatnonzero(paths[2, 0]).tolist() == [2, 4, 9]


def test_top8_accounting():
    # 16 tokens, four per source. All select eight experts, two on each rank.
    n = np.zeros((1, 4, 64), dtype=np.uint8)
    n[:, :, :8] = 4
    m = traffic(n, np.arange(64) % 4)
    assert n.sum() * 4096 == 512 * 1024
    assert m.sum() == 96
    assert (m == 8 * (1 - np.eye(4))).all()
    d, c = replay(m, topology("uniform"))
    expected = 2 + 24 * 4096 / 25000
    np.testing.assert_allclose(d + c, 2 * expected)
    n.fill(0)
    n[0, 0, :8] = 4
    m = traffic(n, np.arange(64) // 16)
    np.testing.assert_array_equal(replay(m, topology("shared")), np.zeros((2, 1)))


def test_guide_page6_two_flows():
    # Two decimal MB over independent 1 GB/s links vs one shared direction.
    m = np.zeros((1, 4, 4))
    m[0, 0, 2] = m[0, 1, 3] = 1
    for fabric, time in (("uniform", 1000), ("shared", 2000)):
        result = replay(m, topology(fabric, 1, 1), startup=0, payload=10**6)
        np.testing.assert_allclose(result, time)
    # One finishes sooner. Redistribute its 0.5 GB/s share to the remaining flow.
    m[0, 1, 3] = 3
    np.testing.assert_allclose(replay(m, topology("shared", 1, 1), 2, 10**6), 4002)


def test_guide_pages9_10_identical_means_different_p95():
    n = np.zeros((200, 4, 4), dtype=int)
    n[:50, :2] = [6, 6, 0, 0]
    n[50:125, :2] = [2, 2, 8, 0]
    n[125:, :2] = [2, 2, 0, 8]
    for owner, expected in [([0, 0, 1, 1], [8, 12]), ([0, 1, 0, 1], [10, 10])]:
        m = traffic(n, owner)
        assert np.all(m.sum(axis=(1, 2)) == 12)
        assert m.mean(axis=0).max() == 6
        d, c = replay(m, topology("uniform", 1), startup=0, payload=1000)
        np.testing.assert_allclose(d, c)
        np.testing.assert_allclose(d.mean(), 9)
        np.testing.assert_allclose(
            np.percentile(d + c, [50, 95], method="inverted_cdf"), np.multiply(expected, 2)
        )


def test_max_min_fills_residual_capacity():
    # tx0 limits three flows to 1/3 each. The 2->1 flow can use 2/3 of rx1.
    # A one-pass min(capacity / degree) rule would give only 1/2, taking 3.5.
    m = np.zeros((1, 4, 4))
    m[0, 0, 1:] = 1
    m[0, 2, 1] = 2
    np.testing.assert_allclose(replay(m, topology("uniform", 1), 0, 1000), 3)


def test_replay_can_exceed_busiest_link_bound():
    # Rank 0 and rank 2 each have three flows. rx1 initially uses just 2/3.
    # After 3 us the two large transfers have 2 units each left, taking 4 us.
    m = np.zeros((1, 4, 4))
    m[0, 0] = [0, 3, 1, 1]
    m[0, 2] = [1, 3, 0, 1]
    topo = topology("uniform", 1)
    assert np.einsum("wij,ijl->wl", m, topo[0]).max() == 6
    np.testing.assert_allclose(replay(m, topo, 0, 1000), 7)


def test_asymmetric_return_direction():
    m = np.zeros((1, 4, 4))
    m[0, 0, 3] = 6
    topo = topology("shared", edge=10, uplink=1)
    topo[1][-1] = 2
    np.testing.assert_allclose(replay(m, topo, 4, 1000), [[10], [7]])


@pytest.mark.parametrize("fabric,uplink", [("uniform", 1), ("shared", 12.5), ("shared", 31)])
def test_every_active_set_is_max_min_fair(fabric, uplink):
    paths, cap, _ = topology(fabric, 25, uplink)
    p = paths[~np.eye(4, dtype=bool)].astype(np.uint8)
    rates = _rate_table(p.tobytes(), tuple(cap))
    active = (np.arange(4096)[:, None] & (1 << np.arange(12))) != 0
    assert np.array_equal(rates > 0, active)
    used = rates @ p
    assert np.all(used <= cap + 1e-10)
    # Bottleneck criterion for max-min fairness. Each active flow must
    # traverse a saturated link on which its rate is at least every peer's.
    saturated = np.isclose(used, cap)
    for link in range(len(cap)):
        clients = np.flatnonzero(p[:, link])
        vals = rates[:, clients]
        covered = saturated[:, [link]] & np.isclose(vals, vals.max(axis=1, keepdims=True))
        active[:, clients] &= ~covered
    assert not active.any()


@pytest.mark.parametrize("fabric", ["uniform", "shared"])
def test_random_windows_lower_bound_and_reverse_symmetry(fabric):
    rng = np.random.default_rng(89)
    n = rng.integers(0, 4, size=(128, 4, 64), dtype=np.uint8)
    owner = rng.permutation(np.arange(64) % 4)
    m = traffic(n, owner)
    for dst in range(4):
        for src in range(4):
            expected = 0 if src == dst else n[:, src, owner == dst].sum(axis=1)
            assert (m[:, src, dst] == expected).all()
    topo = topology(fabric)
    d, c = replay(m, topo)
    assert np.allclose(d, c)
    lower = (np.einsum("wij,ijl->wl", m, topo[0]) / topo[1]).max(axis=1) * 4.096
    assert np.all(d >= lower + 2 - 1e-10)
    np.testing.assert_allclose(replay(2 * m, topo, startup=0), 2 * (np.array([d, c]) - 2))


def test_reject_invalid_arguments():
    with pytest.raises(ValueError):
        topology("invalid")
    with pytest.raises(ValueError):
        topology("shared", uplink=0)
    with pytest.raises(ValueError):
        traffic(np.zeros((1, 4, 1), dtype=int), [4])
    with pytest.raises(ValueError):
        replay(np.zeros((1, 3, 4)), topology("uniform"))
    with pytest.raises(ValueError):
        replay(-np.ones((1, 4, 4)), topology("shared"))

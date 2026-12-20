"""A deterministic request partition, fixed sources, metrics and a cut-aware control."""

from itertools import product
from pathlib import Path
import json
import numpy as np

from .search import guard_value, load_only, GUARD

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43)
SCENARIOS = list(product(("mixed", "pinned"), (16, 64), ("uniform", "shared")))
METHODS = (
    "rr",
    "load",
    "ste_demand",
    "ste_mean",
    "ste_tail",
    "swap_demand",
    "swap_mean",
    "swap_tail",
    "cut",
)
SPLITS = ("cal", "val", "test")


def trace():
    ids = np.load(ROOT / "data/trace.npz")["experts"]
    assert ids.shape == (512, 64, 16, 8) and ids.dtype == np.uint8
    assert ids.max() < 64 and (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all()
    return ids


def partition():
    """Interleave math and code within each split, retaining constant membership across policies."""
    rows = list(map(json.loads, (ROOT / "data/prompts.jsonl").read_text().splitlines()))
    assert [r["id"] for r in rows] == list(range(512))
    assert len({tuple(r["tokens"]) for r in rows}) == 512
    assert [r["domain"] for r in rows] == ["math"] * 256 + ["code"] * 256
    rng = np.random.default_rng(20261214)
    per_domain = [np.split(rng.permutation(256) + d * 256, [96, 128]) for d in range(2)]
    return {s: np.stack(pair, 1).ravel() for s, pair in zip(SPLITS, zip(*per_domain))}


def sources(size, policy):
    # For each 8 rows: M C M C M C M C
    seq = dict(
        mixed=[0, 0, 1, 1, 2, 2, 3, 3],
        pinned=[0, 2, 1, 3, 0, 2, 1, 3],
        reverse=[2, 0, 3, 1, 2, 0, 3, 1],
    )[policy]
    return np.tile(seq, size // 8)


def windows(ids, requests, policy, batch):
    """[layer, batch*step, source, expert]. Never mix splits or decode steps."""
    src = sources(batch, policy)
    batches = requests.reshape(-1, batch)
    arr = np.zeros((16, len(batches), 64, 4, 64), dtype=np.int16)
    # Bincount with fixed offsets to keep steps, layers and sources distinct.
    for rank in range(4):
        expert = ids[batches[:, src == rank]].transpose(3, 0, 2, 1, 4).reshape(-1, 2 * batch)
        value = expert + (64 * np.arange(len(expert)))[:, None]
        freq = np.bincount(value.ravel(), minlength=len(expert) * 64)
        arr[:, :, :, rank, :] = freq.reshape(16, len(batches), 64, 64)
    assert (arr.sum(-1) == batch * 2).all()
    return arr.reshape(16, -1, 4, 64)


def pct(x, q=95, axis=-1):
    """Nearest rank ceil(Nq/100), without floating-point index rounding."""
    k = (x.shape[axis] * q - 1) // 100
    return np.take(np.partition(x, k, axis=axis), k, axis=axis)


def tail(x):
    """Mean over exactly the top 5% of equal-mass observations on the last axis."""
    q, r = divmod(x.shape[-1], 20)
    z = np.sort(x, axis=-1)[..., ::-1]
    return (20 * z[..., :q].sum(-1) + r * z[..., q]) / x.shape[-1]


def cut(n):
    """Additional baseline for the shared two-group topology.

    For a fixed number of experts in A, minimizing both directions' total
    crossing bytes reduces to taking the largest demand differences A-B.
    Within each group apply LPT. If the hard guard fails, interpolate by
    exchanging groups from load-only, checking each balanced prefix by LPT.
    """
    d = n.sum(0, dtype=np.int64)
    score = d[:2].sum(0) - d[2:].sum(0)
    rank_order = np.argsort(-score, kind="stable")
    target = np.ones(64, dtype=int)
    target[rank_order[:32]] = 0
    base = load_only(n)
    limit = GUARD * guard_value(n, base)
    init = base // 2
    into_a = [i for i in rank_order if init[i] == 1 and target[i] == 0]
    into_b = [i for i in reversed(rank_order) if init[i] == 0 and target[i] == 1]
    groups = target.copy()
    for back in range(len(into_a) + 1):
        owner = np.empty_like(base)
        for g in (0, 1):
            pool = np.flatnonzero(groups == g)
            owner[pool] = load_only(n[:, :2, pool] + n[:, 2:, pool]) + g * 2
        if guard_value(n, owner) <= limit:
            return owner, dict(
                cut_back=back,
                cut_fallback=False,
                cut_regret=int(score[target == 0].sum() - score[groups == 0].sum()),
            )
        if back < len(into_a):
            groups[into_a[-1 - back]] = 1
            groups[into_b[-1 - back]] = 0
    return base, dict(
        cut_back=len(into_a),
        cut_fallback=True,
        cut_regret=int(score[target == 0].sum() - score[init == 0].sum()),
    )

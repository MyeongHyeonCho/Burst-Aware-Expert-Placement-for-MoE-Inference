"""Static MoE placement on calibration windows, with an analytic STE backward pass.

A row of n[w, source, expert] is an assignment count. All proxy costs are
in microseconds. The training proxy omits startup and uses a per-phase
link bottleneck. Evaluation must use the separate flow replay.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

PAYLOAD = 4096
GUARD = 1.10


def load_only(n):
    """Longest-processing-time first, under a fixed per-rank slot count."""
    _, ranks, experts = n.shape
    if experts % ranks:
        raise ValueError("experts must divide evenly across ranks")
    demand = n.sum(axis=(0, 1), dtype=np.float64)
    owner = np.empty(experts, dtype=np.int64)
    load = np.zeros(ranks)
    count = np.zeros(ranks, dtype=int)
    # Break ties by expert index, then rank index.
    for expert in np.argsort(-demand, kind="stable"):
        rank = np.argmin(load)
        owner[expert] = rank
        load[rank] += demand[expert]
        count[rank] += 1
        if count[rank] == experts // ranks:
            load[rank] = np.inf
    return owner


def _guard(load):
    # nearest rank ceil(.95 W) in 1-based indexing
    i = len(load) - 1 - len(load) // 20
    return float(np.partition(load.max(axis=1), i)[i])


def guard_value(n, owner):
    """p95 of the busiest compute rank. Local work also counts."""
    return _guard(n.sum(axis=1, dtype=np.float64) @ np.eye(n.shape[1])[owner])


def _weights(values, objective):
    """Exact empirical tail mass, with equal subgradients on tied values."""
    size = len(values)
    if objective != "tail":
        return np.full(size, 1.0 / size)
    # The upper 5% holds size/20 samples, possibly fractional or < 1.
    i = size - (size + 19) // 20
    cut = np.partition(values, i)[i]
    weights = (values > cut).astype(float) * 20
    ties = values == cut
    weights[ties] = (size - weights.sum()) / ties.sum()
    return weights / size


def _softmax(x):
    ex = np.exp(x - x.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


class _Proxy:
    """Cost and gradient share flow paths. Input may include local messages."""

    def __init__(self, n, topo, objective):
        if objective not in ("demand", "mean", "tail"):
            raise ValueError(f"unknown objective {objective}")
        paths, cap, _ = topo
        windows, ranks, _ = n.shape
        if windows == 0 or paths.shape[:2] != (ranks, ranks):
            raise ValueError("need non-empty windows matching the topology")
        if (
            not np.isfinite(cap).all()
            or np.any(np.asarray(cap) <= 0)
            or np.any(paths[np.arange(ranks), np.arange(ranks)])
        ):
            raise ValueError("require positive bandwidth and empty local paths")
        self.objective = objective
        self.n = n.mean(axis=0, keepdims=True) if objective == "demand" else n
        self.n = np.ascontiguousarray(self.n, dtype=np.float64)
        self.flat = self.n.reshape(-1, n.shape[-1])
        # Reverse endpoints for combine. Keep the same physical link indices.
        self.paths = (
            np.concatenate([paths, paths.swapaxes(0, 1)], axis=2)
            .reshape(ranks * ranks, -1)
            .astype(float)
        )
        self.scale = PAYLOAD / (1000.0 * np.tile(cap, 2))  # GB/s to bytes/us
        self.temperature = self.scale.min()

    def counts(self, assignment):
        return (self.flat @ assignment).reshape(*self.n.shape[:2], -1)

    def link_times(self, counts):
        load = counts.reshape(len(counts), -1) @ self.paths
        return (load * self.scale).reshape(len(counts), 2, -1)

    def cost(self, counts):
        z = self.link_times(counts).max(axis=2).sum(axis=1)
        if self.objective == "tail":
            return float(z @ _weights(z, self.objective))
        return float(z.mean())

    def backward(self, counts, scores):
        """Evaluate the derivative at hard counts, then pass it to soft scores.

        Forward uses exact max links and exact empirical tail weights.
        Backward uses a log-sum-exp derivative over links within each phase,
        weighted by the hard objective's per-window subgradient. The soft
        assignment is P - mean_expert(P) + 1/R for P = softmax(scores);
        the centering removes gradients normal to the slot constraint.
        """
        times = self.link_times(counts)
        z = times.max(axis=2).sum(axis=1)
        weights = _weights(z, self.objective)
        grad_times = _softmax(times / self.temperature) * weights[:, None, None]
        grad_counts = (grad_times.reshape(len(z), -1) * self.scale) @ self.paths.T
        grad = self.flat.T @ grad_counts.reshape(-1, scores.shape[1])
        grad -= grad.mean(axis=0)
        p = _softmax(scores)
        return p * (grad - (p * grad).sum(axis=1, keepdims=True))


def proxy(n, owner, topo):
    """Per-window total of dispatch and combine bottleneck times."""
    p = _Proxy(n, topo, "mean")
    counts = p.counts(np.eye(n.shape[1])[owner])
    return p.link_times(counts).max(axis=2).sum(axis=1)


def _project(scores):
    """Hard repair: maximize total score over replicated rank slots."""
    experts, ranks = scores.shape
    slots = experts // ranks
    _, columns = linear_sum_assignment(np.repeat(scores, slots, axis=1), maximize=True)
    return columns // slots


def search(n, topo, objective, mode, seed, steps=64, swaps=256):
    """Return a feasible owner vector and a scalar audit of the search.

    mode='ste' tries steps projected Adam updates then swaps proposals.
    mode='swap' tries swaps proposals only. Set swaps=0 for pure STE.
    All objectives start at load-only and use identical rank/slot draws for
    the same seed. Every proposed candidate counts even if the guard fails.
    """
    if mode not in ("ste", "swap") or steps < 0 or swaps < 0:
        raise ValueError("expected mode ste or swap and nonnegative budgets")
    if mode == "swap":
        steps = 0
    n = np.ascontiguousarray(n, dtype=np.float64)
    _, ranks, experts = n.shape
    if ranks < 2 or experts < ranks or not np.isfinite(n).all() or np.any(n < 0):
        raise ValueError("invalid rank, expert or assignment counts")
    eye = np.eye(ranks)
    work = n.sum(axis=1)
    scorer = _Proxy(n, topo, objective)
    owner = load_only(n)
    baseline = _guard(work @ eye[owner])
    limit = GUARD * baseline
    initial = best = scorer.cost(scorer.counts(eye[owner]))
    projected = set()
    rejected = accepted = 0

    # STE forward uses the current hard projection even if it is not a new
    # best, provided it is feasible. Always retain the best hard placement.
    current = owner
    scores = 0.30 * eye[owner]
    m = v = 0.0
    for t in range(1, steps + 1):
        grad = scorer.backward(scorer.counts(eye[current]), scores)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        scores -= 0.10 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        current = _project(scores)
        projected.add(current.tobytes())
        if _guard(work @ eye[current]) > limit:
            # Restore feasibility, bias changed slots toward the incumbent.
            scores += 0.30 * (eye[owner] - eye[current])
            current = owner
            rejected += 1
            continue
        candidate = scorer.cost(scorer.counts(eye[current]))
        if candidate < best - 1e-12:
            owner, best = current, candidate
            accepted += 1

    post_ste = best
    slots = experts // ranks
    table = np.array([np.flatnonzero(owner == r) for r in range(ranks)])
    rng = np.random.default_rng(seed)
    draws = rng.integers([ranks, ranks - 1, slots, slots], size=(swaps, 4))
    counts = scorer.counts(eye[owner])
    load = work @ eye[owner]
    swap_rejected = swap_accepted = 0
    for a, offset, i, j in draws:
        b = (a + 1 + offset) % ranks
        x, y = table[a, i], table[b, j]
        # Exact incremental update. Only these two ranks' columns change.
        new_load = load.copy()
        delta = work[:, y] - work[:, x]
        new_load[:, a] += delta
        new_load[:, b] -= delta
        if _guard(new_load) > limit:
            swap_rejected += 1
            continue
        new_counts = counts.copy()
        change = scorer.n[:, :, y] - scorer.n[:, :, x]
        new_counts[:, :, a] += change
        new_counts[:, :, b] -= change
        candidate = scorer.cost(new_counts)
        if candidate < best - 1e-12:
            best, counts, load = candidate, new_counts, new_load
            table[a, i], table[b, j] = y, x
            owner[x], owner[y] = b, a
            swap_accepted += 1

    # Independently recompute the final objective from the exported mapping.
    final = scorer.cost(scorer.counts(eye[owner]))
    final_guard = guard_value(n, owner)
    if not np.isclose(final, best, rtol=1e-10, atol=1e-10) or final_guard > limit:
        raise AssertionError("inconsistent hard mapping")
    if not np.all(np.bincount(owner, minlength=ranks) == slots):
        raise AssertionError("slot imbalance")
    return owner, {
        "initial_us": initial,
        "post_ste_us": post_ste,
        "final_us": final,
        "guard_ref": baseline,
        "guard_limit": limit,
        "guard_final": final_guard,
        "ste_steps": steps,
        "ste_unique": len(projected),
        "ste_rejected": rejected,
        "ste_accepted": accepted,
        "swap_steps": swaps,
        "swap_rejected": swap_rejected,
        "swap_accepted": swap_accepted,
    }

"""Offline checks of route verification, using CPU tensors and no model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

verify = pytest.importorskip("scripts.verify_routes")


@pytest.mark.parametrize("batch", [8, 16, 512])
def test_all_collection_batches_and_counts(monkeypatch, batch):
    inputs = torch.arange(512).reshape(-1, 1)
    seen = []

    def capture(model, requests, steps):
        seen.append(len(requests))
        ids = requests.numpy().repeat(steps, axis=1)
        return ids, np.zeros((*ids.shape, 16, 8), dtype=np.uint8)

    monkeypatch.setattr(verify, "capture", capture)
    meta = dict(
        batch=batch, n_requests=512, device="cpu", steps=64, threads=torch.get_num_threads()
    )
    observed, count = verify.replay(torch.nn.Identity(), inputs, meta, 2)
    assert count == len(seen) == 512 // batch
    assert seen == [batch] * count
    np.testing.assert_array_equal(observed[0][:, 0], np.arange(512))
    checked = verify.compare(observed, observed)
    assert checked["token_count"] == 1024
    assert checked["expert_id_count"] == 131072
    assert checked["ordered_top8_matches"] == 16384
    changed = observed[1].copy()
    changed[-1, -1, -1, -1] = 1
    assert not verify.compare(observed, (observed[0], changed))["exact"]


def test_capture_ignores_non_router_topk():
    class Block(torch.nn.Module):
        def forward(self, x):
            torch.topk(x, 1)
            return torch.topk(x, 8).indices

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=Block()) for _ in range(16)])

        def forward(self, x, **kwargs):
            scores = torch.arange(64, dtype=torch.float32).expand(len(x), -1)
            torch.topk(scores, 8)  # Same size but outside any MoE block.
            for i, layer in enumerate(self.model.layers):
                layer.mlp(scores.roll(i, 1))
            return SimpleNamespace(logits=scores[:, None], past_key_values=None)

    model = Model()
    original = torch.topk
    tokens, experts = verify.capture(model, torch.zeros((8, 24)), steps=3)
    np.testing.assert_array_equal(tokens, np.full((8, 3), 63))
    expected = (np.arange(16)[:, None] + np.arange(63, 55, -1)) % 64
    np.testing.assert_array_equal(experts, np.broadcast_to(expected, (8, 3, 16, 8)))
    assert torch.topk is original
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)


def test_device_and_partial_pilot_from_metadata(monkeypatch):
    # Sentinel objects verify the target device string without accessing CUDA.
    devices = []

    class Batch:
        def to(self, device):
            devices.append(device)
            return self

    class Requests:
        def __len__(self):
            return 512

        def __getitem__(self, key):
            assert key == slice(None, 9)
            return self

        def split(self, size):
            assert size == 8
            return [Batch(), Batch()]

    counts = iter([8, 1])

    def capture(model, batch, steps):
        n = next(counts)
        return np.zeros((n, steps)), np.zeros((n, steps, 16, 8))

    monkeypatch.setattr(verify, "capture", capture)
    meta = dict(batch=8, n_requests=9, steps=3, device="cuda", threads=torch.get_num_threads())
    (tokens, experts), count = verify.replay(Batch(), Requests(), meta, meta["steps"])
    assert count == 2
    assert devices == ["cuda"] * 3
    assert tokens.shape == (9, 3)
    assert experts.shape == (9, 3, 16, 8)

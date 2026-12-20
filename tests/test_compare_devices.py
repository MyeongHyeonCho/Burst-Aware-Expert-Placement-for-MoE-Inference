"""Offline CPU reference self-comparison and unit tests of prefix accounting."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from scripts import compare_devices as comparison


def test_shared_prefix_stops_at_first_difference():
    a = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([[9, 2, 3], [4, 5, 8]])
    left = np.broadcast_to(np.arange(8), (2, 3, 1, 8))
    right = left.copy()
    right[0, 0, 0, 1] = 11
    right[1, 0, 0] = np.arange(7, -1, -1)
    result = comparison.summarize(a, b, left, right)
    assert result["first_token_matches"] == 1
    assert result["token_matches"] == 4
    assert result["exact_requests"] == 0
    assert result["first_step"]["mean_overlap"] == 7.5
    assert result["first_step_same_token"]["set_matches"] == 1
    assert result["first_step_same_token"]["ordered_matches"] == 0
    assert result["same_prefix"]["router_count"] == 2
    assert result["same_prefix"]["ordered_matches"] == 1
    assert result["all_steps"]["set_matches"] == 5
    assert result["all_steps"]["overlap_fraction"] == pytest.approx(47 / 48)


def test_no_matching_prefix():
    choices = np.arange(8).reshape(1, 1, 1, 8)
    result = comparison.summarize(np.array([[0]]), np.array([[1]]), choices, choices)
    assert result["same_prefix"]["router_count"] == 0
    assert result["same_prefix"]["overlap_fraction"] is None
    assert result["first_step_same_token"]["mean_overlap"] is None


def test_cpu_self_comparison():
    source = comparison.ROOT / "data"
    reference = source / "cpu_reference"
    if not (reference / "trace.npz").exists():
        reference = source
    if not (reference / "trace.npz").exists():
        pytest.skip("CPU reference has not been collected")
    if json.loads((reference / "collector.json").read_text())["device"] != "cpu":
        pytest.skip("No CPU reference available")
    # Always keep the real traces and published comparison untouched.
    work = comparison.ROOT / ".work"
    with TemporaryDirectory(dir=work if work.is_dir() else comparison.ROOT) as folder:
        root = Path(folder)
        data = root / "data"
        (data / "cpu_reference").mkdir(parents=True)
        copyfile(source / "prompts.jsonl", data / "prompts.jsonl")
        for path in [data, data / "cpu_reference"]:
            for name in ("collector.json", "trace.npz"):
                copyfile(reference / name, path / name)
        comparison.main(root)
        result = json.loads((root / "results/devices.json").read_text())
        assert result["different_devices"] is False
        assert result["reference"]["device"] == result["current"]["device"] == "cpu"
        overall = result["overall"]
        assert overall["first_token_matches"] == overall["exact_requests"] == 512
        assert overall["token_matches"] == overall["token_count"] == 512 * 64
        assert overall["first_step"]["router_count"] == 512 * 16
        assert overall["all_steps"] == overall["same_prefix"]
        assert overall["all_steps"]["ordered_matches"] == 512 * 64 * 16
        assert overall["all_steps"]["overlap_count"] == 512 * 64 * 16 * 8
        assert overall["all_steps"]["overlap_fraction"] == 1.0
        assert {k: v["requests"] for k, v in result["by_domain"].items()} == {
            "math": 256,
            "code": 256,
        }
        meta_file = data / "collector.json"
        original = json.loads(meta_file.read_text())
        for key, message in (
            ("prompt_sha256", "Prompt digest"),
            ("trace_sha256", "Trace digest"),
            ("revision", "revision"),
            ("steps", "dimensions"),
        ):
            meta_file.write_text(json.dumps({**original, key: "invalid"}))
            with pytest.raises(ValueError, match=message):
                comparison.compare(root)

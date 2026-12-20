"""Compare all deterministic output fields, excluding measured runtime only."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def compare(a, b):
    if a.samefile(b):
        raise ValueError("The reference and the replay must be different directories.")
    for filename in ("split.json", "devices.json", "audit.json"):
        ref, got = (json.loads((d / filename).read_text()) for d in (a, b))
        if filename == "audit.json":
            # The last few bits of the largest roundoff error can vary by platform.
            for record in (ref, got):
                if not 0 <= record.pop("max_abs_dispatch_error_us") <= 1e-9:
                    raise AssertionError("Independent replay exceeded 1e-9 us")
        if ref != got:
            raise AssertionError(f"Mismatch in {filename}")
    tables = (
        "requests",
        "placements",
        "search",
        "layers",
        "summary",
        "seeds",
        "paired",
        "p50_comparison",
        "device_replay",
        "sensitivity",
        "alignment",
        "profiles",
        "robust_placements",
        "robust_search",
        "shift",
        "rr_guarded",
    )
    for name in tables:
        frames = [pd.read_csv(folder / (name + ".csv"), dtype={"owner": str}) for folder in (a, b)]
        skip = [col for col in frames[0] if col.startswith("search_") and col.endswith("_s")]
        pd.testing.assert_frame_equal(
            *(x.drop(columns=skip) for x in frames), atol=1e-9, rtol=1e-10, obj=name + ".csv"
        )
    with np.load(a / "windows.npz") as x, np.load(b / "windows.npz") as y:
        if set(x.files) != set(y.files):
            raise AssertionError("Mismatched replay arrays in windows.npz")
        for name in x.files:
            np.testing.assert_allclose(x[name], y[name], rtol=1e-10, atol=1e-9)
        print(
            f"PASS: {len(tables)} CSV tables, {len(x.files)} replay arrays, "
            "request split, device comparison and audit. Search runtimes excluded."
        )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))

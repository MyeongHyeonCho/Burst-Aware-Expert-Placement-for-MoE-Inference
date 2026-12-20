#!/usr/bin/env bash
# Rebuild the experiment from archived GPU and CPU routes, without model inference.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
if (( $# )); then
    echo "Usage: bash scripts/reproduce.sh" >&2
    exit 2
fi
py=${PYTHON:-.venv/bin/python}
if [[ ! -x "$py" ]] && ! command -v "$py" >/dev/null; then
    echo "Create .venv and install requirements.txt as described in README.md." >&2
    exit 2
fi
if ! command -v "${CXX:-g++}" >/dev/null; then
    echo "Install g++ with C++17 support or set CXX to its path." >&2
    exit 2
fi
dest=.work/reproduction
mkdir -p "$dest"
if [[ "$dest" -ef results ]]; then
    echo "The replay directory cannot point to the reference results." >&2
    exit 2
fi

echo "[1/5] Checking the archived traces and running unit tests"
"$py" scripts/verify_gpu.py --require-5090
"$py" -m pytest -q tests
"$py" scripts/compare_devices.py --out "$dest"
echo "[2/5] Searching for placements and selecting seeds on validation requests"
"$py" -m moe.fit --out "$dest"
echo "[3/5] Evaluating held-out requests, controls and distribution shifts"
"$py" -m moe.evaluate --out "$dest"
"$py" -m moe.controls --out "$dest"
"$py" -m moe.robust --out "$dest"
"$py" -m moe.device_replay --out "$dest"
echo "[4/5] Recomputing the network transfers independently with NumPy"
"$py" scripts/audit.py --out "$dest"
echo "[5/5] Comparing with results/"
"$py" scripts/summary.py "$dest"
"$py" scripts/compare.py results "$dest"
echo "Reproduced results in $dest/"

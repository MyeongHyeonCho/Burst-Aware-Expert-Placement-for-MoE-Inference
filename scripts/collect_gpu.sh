#!/usr/bin/env bash
# Capture new routes, replay the experiment and keep the reference files intact.
set -euo pipefail
cd "$(dirname "$0")/.."
py=$(command -v "${PYTHON:-.work/cuda-env/bin/python}") || {
    echo "Create .work/cuda-env as described in README.md." >&2
    exit 2
}
[[ $py = /* ]] || py="$PWD/$py"
source scripts/env.sh
export BATCH="${BATCH:-512}"
"$py" - <<'PY'
import os
import torch
batch = int(os.environ["BATCH"])
if not 1 <= batch <= 512:
    raise SystemExit("BATCH must be between 1 and 512 requests.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. No results were changed.")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("This experiment requires native BF16.")
print(torch.__version__, torch.cuda.get_device_name(0))
# Verify an actual BF16 GPU kernel, not just enumeration.
x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)
if not (x @ x == 64).all().item():
    raise SystemExit("CUDA BF16 kernel check failed.")
free, total = torch.cuda.mem_get_info()
print(f"Free / total GiB: {free/2**30:.2f} / {total/2**30:.2f}")
PY
bash scripts/model.sh
root=$PWD
run=$(mktemp -d "$PWD/.work/cuda-XXXXXX")
mkdir -p "$run/data/cpu_reference" "$run/.work" "$run/results" "$run/moe" "$run/scripts"
cp moe/*.py moe/replay.cpp "$run/moe/"
cp scripts/*.py "$run/scripts/"
cp data/prompts.jsonl "$run/data/"
cp "${CPU_REFERENCE:-data/cpu_reference}"/{collector.json,trace.npz} "$run/data/cpu_reference/"
ln -s "$PWD/.work/model" "$run/.work/model"
echo "New CUDA experiment in $run"
cd "$run"
"$py" -m moe.collect --device cuda --count 8 --batch 8 --steps 2 --out data/pilot
"$py" -m moe.collect --device cuda --count 512 --batch "$BATCH" --steps 64 --out data
"$py" scripts/verify_routes.py
"$py" scripts/verify_gpu.py
"$py" scripts/compare_devices.py
for stage in fit evaluate controls robust device_replay; do
    "$py" -m "moe.$stage"
done
"$py" scripts/audit.py
"$py" scripts/summary.py results
if cmp -s "$root/results/devices.json" results/devices.json; then
    "$py" scripts/compare.py "$root/results" results
else
    echo "Capture metadata or routes differ from the published run. See $run/results/devices.json."
    echo "The independent audit applies to the new traces only."
fi
echo "New experiment saved in $run"

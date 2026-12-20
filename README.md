# Burst-Aware Expert Placement for MoE Inference

Advanced Computer Network · 2026 · Hyeonseo Kim, Myeonghyeon Cho, Taejoon Han

This repository implements burst-aware expert placement for mixture-of-experts (MoE) inference. The goal is to reduce communication latency when traffic concentrates on a few network links. We recorded routing decisions from OLMoE-1B-7B-0924 on a single RTX 5090 and replayed them to simulate communication among four virtual ranks.

## Source Code Information

- **Programming languages** — Python 3.12, C++17
- **Build environment** — Linux, Bash, g++ with C++17 support
- **Dependencies** — NumPy, SciPy, pandas, pytest ([requirements.txt](requirements.txt))

**You can reproduce all eight scenarios on a CPU.** The repository includes the routing traces, so you can run the experiments without a GPU or model weights.

## Build

On Ubuntu 24.04, install the build tools if needed.

```bash
sudo apt update
sudo apt install git python3.12 python3.12-venv g++
```

Clone the repository and install the Python dependencies in a virtual environment.

```bash
git clone https://github.com/MyeongHyeonCho/Burst-Aware-Expert-Placement-for-MoE-Inference.git
cd Burst-Aware-Expert-Placement-for-MoE-Inference
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run all remaining commands from the repository root. The first experiment automatically compiles the [C++ network simulator](moe/replay.cpp) and saves the shared library in `.work/native/`.

## Dataset

The workload consists of 256 math problems from [GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) and 256 reference Python solutions from [MBPP](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl). For each request, the model takes the first 24 tokens as input and generates 64 tokens. We use 192 of the 512 requests for placement search, 64 for validation, and 256 for final evaluation.

| File | Description |
|---|---|
| [data/prompts.jsonl](data/prompts.jsonl) | One request per line, including its ID, input token IDs, domain, and source ID. |
| [data/trace.npz](data/trace.npz) | Generated token IDs (`tokens`) and the top 8 expert IDs per layer (`experts`) recorded on the RTX 5090. |
| [data/cpu_reference/trace.npz](data/cpu_reference/trace.npz) | CPU routing trace collected with the same inputs for comparison with the GPU trace. |

The `experts` array has shape `512 × 64 × 16 × 8`. Its axes correspond to the request, decode step, layer, and position in the router’s ranked list of experts.

The [prompt generation script](moe/prompts.py) selects examples from the original training sets, normalizes whitespace, and tokenizes the text. GSM8K © 2021 OpenAI is distributed under the [MIT License](data/LICENSE-GSM8K.txt). Google Research distributes MBPP under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Command Line Options

`scripts/reproduce.sh` takes no arguments. In the table below, `folder` is a positional argument to `scripts/summary.py`. The remaining entries are environment variables.

| Option | Type | Default | Description |
|---|---|---|---|
| `folder` | path | `results/` | Directory containing the results to summarize. |
| `PYTHON` | path | `.venv/bin/python` | Python interpreter for reproduction. The GPU collection script defaults to `.work/cuda-env/bin/python`. |
| `CXX` | path | `g++` | C++ compiler used to build the network simulator. |
| `BATCH` | int | `512` | Requests per batch during GPU trace collection (1–512). Network replay uses fixed batch sizes of 16 and 64. |
| `CPU_REFERENCE` | path | `data/cpu_reference/` | Directory containing the CPU reference files `trace.npz` and `collector.json`. |

<details>
<summary><strong>python -m moe.collect</strong> · Trace collection options</summary>

| Option | Type | Default | Description |
|---|---|---|---|
| `--device` | str | `cpu` | Device for model inference (`cpu` or `cuda`). |
| `--model` | path | `.work/model` | Local model directory. |
| `--threads` | int | `12` | Number of CPU threads used by PyTorch. |
| `--batch` | int | `512` | Batch size for trace collection. |
| `--count` | int | `512` | Number of requests to process (1–512). |
| `--steps` | int | `64` | Number of decode steps per request. |
| `--out` | path | `data` | Output directory. Specify a new path because the default directory already contains the reference trace. |

</details>

## Usage

### Reproduce all eight scenarios

```bash
bash scripts/reproduce.sh
```

The script searches for and evaluates expert placements across all eight combinations of request assignment (`mixed`, `pinned`), batch size (16, 64), and network topology (`uniform`, `shared`). A full run takes about 1–2 minutes on a Ryzen 9 9900X.

Each run writes its results to `.work/reproduction/`, replacing any previous results there. The script compares them with the [reference results](results/). In the default environment, `1 skipped` refers to an optional test module that requires PyTorch.

A successful run ends with the following output.

```text
PASS: 16 CSV tables, 68 replay arrays, request split, device comparison and audit. Search runtimes excluded.
Reproduced results in .work/reproduction/
```

### View results

The summary script recomputes p95 communication latency and the percentage reduction from saved arrays without repeating the placement search. It reads the 95% intervals from `paired.csv` in the selected directory.

```bash
# Published results
.venv/bin/python scripts/summary.py

# Results from the latest reproduction
.venv/bin/python scripts/summary.py .work/reproduction
```

### Collect new routing traces (optional)

To run the model, you need `curl`, `sha256sum`, and about 13.8 GB of disk space for the [OLMoE weights](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5). Both collection workflows download the weights to `.work/model/` and verify the [SHA-256 checksums](data/model.sha256).

<details>
<summary><strong>Collect GPU traces and run the full experiment</strong></summary>

Use a GPU with native BF16 support and an NVIDIA driver compatible with PyTorch for CUDA 12.8. The original run used one RTX 5090 with a collection batch size of 512. Peak GPU memory reserved by PyTorch was 30.72 GiB.

```bash
python3.12 -m venv .work/cuda-env
.work/cuda-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cuda-env/bin/python -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
CUDA_VISIBLE_DEVICES=0 BATCH=512 bash scripts/collect_gpu.sh
```

The script verifies the recorded expert IDs against the model’s internal top-8 selections, then runs placement search and network replay. Each run creates a new `.work/cuda-XXXXXX/` directory with `data/` and `results/` subdirectories. Routing can vary with the GPU and collection batch size, so the script compares the new results with the reference results only if the two `devices.json` files match.

</details>

<details>
<summary><strong>Regenerate prompts and collect a CPU reference trace</strong></summary>

```bash
python3.12 -m venv .work/cpu-env
.work/cpu-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cpu-env/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
bash scripts/model.sh
.work/cpu-env/bin/python -m moe.prompts
.work/cpu-env/bin/python -m moe.collect --device cpu --threads 12 --batch 512 --count 512 --steps 64 --out .work/cpu-run
```

`moe.prompts` rebuilds the inputs from the source datasets and compares them with `data/prompts.jsonl`. The collector `moe.collect` preserves existing traces, so choose a new `--out` directory for each run.

After setting up the GPU environment, run `CPU_REFERENCE=.work/cpu-run bash scripts/collect_gpu.sh` to use the new CPU trace for the device comparison.

</details>

## Output

| File | Description |
|---|---|
| [summary.csv](results/summary.csv) | Communication latency (µs) and load statistics by scenario and placement method. |
| [paired.csv](results/paired.csv) · [p50_comparison.csv](results/p50_comparison.csv) | Percentage reductions in p95 and p50 latency with 95% bootstrap intervals. |
| [placements.csv](results/placements.csv) · [layers.csv](results/layers.csv) | Expert-to-rank assignments and communication latency for each layer. |
| [windows.npz](results/windows.npz) · [audit.json](results/audit.json) | Raw data for each replay window and results of the independent verification. |

To compute `p95_us`, we add dispatch and combine times in each replay window, take the 95th percentile separately for each layer, and average those percentiles across all 16 layers. Lower values indicate shorter communication latency.

Tail (`ste_tail`) minimizes the mean cost of the most expensive 5% of windows. It reduced `p95_us` by **1.07–4.07%** across all eight scenarios relative to Demand (`ste_demand`), which optimizes for average demand. Trace (`ste_mean`) minimizes the average cost across all windows. Tail had lower p95 latency than Trace in all four shared-network scenarios and higher p95 latency in all four uniform-network scenarios.

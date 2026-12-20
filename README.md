# Burst-Aware Expert Placement for MoE Inference

Advanced Computer Network · 2026 · Hyeonseo Kim, Myeonghyeon Cho, Taejoon Han

MoE 추론 중 특정 링크에 트래픽이 집중될 때 통신 지연을 줄이는 전문가 배치 방법을 구현했습니다. RTX 5090 한 장에서 수집한 OLMoE-1B-7B-0924의 라우팅 기록을 사용해 가상 랭크 4개 사이의 통신을 시뮬레이션합니다.

## Source Code Information

- **Programming languages** — Python 3.12, C++17
- **Build environment** — Linux, Bash, g++ (C++17 지원)
- **Dependencies** — NumPy, SciPy, pandas, pytest ([requirements.txt](requirements.txt))

기본 실험은 CPU에서 실행됩니다. 저장소에 라우팅 기록이 포함되어 있어 GPU나 모델 가중치 없이도 8개 실험 조건을 모두 재현할 수 있습니다.

## Build

Ubuntu 24.04에서 개발 도구가 필요한 경우 다음 명령으로 설치합니다.

```bash
sudo apt update
sudo apt install git python3.12 python3.12-venv g++
```

저장소를 복제하고 가상환경에 의존성을 설치합니다.

```bash
git clone https://github.com/MyeongHyeonCho/Burst-Aware-Expert-Placement-for-MoE-Inference.git
cd Burst-Aware-Expert-Placement-for-MoE-Inference
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

첫 실험 실행 시 [C++ 통신 시뮬레이터](moe/replay.cpp)를 자동으로 컴파일해 `.work/native/`에 저장합니다. 이후 명령은 모두 저장소 루트에서 실행합니다.

## Dataset

[GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) 수학 문제와 [MBPP](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl) Python 예시 풀이를 각각 256건씩 사용합니다. 각 입력의 앞 24토큰을 모델에 넣고 64토큰을 생성합니다. 전체 512건 중 192건은 배치 탐색, 64건은 검증, 256건은 최종 평가에 사용합니다.

| File | Description |
|---|---|
| [data/prompts.jsonl](data/prompts.jsonl) | 한 줄에 요청 하나의 ID, 입력 토큰, 영역, 원본 식별자를 저장합니다. |
| [data/trace.npz](data/trace.npz) | RTX 5090에서 생성한 토큰 ID(`tokens`)와 레이어별 상위 8개 전문가 ID(`experts`)입니다. |
| [data/cpu_reference/trace.npz](data/cpu_reference/trace.npz) | 같은 입력으로 수집한 CPU 라우팅 기록입니다. 장치별 비교에 사용합니다. |

`experts`의 배열 크기는 `512 × 64 × 16 × 8`이며, 각 축은 요청, 디코드 단계, 레이어, 선택 순위입니다.

[입력 생성 코드](moe/prompts.py)는 원본 학습 자료를 선별하고 공백 정리와 토큰화를 수행합니다. GSM8K는 © 2021 OpenAI [MIT](data/LICENSE-GSM8K.txt), MBPP는 Google Research [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 자료입니다.

## Command Line Options

`scripts/reproduce.sh`는 인자 없이 실행합니다. 아래 표에서 `folder`는 위치 인자이며 나머지는 환경 변수입니다.

| Option | Type | Default | Description |
|---|---|---|---|
| `folder` | path | `results/` | `scripts/summary.py`가 읽을 결과 디렉터리 |
| `PYTHON` | path | `.venv/bin/python` | 재현 스크립트의 Python 실행 파일. GPU 수집 스크립트는 기본으로 `.work/cuda-env/bin/python` 사용 |
| `CXX` | path | `g++` | 통신 시뮬레이터를 빌드할 C++ 컴파일러 |
| `BATCH` | int | `512` | GPU 수집 시 한 번에 처리할 요청 수(1–512). 통신 평가의 배치 크기는 16과 64로 고정 |
| `CPU_REFERENCE` | path | `data/cpu_reference/` | CPU 비교용 `trace.npz`와 `collector.json`이 있는 디렉터리 |

<details>
<summary><strong>python -m moe.collect</strong> · 라우팅 수집 옵션</summary>

| Option | Type | Default | Description |
|---|---|---|---|
| `--device` | str | `cpu` | 모델 실행 장치(`cpu` 또는 `cuda`) |
| `--model` | path | `.work/model` | 로컬 모델 디렉터리 |
| `--threads` | int | `12` | PyTorch CPU 스레드 수 |
| `--batch` | int | `512` | 수집 배치 크기 |
| `--count` | int | `512` | 수집할 요청 수(1–512) |
| `--steps` | int | `64` | 요청당 디코드 단계 수 |
| `--out` | path | `data` | 수집 결과 디렉터리. 기본 경로에 기준 기록이 있으므로 새 경로 지정 필요 |

</details>

## Usage

### Reproduce all eight scenarios

```bash
bash scripts/reproduce.sh
```

요청 배정 방식(`mixed`, `pinned`), 배치 크기(16, 64), 망 구조(`uniform`, `shared`)를 조합해 8개 조건에서 전문가 배치를 탐색하고 평가합니다. Ryzen 9 9900X에서 약 1–2분 걸립니다.

새 결과는 `.work/reproduction/`에 저장됩니다. 다시 실행하면 이 경로의 결과를 갱신합니다. [기준 결과](results/)와 비교해 다음 메시지가 나오면 재현에 성공한 것입니다. 기본 환경의 `1 skipped`는 PyTorch가 필요한 선택 테스트입니다.

```text
PASS: 16 CSV tables, 68 replay arrays, request split, device comparison and audit. Search runtimes excluded.
Reproduced results in .work/reproduction/
```

### View results

배치 탐색을 반복하지 않고 저장된 배열에서 통신 p95와 감소율을 계산합니다. 95% 구간은 해당 디렉터리의 `paired.csv`에서 읽습니다.

```bash
# Published results
.venv/bin/python scripts/summary.py

# Results from the latest reproduction
.venv/bin/python scripts/summary.py .work/reproduction
```

### Collect new routing traces (optional)

모델을 직접 실행할 때는 `curl`, `sha256sum`과 [OLMoE 가중치](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5) 약 13.8 GB를 저장할 공간이 필요합니다. 두 실행 방식 모두 `.work/model/`에 가중치를 내려받아 [SHA-256](data/model.sha256)을 확인합니다.

<details>
<summary><strong>GPU 수집 및 전체 실험 실행</strong></summary>

BF16을 지원하는 GPU와 CUDA 12.8용 PyTorch를 실행할 수 있는 NVIDIA 드라이버가 필요합니다. 원 실험은 RTX 5090 한 장과 수집 배치 512를 사용했으며 최대 GPU 예약 메모리는 30.72 GiB였습니다.

```bash
python3.12 -m venv .work/cuda-env
.work/cuda-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cuda-env/bin/python -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
CUDA_VISIBLE_DEVICES=0 BATCH=512 bash scripts/collect_gpu.sh
```

스크립트는 모델 내부의 top-8 선택을 검증하고 배치 탐색과 통신 평가를 실행합니다. 매번 새 디렉터리 `.work/cuda-XXXXXX/` 아래에 `data/`와 `results/`를 생성합니다. GPU와 수집 배치에 따라 라우팅이 달라질 수 있으므로 새 `devices.json`이 기준 파일과 같을 때만 기준 결과와 대조합니다.

</details>

<details>
<summary><strong>CPU 비교용 라우팅 수집 및 입력 재생성</strong></summary>

```bash
python3.12 -m venv .work/cpu-env
.work/cpu-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cpu-env/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
bash scripts/model.sh
.work/cpu-env/bin/python -m moe.prompts
.work/cpu-env/bin/python -m moe.collect --device cpu --threads 12 --batch 512 --count 512 --steps 64 --out .work/cpu-run
```

`moe.prompts`는 원본 자료로 입력을 재생성해 `data/prompts.jsonl`과 비교합니다. `moe.collect`는 기존 기록을 덮어쓰지 않으므로 다시 실행할 때는 새 `--out` 경로를 지정하세요.

GPU 환경을 준비한 뒤 `CPU_REFERENCE=.work/cpu-run bash scripts/collect_gpu.sh`를 실행하면 새 CPU 기록을 장치별 비교에 사용합니다.

</details>

## Output

| File | Description |
|---|---|
| [summary.csv](results/summary.csv) | 조건별·방법별 통신 지연(µs)과 부하 통계 |
| [paired.csv](results/paired.csv) · [p50_comparison.csv](results/p50_comparison.csv) | p95 및 p50 감소율과 95% 재표집 구간 |
| [placements.csv](results/placements.csv) · [layers.csv](results/layers.csv) | 레이어별 전문가 소유 랭크와 통신 지연 |
| [windows.npz](results/windows.npz) · [audit.json](results/audit.json) | 구간별 원시 배열과 독립 검산 결과 |

`p95_us`는 각 레이어에서 dispatch와 combine 시간의 합에 대한 p95를 구한 뒤 16개 레이어를 평균한 값입니다. 작을수록 통신 지연이 짧습니다.

상위 5% 구간의 평균 비용을 최적화한 Tail(`ste_tail`)은 평균 수요를 기준으로 배치한 Demand(`ste_demand`)보다 8개 조건 모두에서 `p95_us`가 **1.07–4.07%** 낮았습니다. 전체 구간의 평균 비용을 최적화한 Trace(`ste_mean`)와 비교하면 Tail은 공유망 4개 조건에서 더 낮고 균일망 4개 조건에서 더 높았습니다.

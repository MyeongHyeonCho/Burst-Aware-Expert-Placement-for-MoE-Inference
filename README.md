# Burst-Aware Expert Placement for MoE Inference

**Advanced Computer Network · 2026**<br>
Hyeonseo Kim · Myeonghyeon Cho · Taejoon Han

OLMoE-1B-7B-0924가 토큰마다 선택한 전문가를 고정하고, 전문가의 위치에 따라 통신 지연이 얼마나 달라지는지 실험했습니다. 순간적으로 부하가 큰 구간에 맞춰 배치한 **Tail**은 평균 수요를 기준으로 배치한 **Demand**보다 8개 조건 모두에서 레이어별 통신 p95 평균을 **1.07–4.07%** 낮췄습니다.

RTX 5090 한 장에서 모델의 라우팅을 기록하고, 가상 랭크 4개 사이의 통신을 시뮬레이션했습니다. 결과표는 이 시뮬레이션에서 얻은 통신 시간을 보여줍니다. GPU 4대에서의 종단 간 추론 시간과 처리량은 측정하지 않았습니다.

[실험 재현](#실험-재현) · [주요 결과](#주요-결과) · [결과 파일](#결과-파일) · [모델 재실행](#모델-재실행)

## 실험 재현

**기본 실험은 CPU만으로 실행됩니다.** 저장소에 포함된 [라우팅 기록](data/trace.npz)에서 출발해 배치 탐색과 평가를 모두 다시 수행합니다. 패키지 설치 후에는 인터넷 연결, 모델 가중치, GPU가 필요 없습니다.

Linux와 Bash, Python 3.12, C++17을 지원하는 g++를 사용합니다. Ubuntu 24.04에서 도구가 없다면 먼저 `sudo apt update`와 `sudo apt install git python3.12 python3.12-venv g++`를 실행하세요.

```bash
git clone https://github.com/MyeongHyeonCho/Burst-Aware-Expert-Placement-for-MoE-Inference.git
cd Burst-Aware-Expert-Placement-for-MoE-Inference
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash scripts/reproduce.sh
```

Ryzen 9 9900X에서 설치를 제외하고 약 1분 35초 걸렸습니다. 첫 실행 때 C++ 시뮬레이터를 자동으로 빌드합니다. 기본 환경에서 `1 skipped`는 PyTorch로 모델 호출을 확인하는 선택 테스트 모듈입니다.

마지막에 8개 조건의 결과표와 통신 행렬이 나오고 다음 두 줄이 표시되면 재현에 성공한 것입니다.

```text
PASS: 16 CSV tables, 68 replay arrays, request split, device comparison and audit. Search runtimes excluded.
Reproduced results in .work/reproduction/
```

- **새 실행 결과**는 `.work/reproduction/`에 저장합니다. 같은 명령을 다시 실행하면 이 디렉터리의 결과를 갱신합니다. [제출한 기준 결과](results/)는 유지됩니다.
- **빠른 확인**은 설치 후 `.venv/bin/python scripts/summary.py`로 할 수 있습니다. 배치 탐색을 생략하고 저장된 배열에서 p95와 감소율, 병목 사례를 다시 계산합니다. 95% 구간은 [paired.csv](results/paired.csv)에서 읽습니다.
- **검산 범위**는 요청 분할, 배치, 지연 통계, 장치별 비교와 원시 배열입니다. [비교 코드](scripts/compare.py)는 CSV와 원시 배열의 부동소수점 값에 절대 오차 `1e-9`, 상대 오차 `1e-10`을 허용하고 컴퓨터마다 달라지는 탐색 시간을 제외합니다. [독립 검산 코드](scripts/audit.py)는 NumPy로 평가 구간 696,320개의 통신을 다시 계산합니다.

## 주요 결과

한 레이어에서 한 배치가 디코드 한 단계를 처리하는 동안을 한 구간으로 정의합니다. 각 구간에서 전문가로 보내는 시간(dispatch)과 결과를 돌려받는 시간(combine)을 더합니다. 레이어별로 이 합의 95번째 백분위수를 구한 뒤 16개 레이어를 평균합니다. **단위는 µs이며 작을수록 좋습니다.**

| 요청 배정 | 활성 요청 | 망 구조 | Demand | Trace | Tail | 감소율 | 95% 구간 |
|:---|---:|:---|---:|---:|---:|---:|---:|
| Mixed | 16 | Uniform | 14.527 | **14.015** | 14.158 | 2.54% | 2.08–2.97% |
| Mixed | 16 | Shared | 29.027 | 28.371 | **28.330** | 2.40% | 1.98–3.09% |
| Mixed | 64 | Uniform | 40.932 | **40.209** | 40.495 | 1.07% | 0.45–1.35% |
| Mixed | 64 | Shared | 96.611 | 95.259 | **94.972** | 1.70% | 1.61–2.08% |
| Pinned | 16 | Uniform | 13.960 | **13.400** | 13.554 | 2.91% | 1.92–3.07% |
| Pinned | 16 | Shared | 23.169 | 22.678 | **22.227** | **4.07%** | 3.04–4.44% |
| Pinned | 64 | Uniform | 39.287 | **37.761** | 38.714 | 1.46% | 0.74–1.91% |
| Pinned | 64 | Shared | 72.936 | 70.601 | **70.150** | 3.82% | 3.47–4.28% |

Demand(`ste_demand`)는 수요를 먼저 평균한 뒤 병목 링크 비용을 구합니다. Trace(`ste_mean`)는 구간마다 병목 비용을 구한 뒤 평균합니다. Tail(`ste_tail`)은 그중 비용이 가장 큰 상위 5%를 평균합니다(CVaR95).

표의 감소율은 반올림 전 값으로 `100 × (1 − Tail / Demand)`를 계산했습니다. Trace와 비교했을 때 Tail의 p95는 **공유망 4개 조건에서 더 낮았고 균일망 4개 조건에서 더 높았습니다.** Trace 대비 감소율의 95% 구간 전체가 양수인 조건은 Pinned · 16 · Shared 한 곳이었습니다(0.91–2.69%).

<details>
<summary><strong>실험 조건과 통계 계산</strong></summary>

- **입력**은 GSM8K 수학 문제 256건과 MBPP Python 예시 풀이 256건의 첫 24토큰입니다. 각 요청에서 64토큰을 생성하고 16개 레이어마다 64개 전문가 중 선택된 8개의 ID를 기록했습니다. 총 4,194,304개입니다.
- **분할**은 요청 단위로 탐색 192건, 검증 64건, 평가 256건입니다. 각 분할은 두 영역을 같은 수로 포함합니다. Mixed는 각 랭크에 두 영역을 섞고, Pinned는 수학을 랭크 0·1, 코드를 2·3에 배정합니다. 출발 랭크는 64단계 동안 유지됩니다.
- **배치 탐색**에서는 레이어마다 각 랭크에 전문가를 16개씩 중복 없이 배치합니다. Load는 수요가 큰 전문가부터 빈자리가 있는 랭크 중 부하가 가장 낮은 곳에 배치합니다. 세 방법은 같은 Load 배치에서 출발해 기울기 갱신 64회와 교환 후보 256개를 사용합니다. 검증용 레이어별 p95 평균이 가장 작은 시드(17, 29, 43 중 하나)를 조건과 방법마다 골라 16개 레이어에 공통으로 적용합니다. 동점은 평균 지연, 시드 번호 순으로 결정합니다.
- **부하 제약**은 탐색 데이터에 적용합니다. 구간마다 가장 바쁜 랭크의 선택 수를 기록하고 그 p95를 Load 기준의 1.10배 이내로 제한합니다. 순환 배치(RR)는 비교용으로 원본을 함께 보관하며, 제약을 위반한 76개 레이어를 Load로 교체한 결과도 제공합니다.
- **네트워크**는 Uniform과 Shared 모두 랭크별 송신·수신 대역폭이 각각 25 GB/s입니다. Shared에는 두 랭크 그룹 사이에 방향별 12.5 GB/s 링크가 추가됩니다. 원격 선택당 편도 4 KiB를 전송하며 각 통신 단계의 초기 지연은 2 µs입니다. 같은 랭크 안의 전송은 제외하고, 각 흐름이 끝날 때마다 남은 흐름에 대역폭을 다시 배분합니다.
- **통계**는 정렬한 표본의 `ceil(0.95 × N)`번째 값을 p95로 사용합니다. 95% 구간은 두 방법에서 같은 요청 배치를 짝지어 복원 추출한 감소율의 2.5·97.5 백분위수입니다. 활성 요청 16개는 배치 16개에서 2,000회 재표집하고, 64개는 배치 4개에서 가능한 256개 조합을 모두 사용합니다.

</details>

<details>
<summary><strong>한 디코드 단계에서 병목 링크의 부하가 줄어든 과정</strong></summary>

Pinned · 64 · Shared에서 Demand 대비 p95 감소율이 가장 큰 레이어는 L7입니다. 이 레이어에서 Demand의 p95에 처음 도달한 구간은 첫 배치의 49번째 디코드 단계였습니다. `scripts/summary.py`는 같은 전문가 선택 512건과 두 배치표로 전송 행렬을 복원합니다.

| 배치 | 랭크 0·1 → 2·3 | 랭크 2·3 → 0·1 | 더 바쁜 방향의 전송량 | 해당 구간의 왕복 통신 시간 |
|---|---:|---:|---:|---:|
| Demand | 118건 | 97건 | 472 KiB | 81.33248 µs |
| Tail | 103건 | 92건 | 412 KiB | 71.50208 µs |

이 표는 한 구간에서 같은 요청을 비교한 결과입니다. L7 전체 256개 구간에서 계산한 p95는 Demand 81.33 µs, Tail 70.19 µs입니다.

</details>

## 결과 파일

아래 링크는 기준 결과를 가리킵니다. CPU 재현 후에는 `.work/reproduction/`에서 같은 이름의 CSV와 배열을 확인하세요. `route_check.json`은 모델을 재실행할 때 생성되는 검증 기록입니다.

| 확인할 내용 | 파일 |
|---|---|
| 보고서 표 4의 조건별 지연과 감소율 | [전체 방법](results/summary.csv) · [p95와 95% 구간](results/paired.csv) · [p50 비교](results/p50_comparison.csv) |
| 요청 분할과 배치 탐색 | [요청별 출발 랭크](results/requests.csv) · [후보와 제약](results/search.csv) · [시드별 결과](results/seeds.csv) |
| 전문가 소유 랭크와 레이어별 지연 | [최종 배치](results/placements.csv) · [레이어별 통계](results/layers.csv) · [구간별 원시 배열](results/windows.npz) |
| 부하, 시간 정렬, 대역폭 분석 | [영역별 수요](results/profiles.csv) · [시간 정렬](results/alignment.csv) · [링크와 초기 지연](results/sensitivity.csv) · [보정한 RR](results/rr_guarded.csv) |
| 요청 출발 그룹 반전 | [탐색](results/robust_search.csv) · [배치](results/robust_placements.csv) · [평가](results/shift.csv) |
| 측정과 검산 | [GPU 측정](data/collector.json) · [모델 내부 선택 검증](results/route_check.json) · [CPU와 GPU 라우팅 차이](results/devices.json) · [배치 고정 비교](results/device_replay.csv) · [독립 검산](results/audit.json) |

`summary.csv`의 `p95_us`가 주요 결과표의 지표입니다. `step_p95_us`는 같은 단계의 레이어 16개 시간을 먼저 더하고 p95를 구합니다. `placements.csv`에서 `policy, batch, fabric, method`를 고르면 레이어별로 한 행씩 남으며, `E0`부터 `E63`까지는 각 전문가를 소유한 랭크 번호입니다.

## 모델 재실행

선택 단계입니다. 저장소 루트에서 실행하며 두 환경 모두 `curl`과 `sha256sum`이 필요합니다. 모델 파일 약 13.8 GB는 `.work/model/`에 한 번만 내려받고 두 환경에서 함께 사용합니다. PyTorch 환경과 설치 캐시에는 별도 공간이 필요합니다.

<details>
<summary><strong>GPU에서 OLMoE 라우팅부터 다시 수집하기</strong></summary>

원 실험은 RTX 5090 한 장, BF16, PyTorch 2.8.0+cu128, Transformers 4.55.4를 사용했습니다. CUDA 12.8용 PyTorch를 실행할 수 있는 NVIDIA 드라이버와 BF16 지원 GPU가 필요합니다. 수집 배치 512에서 최대 GPU 예약 메모리는 30.72 GiB였습니다.

```bash
python3.12 -m venv .work/cuda-env
.work/cuda-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cuda-env/bin/python -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
CUDA_VISIBLE_DEVICES=0 BATCH=512 bash scripts/collect_gpu.sh
```

[고정한 OLMoE 체크포인트](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5)를 내려받고 [파일별 SHA-256](data/model.sha256)을 검사합니다. 파일럿 8건과 본 실험 512건을 수집한 뒤, 같은 배치에서 모델을 다시 호출해 토큰과 top-8 ID를 순서까지 확인합니다. 배치 탐색과 통신 평가도 자동으로 수행합니다.

새 기록과 결과는 실행마다 별도로 만든 `.work/cuda-XXXXXX/data/`와 `.work/cuda-XXXXXX/results/`에 저장됩니다. 매번 독립 검산을 수행하고, 새 `devices.json`이 기준 파일과 일치할 때만 제출 결과와 수치까지 비교합니다.

`BATCH`는 GPU 추론 시 한 번에 처리할 요청 수입니다. 메모리가 부족하면 이 값을 낮출 수 있습니다. GPU 종류, 소프트웨어 버전과 수집 배치에 따라 라우팅이 달라질 수 있으며, 통신 평가의 활성 요청 수는 16·64로 유지됩니다.

</details>

<details>
<summary><strong>CPU 비교용 라우팅과 입력 프롬프트 재생성하기</strong></summary>

CPU 비교는 기본적으로 [제공된 CPU 기록](data/cpu_reference/)을 사용합니다. 직접 수집할 때는 CPU용 PyTorch를 별도 환경에 설치하세요. 원 실험은 Ryzen 9 9900X에서 CPU 스레드 12개를 사용했고 프로세스의 최대 상주 메모리는 약 19.4 GiB였습니다.

```bash
python3.12 -m venv .work/cpu-env
.work/cpu-env/bin/python -m pip install -r requirements.txt transformers==4.55.4 tokenizers==0.21.4
.work/cpu-env/bin/python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
bash scripts/model.sh
.work/cpu-env/bin/python -m moe.prompts
.work/cpu-env/bin/python -m moe.collect --device cpu --threads 12 --batch 512 --count 512 --steps 64 --out .work/cpu-run
```

`moe.prompts`는 원본 자료로부터 `.work/prompts.jsonl`을 만들고 제출한 [프롬프트](data/prompts.jsonl)와 바이트 단위로 비교합니다. 수집기는 기존 기록을 덮어쓰지 않으므로 다시 실행할 때는 새 `--out` 경로를 지정하세요. 새 CPU 기록을 GPU 재수집과 함께 평가하려면 위 GPU 환경을 준비하고 `CPU_REFERENCE=.work/cpu-run bash scripts/collect_gpu.sh`를 실행하세요.

</details>

## 입력 자료

[GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) © 2021 OpenAI ([MIT](data/LICENSE-GSM8K.txt)) · [MBPP](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl) Google Research ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). [입력 생성 코드](moe/prompts.py)가 학습용 자료에서 문제 또는 예시 코드를 선별하고 공백을 정리한 뒤 토큰화해 첫 24토큰을 저장합니다. 예시 코드는 실행하지 않습니다.

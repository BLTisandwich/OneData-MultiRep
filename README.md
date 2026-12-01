# MultiRep-OmniBench: Representation Matters More than Scale

KAIST AIC.30300 (Introduction to Large Language Models), Fall 2026, final project of Team 4:
Hyeonseok Lee, Zhao Yichen, Rajabboev Lazizbek.

One robot episode can be seen through many representations: camera images, depth, point clouds, a spoken instruction,
robot state, contact signals. We built **OmniBench**, a simulated manipulation benchmark that records all of them for every
episode, and use it to ask two questions about feeding non-text data to a language model:

- **Limited Track** — under a fixed trainable-parameter budget (2M) and a frozen LLM, does one encoder for one
  representation suffice, or do several small encoders fused together do better? Can a router run only the encoders a
  question needs?
- **Standard Track** (called *Regular Track* in the video) — with the representations fixed (13 shared encoder branches),
  how much does the LLM backbone matter, for understanding (QA) and for acting (end-effector prediction, closed-loop
  execution)?

Both tracks use the same 678 aligned episodes and the same splits.

## Repository

| folder | contents |
|---|---|
| [`data_generation/`](data_generation/) | the two Colab notebooks that generated the 800 episodes (PyBullet, Franka Panda), dataset design document |
| [`standard_track/`](standard_track/) | `omnibench` package: alignment, caches, episode QA, 13 encoder branches + LoRA backbones, EE head, assisted execution; configs, docs, measured results |
| [`limited_track/`](limited_track/) | frame-QA cache builder, budget-matched multi-representation adaptor + router (`multirep_robot.ipynb`), demo, measured results, demo videos |
| [`scripts/`](scripts/) | one-command steps to reproduce everything on a machine with one CUDA GPU (Slurm wrapper optional) |

Earlier prototypes and exploratory notebooks are kept on the `archive` branch.

## Results

All numbers are single-seed and come from the JSON files in `limited_track/results/` and `standard_track/results/`.

**Limited Track** — frame QA (6 question types, answer-balanced), frozen Qwen2.5-0.5B-Instruct, 2M trainable parameters
per setting. Exact-match accuracy per test split:

| setting | IID | compositional | visual OOD |
|---|---|---|---|
| blind (question only) | .30 | .28 | .24 |
| view only | .27 | .26 | .21 |
| speech only | .61 | .63 | .42 |
| proprio only | .72 | .48 | .61 |
| point only | .85 | .65 | .54 |
| view only (v2 encoder) | .90 | .57 | .24 |
| fusion: MLP | .98 | .82 | .74 |
| fusion: Q-Former | .98 | .78 | .76 |
| fusion: Q-Former, per-representation queries | **.99** | **.83** | **.76** |
| fusion: + relational fusion | .98 | .78 | .74 |

A router that reads only the question keeps the accuracy of the fused model (.987 vs .988, test IID) while running 27% of
the encoder parameters (1.5 representations per question, λ\* = 0.3 chosen on validation). Full tables:
[`limited_track/results/tables.md`](limited_track/results/tables.md).

**Standard Track** — 13 shared encoder branches, LoRA rank 16. Assisted execution over 209 held-out scenarios, and
QA-only accuracy (encoder-category macro) on 418 / 420 / 425 questions:

| backbone | execution track | execution (IID / comp. / visual OOD) | QA IID | QA comp. | QA visual OOD |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Joint-to-Action | 126/209 (88.4 / 55.7 / 37.1%) | 63.1 | 55.2 | 44.0 |
| Llama-3.2-1B-Instruct | Joint-to-Action | 105/209 (82.6 / 48.6 / 20.0%) | 70.9 | 56.3 | 35.7 |
| Qwen3.5-2B | Joint-to-Action | 130/209 (98.6 / 55.7 / 32.9%) | 67.7 | 58.4 | 53.7 |
| Llama-3.2-3B-Instruct | Action-only | 112/209 (95.7 / 52.9 / 12.9%) | 71.2 | 57.8 | 20.5 |
| Qwen3.5-4B | Joint-to-Action | 132/209 (97.1 / 55.7 / 37.1%) | 66.6 | 61.4 | 49.4 |

Llama models score highest on in-distribution QA but lowest under the visual shift; placement tasks and geometry /
time-series questions stay low for every backbone. The configurations share a recipe but differ in early stopping and
initialization history, so this is a descriptive comparison, not a controlled ranking. Qwen3.5's native vision tower is
not used: every backbone receives the same sensor tokens. Details: [`standard_track/docs/RESULTS.md`](standard_track/docs/RESULTS.md).

## Reproduce

Requirements: Linux, Python 3.11, one CUDA GPU (results were produced on an A100 40 GB; 24 GB works with smaller micro
batches), ~60 GB of disk, Hugging Face access to the base models (the Llama models are gated: `huggingface-cli login`).

```bash
bash scripts/setup_envs.sh                     # .venv-standard (transformers 5.3) and .venv-limited (transformers 4.57)
export DATA_ROOT=/path/to/omnibench_data       # data, caches and all outputs go here

# 1. data: the 800 raw episodes (or regenerate them with data_generation/)
LEE_TAR=<url|Drive id|.tar> LAZIZBEK_TAR=<url|Drive id|.tar> bash scripts/get_data.sh
# 2. alignment (800 -> 678 episodes), encoders and caches for the Standard Track
bash scripts/standard_prepare.sh               # MODEL=llama32_1b|qwen35_2b|llama32_3b|qwen35_4b for other backbones
# 3. Limited Track
bash scripts/limited_cache.sh                  # frame cache from the aligned episodes (CPU)
bash scripts/limited_sweep.sh                  # 21 budget-matched settings + router
bash scripts/limited_demo.sh                   # real-time QA demo videos
# 4. Standard Track (one backbone; QA-only, Action-only and Joint-to-Action)
bash scripts/standard_run.sh                   # or: bash scripts/standard_run.sh qa
```

`SMOKE=1` in front of any step runs a minimal version of every code path (minutes instead of hours). On a cluster, wrap a
step with `sbatch scripts/slurm/run.sbatch scripts/<step>.sh`. For a 24 GB GPU set `MICRO_QA=8 MICRO_EE=16` before
`standard_prepare.sh`; global batch sizes, and therefore the optimisation, stay the same.

| step | time on one A100 40 GB |
|---|---|
| alignment + Standard Track caches | CPU-bound, scales with `WORKERS` |
| Limited Track cache (CPU) | 1.4 min with 32 cores |
| Limited Track sweep (21 settings) + router | 1 h 46 min |
| Limited Track demo | about 4 min per split (7 episodes × 6 models) |
| Standard Track, Qwen2.5-0.5B: QA-only / Action-only / Joint-to-Action | 1 h 37 min / 3 h 44 min / 5 h 03 min |

## Compute, models and services

| item | used for |
|---|---|
| Google Colab (CPU runtime) + Google Drive | episode generation (two shards of 400) and transfer |
| GIST GPU cluster, 1 × NVIDIA A100-SXM4-40GB per job (Slurm, Singularity; Python 3.11.13, PyTorch 2.8.0+cu128) | Limited Track (cache, sweep, router, demo); Standard Track Qwen2.5-0.5B (alignment, all three tracks); about 13 GPU-hours |
| Ascend NPU cluster (16 devices for the Llama-3.2-1B and Qwen3.5-4B recipes; PyTorch 2.7.1, Transformers 5.3.0, PEFT 0.18.1) | Standard Track Llama-3.2-1B, Qwen3.5-2B, Llama-3.2-3B, Qwen3.5-4B |
| Hugging Face Hub | base models: Qwen/Qwen2.5-0.5B-Instruct, meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen3.5-2B, meta-llama/Llama-3.2-3B-Instruct, Qwen/Qwen3.5-4B; frozen encoders: torchvision ResNet18 (ImageNet), openai/whisper-tiny; our weights: `lhs0520/onedata-omnibench-qwen05b` (21 Limited Track adaptors + Standard Track Qwen2.5-0.5B checkpoints) |
| offline tools | PyBullet 3.2.7 (simulation), eSpeak NG (spoken instructions) |

No paid APIs and no experiment-tracking service were used. Configurations: `standard_track/configs/` (the 0.5B run is
`teammate_qwen25_05b_a100.yaml`; the 1B and 4B recipes are `llama32_1b_complete.yaml`, `qwen35_4b_complete.yaml`) and the
`CFG` cell of `limited_track/multirep_robot.ipynb` (15 epochs, batch 64, AdamW 5e-4 with a one-cycle schedule, 2M core
budget, seed 0).

## Limitations

- One seed per setting. Standard Track backbones differ in family, size and training history at the same time.
- Simulation only, with assisted grasping; tactile and impact-audio signals are simulator proxies; speech is synthesized.
- Frame questions are templated; in-distribution accuracy saturates. Visual-OOD colors never appear in training, so
  color questions there are unanswerable by construction.

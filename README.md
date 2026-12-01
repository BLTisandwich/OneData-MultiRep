# MultiRep-OmniBench — reproduction guide

KAIST AIC.30300 Fall 2026, Team 4 (Hyeonseok Lee, Zhao Yichen, Rajabboev Lazizbek).

This repository contains the code that produces every number, figure and demo video of our presentation, and the
commands to run it. It covers:

- **OmniBench data**: 800 simulated robot episodes, aligned to 678 that both tracks use.
- **Limited Track**: frame QA with a frozen Qwen2.5-0.5B and 2M-parameter multi-representation adaptors, plus a router.
- **Standard Track** (*Regular Track* in the video): five LLM backbones over 13 shared encoder branches. It covers
  episode QA, end-effector (EE) prediction and assisted execution.

## Repository layout

| path | what it is |
|---|---|
| `data_generation/` | Colab notebooks that generate the raw episodes (two shards of 400), dataset design document |
| `standard_track/` | `omnibench` Python package: alignment, caches, QA generation, training, evaluation, execution; `configs/`, `docs/`, measured `results/` |
| `limited_track/` | `omnibench_cache.ipynb` (frame cache), `multirep_robot.ipynb` (adaptors, router), `scripts/` (headless runners, demo), measured `results/`, `videos/` |
| `scripts/` | one shell script per step below; `env.sh` holds the shared settings; `slurm/run.sbatch` is an optional cluster wrapper |

The `archive` branch keeps earlier prototypes that are not needed for reproduction.

## 1. Requirements

- Linux with one CUDA GPU. The reported runs used an A100 40 GB; a 24 GB GPU works with smaller micro batches (see §4).
- Python 3.11, `git`, `curl`, `tar`, about 60 GB of free disk.
- Hugging Face access to the base models. The Llama models are gated: accept their license, then `huggingface-cli login`.
  Only the Standard Track runs with Llama need this.

## 2. Setup

```bash
git clone <this repository> && cd OneData-MultiRep
bash scripts/setup_envs.sh            # creates .venv-standard and .venv-limited
export DATA_ROOT=/path/to/omnibench_data
```

The two tracks pin different `transformers` versions (5.3 and 4.57), so they use separate environments. The scripts pick
them up automatically. To use other interpreters, set `PY_STANDARD` / `PY_LIMITED`. Every output goes under `DATA_ROOT`;
the repository itself is not written to, except the generated config `standard_track/configs/run_<model>.yaml`
(git-ignored).

## 3. Quick check of the training code

`SMOKE=1` shortens only the training and evaluation steps: a few updates on a subset, written to separate `*_smoke`
folders. The data steps (4.1, 4.2 and the first command of 4.3) always run in full. Prepare the data first, then check
every training path in minutes before starting runs that take hours:

```bash
bash scripts/get_data.sh && bash scripts/standard_prepare.sh && bash scripts/limited_cache.sh   # steps 4.1-4.3 (data)
SMOKE=1 bash scripts/standard_prepare.sh      # only adds the smoke config; existing data is reused
SMOKE=1 bash scripts/limited_sweep.sh         # 512 examples, 1 epoch, all 21 settings + router
SMOKE=1 bash scripts/limited_demo.sh
SMOKE=1 bash scripts/standard_run.sh qa       # 10 updates, then the QA evaluation
```

## 4. Full reproduction

Run the steps in this order. `scripts/run_all.sh` runs all of them in one go.

### 4.1 Raw episodes

```bash
LEE_TAR=<url | Google Drive file id | local .tar> LAZIZBEK_TAR=<...> bash scripts/get_data.sh
```

- **Output:** `$DATA_ROOT/raw/{Lee,Lazizbek}/episodes/T?_00??/` (400 + 400 episode folders, about 6 GB).
- **Alternative:** regenerate the episodes instead of downloading them. Run the two notebooks in `data_generation/` on
  Colab, then pack each shard into a tar with `data_generation/drive_to_tar.ipynb`.

### 4.2 Alignment and Standard Track data

```bash
bash scripts/standard_prepare.sh
```

- **What it does:**
  1. writes `standard_track/configs/run_qwen25_05b.yaml`;
  2. downloads the base model and the frozen encoders (ResNet18, Whisper-tiny);
  3. replays every episode to align it;
  4. builds the sensor caches and the episode QA.
- **Output:** `$DATA_ROOT/aligned/episodes/` (678 episodes), `pkg_cache/`, `pkg_static/`, `pkg_qa/`, `assets/`.
- **Time:** CPU-bound; the number of parallel workers is set by `WORKERS` (default 8).
- **Expected warning:** `dataset check` reports 4,449 QA items instead of the frozen snapshot's 4,469. QA regenerated
  from the raw shards differs by 20 items; episode membership is still checked exactly.
- **Options:**
  - `MODEL=llama32_1b|qwen35_2b|llama32_3b|qwen35_4b` prepares another backbone.
  - `MICRO_QA=8 MICRO_EE=16` sets micro batches for a 24 GB GPU. Global batches stay at QA 128 / EE 256, so the
    optimisation does not change.

The Limited Track also starts from `$DATA_ROOT/aligned`, so run this step first even if you only need the Limited
Track.

### 4.3 Limited Track

```bash
bash scripts/limited_cache.sh     # CPU, 1.4 min with 32 cores
bash scripts/limited_sweep.sh     # GPU, 1 h 46 min on one A100
bash scripts/limited_demo.sh      # GPU, about 4 min per test split
```

| step | output | holds |
|---|---|---|
| `limited_cache.sh` | `$DATA_ROOT/omni_v1_cache_aligned.pkl` (1.9 GB) | 7,200 train / 900 val / 900 per test split frame questions |
| `limited_sweep.sh` | `$DATA_ROOT/results/limited_track/results_omni_v1/*.json` | one file per setting (21 settings, 2M trainable parameters each) |
| | `$DATA_ROOT/results/limited_track/stages_robot.json` | router: subset scores, λ sweep, selected λ |
| | `$DATA_ROOT/results/limited_track/ckpt_robot/` | adaptor checkpoints |
| `limited_demo.sh` | `$DATA_ROOT/results/limited_track/demo_<split>/*.mp4` and a summary JSON | real-time QA demo videos |

To rebuild the tables from your run, copy the setting JSONs to `limited_track/results/runs/` and `stages_robot.json` to
`limited_track/results/router_stages.json`. Then run `python limited_track/make_tables.py`, which writes
`limited_track/results/tables.md`.

### 4.4 Standard Track

```bash
bash scripts/standard_run.sh                  # QA-only, Action-only and Joint-to-Action, one after another
bash scripts/standard_run.sh qa               # or a single track: qa | action | joint_action
```

- **Output:** `$DATA_ROOT/results/standard_track/<experiment>/` holds checkpoints, validation logs and metrics JSON
  (QA, offline EE, execution). Execution rollouts are under `.../rollouts/<episode>/`, each with `evaluation.json`
  and `model_execution.mp4`.
- **Time on one A100**, Qwen2.5-0.5B with micro batches 32 / 64:

  | QA-only | Action-only | Joint-to-Action |
  |---|---|---|
  | 1 h 37 min | 3 h 44 min | 5 h 03 min |

  These times include the full evaluation (209 execution scenarios per action track).

**Other backbones:** prepare (4.2) and run with the same `MODEL=`, e.g.
`MODEL=qwen35_2b bash scripts/standard_prepare.sh && MODEL=qwen35_2b bash scripts/standard_run.sh`.

**The exact 1B and 4B recipes:** these were run on 16 devices and use their own configs:

```bash
STD_CONFIG=$PWD/standard_track/configs/llama32_1b_complete.yaml DEVICES=16 bash scripts/standard_run.sh
```

Set the data paths in that config first: they are relative to `standard_track/`. See
`standard_track/docs/LLAMA1B.md` and `standard_track/docs/TRAINING.md`.

## 5. Check your run against the reported numbers

All runs are single-seed. Expect small differences on another GPU or with another library build.

| reported in the presentation | your run | reference file in this repository |
|---|---|---|
| Limited Track: accuracy per setting and split | `results_omni_v1/*.json` | `limited_track/results/runs/*.json`, `limited_track/results/tables.md` |
| Limited Track: router, .987 at 27% encoder cost (λ\* = 0.3) | `stages_robot.json` | `limited_track/results/router_stages.json` |
| Limited Track: demo accuracy per episode | `demo_<split>/` summary JSON | `limited_track/results/demo_summary*.json`, `limited_track/videos/` |
| Standard Track, Qwen2.5-0.5B: QA, EE, execution | `results/standard_track/...` metrics JSON | `standard_track/results/qwen25_05b_teammate.json` |
| Standard Track, other backbones | same, with `MODEL=` | `standard_track/results/selected_results.json`, `llama32_1b_completed.json`, `qwen35_4b_joint_action.json` |

How each metric is computed: `standard_track/docs/EVALUATION.md` (QA macro accuracy, EE error, execution success) and
`limited_track/README.md` (frame questions, router).

## 6. Settings reference

| variable | default | used by |
|---|---|---|
| `DATA_ROOT` | required | all steps |
| `SMOKE` | unset | `limited_sweep.sh`, `limited_demo.sh`, `standard_run.sh`: minimal run (`standard_prepare.sh`: writes the smoke config) |
| `MODEL` | `qwen25_05b` | `standard_prepare.sh`, `standard_run.sh` |
| `STD_CONFIG` | `standard_track/configs/run_<MODEL>.yaml` | `standard_prepare.sh`, `standard_run.sh` |
| `MICRO_QA`, `MICRO_EE` | 32, 64 | `standard_prepare.sh` (micro batches written into the config) |
| `DEVICES` | 1 | `standard_run.sh` |
| `WORKERS` | 8 | `standard_prepare.sh` |
| `SPLITS` | the three test splits | `limited_demo.sh` |
| `LEE_TAR`, `LAZIZBEK_TAR` | required by `get_data.sh` | `get_data.sh` |
| `PY_STANDARD`, `PY_LIMITED` | the two venvs | all steps |

Training hyperparameters live in the configs: `standard_track/configs/teammate_qwen25_05b.yaml` (the source of
`run_*.yaml`) and the `CFG` cell of `limited_track/multirep_robot.ipynb`.

**On a Slurm cluster:** wrap any step, e.g.
`DATA_ROOT=... sbatch --partition=<p> scripts/slurm/run.sbatch scripts/limited_sweep.sh`. The job inherits your
environment variables.

## 7. Environment used for the reported results

| resource | used for |
|---|---|
| Google Colab (CPU runtime), Google Drive | episode generation and transfer |
| GIST GPU cluster: 1 × NVIDIA A100-SXM4-40GB per job, Slurm + Singularity; Python 3.11.13, PyTorch 2.8.0+cu128, Transformers 4.57.3 (Limited) / 5.3.0 (Standard), PEFT 0.18.1 | Limited Track (all steps); Standard Track Qwen2.5-0.5B (alignment, all three tracks); about 13 GPU-hours |
| Ascend NPU cluster (16 devices for the Llama-3.2-1B and Qwen3.5-4B recipes); PyTorch 2.7.1, Transformers 5.3.0, PEFT 0.18.1 | Standard Track Llama-3.2-1B, Qwen3.5-2B, Llama-3.2-3B, Qwen3.5-4B |
| Hugging Face Hub | **base models:** Qwen/Qwen2.5-0.5B-Instruct, meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen3.5-2B, meta-llama/Llama-3.2-3B-Instruct, Qwen/Qwen3.5-4B. **Frozen encoders:** ResNet18 (torchvision, ImageNet), openai/whisper-tiny. **Our trained weights:** `lhs0520/onedata-omnibench-qwen05b` (21 Limited Track adaptors, Standard Track Qwen2.5-0.5B checkpoints) |
| Offline software | PyBullet 3.2.7 (simulation), eSpeak NG (spoken instructions), ffmpeg via imageio-ffmpeg (videos) |

We used no paid APIs and no experiment-tracking service.

## 8. Troubleshooting

- **`pip` builds pybullet from source (slow):** install a prebuilt wheel first with
  `pip install --only-binary :all: pybullet`, or use conda-forge.
- **Out of GPU memory in the Standard Track:** lower `MICRO_QA` / `MICRO_EE`, then rerun `standard_prepare.sh`. It
  rewrites the config; aligned episodes and caches that already exist are skipped (only the QA files are rebuilt).
- **A Llama model fails to download:** your Hugging Face account has not accepted the Llama 3.2 license, or you are not
  logged in.
- **`limited_cache.sh` cannot find episodes:** it reads `$DATA_ROOT/aligned`, which `standard_prepare.sh` writes.

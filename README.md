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
| `visualization/` | scripts for every figure and demo clip of the presentation, the Inter font (SIL OFL), and the generated `figures/` |
| `scripts/` | one shell script per reproduction step; `env.sh` holds the shared settings; `slurm/run.sbatch` is an optional cluster wrapper |

The `archive` branch keeps earlier prototypes that are not needed for reproduction.

## 1. Requirements

- Linux with one CUDA GPU. The reported runs used an A100 40 GB; a 24 GB GPU works with smaller micro batches (Step 3).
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

## 3. Reproduction

Four steps, in this order: (1) dataset, (2) Limited Track, (3) Standard Track, (4) visualization and demos.
`scripts/run_all.sh` runs all of them in one go. Before a long run, run each training step once with `SMOKE=1`. This
trains for a few updates on a subset and writes to separate `*_smoke` folders, so code-path problems show up in minutes.
Data steps have no smoke mode.

**What has been verified:**
- **Reported results:** the training and evaluation code (`standard_track/`, the two notebooks, `limited_track/scripts/`)
  is the version that produced them; it was only moved into this layout.
- **Shell scripts:** checked with a dry run in which a stub stands in for Python. The run confirmed that every step
  receives the right config, arguments and repository paths.
- **Figures:** `visualization/` was run and compared with the slides.

### Step 1 — Dataset (generation is optional)

**1a. Get the 800 raw episodes.** Download the two shards from Google Drive (about 6 GB in total):

```bash
bash scripts/get_data.sh
```

| shard | tasks | link |
|---|---|---|
| `Lee.tar` | T1, T3, T5, T8 | https://drive.google.com/file/d/1zsm-UuLovJfIR4_LxqJ7f0Q9VcLFNZZX/view?usp=sharing |
| `Lazizbek.tar` | T2, T4, T6, T7 | https://drive.google.com/file/d/1DJtEeGLXfFq6eiiNVe_dj_ji4b207h1c/view?usp=sharing |

The script uses these links by default. `LEE_TAR` / `LAZIZBEK_TAR` replace them with another link, a Drive file id or a
local `.tar`.

- **Output:** `$DATA_ROOT/raw/{Lee,Lazizbek}/episodes/T?_00??/`, 400 + 400 episode folders.
- **Optional, instead of downloading:** regenerate the episodes. Run the two notebooks in
  [`data_generation/`](data_generation/) on Colab (CPU runtime): `OneData_OmniBench_Lee_400_GDrive.ipynb` for
  T1/T3/T5/T8 and `OneData_OmniBench_Lazizbek_400_GDrive.ipynb` for T2/T4/T6/T7. Pack each shard with
  `drive_to_tar.ipynb`, then pass the local `.tar` paths to `get_data.sh`.

**1b. Align.** This step is shared by both tracks:

```bash
bash scripts/align.sh
```

- **What it does:** replays every raw episode in the simulator and keeps the 678 reference episodes (train 418 / val 66 /
  test IID 61 / compositional 67 / visual OOD 66).
- **Output:** `$DATA_ROOT/aligned/episodes/`.
- **Time:** CPU only; the number of parallel workers is set by `WORKERS` (default 8). Episodes that are already aligned
  are skipped.

### Step 2 — Limited Track

Frozen Qwen2.5-0.5B-Instruct, 21 settings with 2M trainable parameters each, then the router.

```bash
bash scripts/limited_cache.sh               # frame cache from the aligned episodes (CPU, 1.4 min with 32 cores)
SMOKE=1 bash scripts/limited_sweep.sh       # optional quick check: 512 examples, 1 epoch
bash scripts/limited_sweep.sh               # 21 settings + router (GPU, 1 h 46 min on one A100)
```

| step | output | holds |
|---|---|---|
| `limited_cache.sh` | `$DATA_ROOT/omni_v1_cache_aligned.pkl` (1.9 GB) | 7,200 train / 900 val / 900 per test split frame questions |
| `limited_sweep.sh` | `$DATA_ROOT/results/limited_track/results_omni_v1/*.json` | one file per setting: accuracy per question and split, parameter counts |
| | `$DATA_ROOT/results/limited_track/stages_robot.json` | router: subset scores, λ sweep, selected λ |
| | `$DATA_ROOT/results/limited_track/ckpt_robot/` | adaptor checkpoints (used by the demo in Step 4) |

**Check against the reported numbers:**

| your run | reference file in this repository |
|---|---|
| `results_omni_v1/*.json` | `limited_track/results/runs/*.json` |
| `stages_robot.json` | `limited_track/results/router_stages.json` (λ\* = 0.3, .987 accuracy at 27% encoder cost) |

### Step 3 — Standard Track

Five backbones over 13 shared encoder branches. Each backbone has three training tracks: QA-only, Action-only and
Joint-to-Action. Evaluation covers episode QA, offline EE prediction and assisted execution.

```bash
bash scripts/standard_prepare.sh            # config, base model + frozen encoders, sensor caches, episode QA
SMOKE=1 bash scripts/standard_prepare.sh && SMOKE=1 bash scripts/standard_run.sh qa    # optional quick check
bash scripts/standard_run.sh                # QA-only, Action-only, Joint-to-Action (or one: qa | action | joint_action)
```

- **`standard_prepare.sh`:**
  - Writes `standard_track/configs/run_qwen25_05b.yaml` (git-ignored).
  - Downloads Qwen2.5-0.5B-Instruct, ResNet18 and Whisper-tiny.
  - Builds `pkg_cache/`, `pkg_static/` and `pkg_qa/` under `$DATA_ROOT`.
  - **Expected warning:** `dataset check` reports 4,449 QA items instead of the frozen snapshot's 4,469. QA regenerated
    from the raw shards differs by 20 items; episode membership is still checked exactly.
- **`standard_run.sh` output:** `$DATA_ROOT/results/standard_track/<experiment>/` holds checkpoints, validation logs and
  metrics JSON (QA, offline EE, execution). Execution rollouts are under `.../rollouts/<episode>/`.
- **Time on one A100**, Qwen2.5-0.5B with micro batches 32 / 64. These times include the full evaluation (209
  execution scenarios per action track):

  | QA-only | Action-only | Joint-to-Action |
  |---|---|---|
  | 1 h 37 min | 3 h 44 min | 5 h 03 min |

- **Other backbones:** set the same `MODEL=` for both scripts, e.g.
  `MODEL=qwen35_2b bash scripts/standard_prepare.sh && MODEL=qwen35_2b bash scripts/standard_run.sh`.
  Choices: `llama32_1b`, `qwen35_2b`, `llama32_3b`, `qwen35_4b`.
- **The exact 1B and 4B recipes:** these were run on 16 devices and use their own configs, e.g.
  `STD_CONFIG=$PWD/standard_track/configs/llama32_1b_complete.yaml DEVICES=16 bash scripts/standard_run.sh`. Set the
  data paths in that config first: they are relative to `standard_track/`. See `standard_track/docs/LLAMA1B.md`.
- **Smaller GPU:** `MICRO_QA=8 MICRO_EE=16 bash scripts/standard_prepare.sh` fits a 24 GB GPU. Global batches stay at
  QA 128 / EE 256, so the optimisation does not change.

**Check against the reported numbers:**

| your run | reference file in this repository |
|---|---|
| `results/standard_track/...` metrics JSON, Qwen2.5-0.5B | `standard_track/results/qwen25_05b_teammate.json` |
| the same, with `MODEL=` | `standard_track/results/selected_results.json`, `llama32_1b_completed.json`, `qwen35_4b_joint_action.json` |

How each metric is computed: [`standard_track/docs/EVALUATION.md`](standard_track/docs/EVALUATION.md).

### Step 4 — Visualization and demos

```bash
bash scripts/limited_demo.sh                # Limited Track real-time QA demo videos (GPU, about 4 min per test split)
python limited_track/make_tables.py         # Limited Track result tables -> limited_track/results/tables.md
bash scripts/figures.sh                     # every figure and demo clip of the presentation (CPU, a few minutes)
```

**Presentation figures** (`visualization/`, output in `visualization/figures/<section>/`). Most figures read only
the result files committed in this repository. Three of them also need `DATA_ROOT`:

- slides 7–8 read the raw episodes `T1_0000` and `T7_0001` (Step 1);
- slide 23 reads the Standard Track rollouts of `T8_0070` and `T8_0090` (Step 3, Joint-to-Action). Set `ROLLOUTS` to
  that run's folder if it is not under `$DATA_ROOT/results/standard_track`.

Without these inputs, the script skips those figures and says so.

| slide | script | output | reads |
|---|---|---|---|
| 4–5 motivation | `fig_motivation.py` | `1_motivation/*.png` | nothing (procedural mug) |
| 7 tasks, 8 representations, 9 test splits | `fig_benchmark.py` | `2_benchmark/tasks_front_camera.png`, `available_representations.png`, `test_splits_T1.png` | `limited_track/videos/`, raw `T1_0000`, `T7_0001` |
| 10 evaluation protocols | `fig_protocols.py` | `2_benchmark/protocols_overview.png`, `protocols/*.png` | nothing |
| 11 tracks | `fig_tracks.py` | `2_benchmark/tracks_overview.png` | nothing |
| 15 Limited Track architecture | `fig_limited_arch.py` | `3_limited_track/architecture_limited.png` | nothing (numbers from `limited_track/results/runs/`) |
| 16 real-time QA demo | `demo_videos.py` | `3_limited_track/demo_T6_0080_compositional_half_speed.mp4`, `_last_frame.png` | `limited_track/videos/` |
| 17 Limited Track results | `fig_limited_results.py` | `3_limited_track/single_rep_per_question.png`, `results_fusion_vs_single.png` | `limited_track/results/runs/` |
| 18 router | `fig_router.py` | `3_limited_track/router_savings.png` | `limited_track/results/router_stages.json` |
| 22 Standard Track architecture | `fig_standard_arch.py` | `4_standard_track/architecture_standard.png` | nothing |
| 23 execution demo | `demo_videos.py` | `4_standard_track/demo_T8_iid_vs_visual_ood.mp4`, `_still.png` | Standard Track rollouts |
| 24–25 Standard Track results | `fig_standard_results.py` | `4_standard_track/qa_by_split.png`, `ee_by_split.png`, `execution_by_split.png`, `qa_by_branch.png` | `standard_track/results/` |

**Other outputs of the earlier steps:**

| output | how it is made | reference in this repository |
|---|---|---|
| real-time QA demo videos: the routed fusion model vs. blind and single-representation models, answering six questions per frame | `limited_demo.sh` → `$DATA_ROOT/results/limited_track/demo_<split>/*.mp4`, `demo_summary.json`, key-frame PNGs | `limited_track/videos/<split>/`, `limited_track/results/demo_summary*.json`, `limited_track/figures/` |
| router frontier and subset-robustness figures | written by `limited_sweep.sh` to `$DATA_ROOT/results/limited_track/` as `fig_robot_router_frontier.png`, `fig_robot_robustness.png` | `limited_track/figures/router_frontier.png`, `router_subset_robustness.png` |
| Limited Track tables (settings × splits, router, demo accuracy, question shortcuts) | `make_tables.py`, which reads `limited_track/results/` | `limited_track/results/tables.md` |
| assisted-execution videos of the Standard Track models | written by `standard_run.sh`: `.../rollouts/<episode>/model_execution.mp4`, `evaluation.json` gives success | — |

`make_tables.py` reads the JSON files in `limited_track/results/`. To tabulate your own run, first copy
`results_omni_v1/*.json` to `limited_track/results/runs/` and `stages_robot.json` to
`limited_track/results/router_stages.json`.

## 4. Settings reference

| variable | default | used by |
|---|---|---|
| `DATA_ROOT` | required | all steps |
| `SMOKE` | unset | `limited_sweep.sh`, `limited_demo.sh`, `standard_run.sh`: minimal run (`standard_prepare.sh`: writes the smoke config) |
| `MODEL` | `qwen25_05b` | `align.sh`, `standard_prepare.sh`, `standard_run.sh` |
| `STD_CONFIG` | `standard_track/configs/run_<MODEL>.yaml` | `standard_prepare.sh`, `standard_run.sh` |
| `MICRO_QA`, `MICRO_EE` | 32, 64 | `standard_prepare.sh` (micro batches written into the config) |
| `DEVICES` | 1 | `standard_run.sh` |
| `WORKERS` | 8 | `align.sh`, `standard_prepare.sh` |
| `SPLITS` | the three test splits | `limited_demo.sh` |
| `LEE_TAR`, `LAZIZBEK_TAR` | the two Google Drive links | `get_data.sh` |
| `PY_STANDARD`, `PY_LIMITED` | the two venvs | all steps |

Training hyperparameters live in the configs: `standard_track/configs/teammate_qwen25_05b.yaml` (the source of
`run_*.yaml`) and the `CFG` cell of `limited_track/multirep_robot.ipynb`.

**On a Slurm cluster:** wrap any step, e.g.
`DATA_ROOT=... sbatch --partition=<p> scripts/slurm/run.sbatch scripts/limited_sweep.sh`. The job inherits your
environment variables.

## 5. Environment used for the reported results

| resource | used for |
|---|---|
| Google Colab (CPU runtime), Google Drive | episode generation and transfer |
| GIST GPU cluster: 1 × NVIDIA A100-SXM4-40GB per job, Slurm + Singularity; Python 3.11.13, PyTorch 2.8.0+cu128, Transformers 4.57.3 (Limited) / 5.3.0 (Standard), PEFT 0.18.1 | Limited Track (all steps); Standard Track Qwen2.5-0.5B (alignment, all three tracks); about 13 GPU-hours |
| Ascend NPU cluster (16 devices for the Llama-3.2-1B and Qwen3.5-4B recipes); PyTorch 2.7.1, Transformers 5.3.0, PEFT 0.18.1 | Standard Track Llama-3.2-1B, Qwen3.5-2B, Llama-3.2-3B, Qwen3.5-4B |
| Hugging Face Hub | **base models:** Qwen/Qwen2.5-0.5B-Instruct, meta-llama/Llama-3.2-1B-Instruct, Qwen/Qwen3.5-2B, meta-llama/Llama-3.2-3B-Instruct, Qwen/Qwen3.5-4B. **Frozen encoders:** ResNet18 (torchvision, ImageNet), openai/whisper-tiny. Our trained weights are not distributed; Steps 2–3 retrain them. |
| Offline software | PyBullet 3.2.7 (simulation), eSpeak NG (spoken instructions), ffmpeg via imageio-ffmpeg (videos) |

We used no paid APIs and no experiment-tracking service.

## 6. Troubleshooting

- **`pip` builds pybullet from source (slow):** install a prebuilt wheel first with
  `pip install --only-binary :all: pybullet`, or use conda-forge.
- **Out of GPU memory in the Standard Track:** lower `MICRO_QA` / `MICRO_EE`, then rerun `standard_prepare.sh`. It
  rewrites the config; aligned episodes and caches that already exist are skipped (only the QA files are rebuilt).
- **A Llama model fails to download:** your Hugging Face account has not accepted the Llama 3.2 license, or you are not
  logged in.
- **`limited_cache.sh` cannot find episodes:** it reads `$DATA_ROOT/aligned`, which `align.sh` writes (Step 1b).

## 7. References

**Language models**

1. Qwen Team. Qwen2.5-0.5B-Instruct. Hugging Face model card, 2024.
2. Qwen Team. Qwen3.5-2B and Qwen3.5-4B. Hugging Face model cards, 2026.
3. Meta. Llama 3.2 1B and 3B Instruct. Model card, 2024.
4. E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.

**Encoders and fusion**

5. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.
6. A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. ICML, 2023.
7. C. R. Qi, H. Su, K. Mo, L. J. Guibas. PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation. CVPR, 2017.
8. K. Xu, W. Hu, J. Leskovec, S. Jegelka. How Powerful are Graph Neural Networks? ICLR, 2019.
9. J. Li, D. Li, S. Savarese, S. Hoi. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ICML, 2023.
10. W. Dai et al. InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning. NeurIPS, 2023.
11. R. Liu et al. An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution. NeurIPS, 2018.
12. Z. Liu et al. A ConvNet for the 2020s. CVPR, 2022.
13. H. Zhao, L. Jiang, J. Jia, P. Torr, V. Koltun. Point Transformer. ICCV, 2021.

**Training multiple representations**

14. N. Neverova, C. Wolf, G. Taylor, F. Nebout. ModDrop: Adaptive Multi-modal Gesture Recognition. IEEE TPAMI, 2016.
15. W. Wang, D. Tran, M. Feiszli. What Makes Training Multi-Modal Classification Networks Hard? CVPR, 2020.
16. X. Peng, Y. Wei, A. Deng, D. Wang, D. Hu. Balanced Multimodal Learning via On-the-fly Gradient Modulation. CVPR, 2022.
17. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR, 2019.
18. L. N. Smith, N. Topin. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. Proc. SPIE 11006, 2019.

**Simulation and tools**

19. E. Coumans, Y. Bai. PyBullet, a Python Module for Physics Simulation for Games, Robotics and Machine Learning. Software, 2016–2021.
20. eSpeak NG Text-to-Speech. Software.
21. Inter typeface, The Inter Project Authors (SIL Open Font License 1.1), used for the figures.

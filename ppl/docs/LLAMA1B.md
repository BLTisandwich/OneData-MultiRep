# Completed Llama-3.2-1B-Instruct run

The completed experiment uses the official `meta-llama/Llama-3.2-1B-Instruct` repository at revision `9213176726f574b556790deb65791e0c5aa438b6`. The model shares the same external sensory encoders as the other backbones. No native visual model or oracle control inputs are added.

## Recipe and selection

| Phase | Completed update | Selected update | Objective / global batch |
|---|---:|---:|---|
| QA-only | 1,600 | 1,100 | QA / 128 |
| Action-only | 6,600 | 5,800 | EE / 256 |
| Joint representation, internal stage | 1,600 | 1,100 | EE 256 + QA 128; validation QA CE selects the representation |
| Action specialization | 4,900 | 4,800 | EE / 512; QA retention monitored only |

All phases use 16 devices, seed 42, rank-16 LoRA, the existing 16-frame causal EE history and 16 QA tokens per sensor branch. QA uses a per-device micro batch of 4; validation batches are 8. The action-specialization stage uses 32 examples per device, versus 16 in Action-only. The learning rates, validation schedule, convergence rules and sensory/label visibility match the prior pipeline. The pure joint stage is internal to Joint-to-Action and is not an additional public result.

Every phase stops by the configured validation patience and retains the best checkpoint, not necessarily the last update. The same 418 training episodes and 209 execution-test scenarios are used. T7 is train-only. The execution success definition retains required release checks and treats penetration as diagnostic only.

## Results

| Assisted execution | Overall | IID | Compositional | Visual OOD |
|---|---:|---:|---:|---:|
| Action-only | 92/209 (44.0%) | 60/69 (87.0%) | 30/70 (42.9%) | 2/70 (2.9%) |
| Joint-to-Action | 105/209 (50.2%) | 57/69 (82.6%) | 34/70 (48.6%) | 14/70 (20.0%) |

Both execution configurations evaluated all 209 episodes with zero runtime errors. The batch and training histories differ, so the comparison does not isolate a causal effect of joint learning.

| Full-observation QA macro accuracy | IID | Compositional | Visual OOD |
|---|---:|---:|---:|
| QA-only checkpoint | 70.9% | 56.3% | 35.7% |
| Final Joint-to-Action checkpoint | 47.0% | 48.8% | 20.8% |

The two QA rows use different weights. The second measures retention after action specialization. Full category counts, confidence intervals, numerical metrics, feature controls and modality removals are in `results/llama32_1b_completed.json`. Per-task comparisons with the prior three backbones are in `docs/RESULTS.md`.

## Portable launch

Configure shared data/encoder paths in `configs/llama32_1b_complete.yaml`, obtain authorized access to the gated model, then run from the repository root:

```bash
python -m omnibench --config configs/llama32_1b_complete.yaml fetch --encoders
python -m omnibench --config configs/llama32_1b_complete.yaml dataset check
python -m omnibench --config configs/llama32_1b_complete.yaml doctor
bash scripts/run_llama1b.sh
```

The config pins the completed model revision. `fetch` respects that revision and standard local Hugging Face authentication. It does not embed credentials. Existing authorized local weights can be selected with the model entry's `path` instead.

The shell wrapper runs all three public tracks on 16 visible devices. The portable runner stores checkpoints, logs and evaluation under configured output paths. A standard CLI equivalent is:

```bash
python -m omnibench --config configs/llama32_1b_complete.yaml run --devices 16 --tracks action qa joint_action
```

The historical measurements come from the completed Ascend production pipeline. This delivery merges the equivalent configurable training/evaluation implementation, selected measurements and recipe; it does not bundle model weights, observations, raw logs or failed/tuning runs, and does not claim bit-identical results on another backend.

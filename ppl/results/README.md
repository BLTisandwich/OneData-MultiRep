# Included measurements

- `selected_results.json`: selected completed configurations for the four backbones, including Qwen3.5-4B Action-only and completed Joint-to-Action. Each profile includes split/task execution counts, checkpoint hashes and separately identified QA-only results.
- `llama32_1b_completed.json`: completed Llama1B Action-only, QA-only and Joint-to-Action aggregates, pinned model revision, selected checkpoints, training phases and split/task results.
- `qwen35_4b_joint_action.json`: the completed final 4B checkpoint, with actual assisted execution, offline EE, same-checkpoint QA retention, feature interventions and inference-time modality ablations.
- `qwen25_05b_teammate.json`: the Qwen2.5-0.5B teammate run of all three tracks (QA-only, Action-only, Joint-to-Action) with execution per split and task, offline EE, QA conditions, interventions, checkpoint hashes, hardware and the documented differences from the snapshot recipe.

Llama1B Action-only achieves 92/209 (44.0%); Joint-to-Action achieves 105/209 (50.2%): 57/69 IID, 34/70 compositional and 14/70 visual OOD.

The final 4B Joint-to-Action execution result is 132/209 (63.2%): 67/69 IID, 39/70 compositional and 26/70 visual OOD. All 209 scenarios were evaluated. Per-task results and confidence intervals are retained. These are aggregate measurements; observations, gold-question rows, model weights and training logs are not included.

Read `docs/RESULTS.md` for training provenance, metric definitions and comparison limits. The README QA-only column and execution column are separate checkpoints, whereas the retention metrics in the detailed final-checkpoint JSON use the execution checkpoint itself.

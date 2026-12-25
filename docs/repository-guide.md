# Experiment guide

The versioned [release](../releases/v1.0/README.md) records the model identity and file checksums. The [training report](training-report.md) explains why this checkpoint was selected. A reader interested only in inference can start with the [hosted worker example](../examples/check_reservation.py).

## Follow a timeout through the project

| Question | Entry point |
|---|---|
| What counts as a successful recovery? | [Workflow simulator](../src/agentforge/holdout_workflow.py) |
| How are tool calls parsed? | [Call parser](../src/agentforge/tool_calls.py) |
| How does the project distinguish ambiguity from a missing record? | [Decision fixture](../src/agentforge/holdout_choice.py) |
| Which examples entered SFT? | [Curation](../scripts/data/curate_m6_v3.py) and [mixture notes](../results/m6c-data/final-mixture.md) |
| Where did preference pairs come from? | [Preference construction](../scripts/data/m7_prepare.py) |
| What generated online experience? | [GRPO rollouts](../scripts/training/m8_rollout.py) and [training loop](../scripts/training/train_grpo.py) |
| How were the two workflow comparisons matched? | [Paired checker](../scripts/kaggle/kaggle_m8_pairs.py) |
| What changed for ambiguous requests? | [Decision audit](../scripts/evaluation/m8_decision_audit.py) and [transitions](../results/m8-full/decision.json) |
| How were merged weights checked? | [Merge and reload](../scripts/kaggle/kaggle_merge_m8.py) |

## Reading the experiments

M5 establishes the matched baseline. M6 includes several SFT attempts and the selected v3 checkpoint. M7 adds preference training. M8 includes both an SFT-only pilot and the final DPO-initialized policy. Use the latter for v1.0 comparisons. Paths with a milestone number are preserved because the original run scripts and manifests refer to them.

The Kaggle runners expect private input mounts, pinned snapshots and in some cases an injected source bundle. The archive is an audit record. Running a downloaded supervisor script alone will not recreate a training job.

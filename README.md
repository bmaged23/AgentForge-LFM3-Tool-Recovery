# AgentForge · Tool Recovery

**LFM3-1.7B**  /  [Model weights](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0)  /  [Quickstart](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0#quickstart)  /  [Validation](results/m8-full/validation.md)

A 1.7B-parameter model for recovering from failed tool calls. The project tests whether an agent can resolve uncertain state after a timeout, correct arguments, verify completion and stop when an action is denied.

**Model release · v1.0 · merged FP32 Safetensors**
[Training report](docs/training-report.md) · [Model card](docs/model-card.md) · [Release manifest](releases/v1.0/release.json) · [Experiment guide](docs/repository-guide.md)

![Strict tool recovery outcomes](docs/assets/recovery.svg)

## Results

| Evaluation | Base | SFT v3 | + DPO | + GRPO |
|---|---:|---:|---:|---:|
| Recovery | 192/480 | 433/480 | 450/480 | **458/480** |
| BFCL sample | 435/500 | 431/500 | 432/500 | 432/500 |
| Workflow transfer | — | 69/132 | 78/132 | **89/132** |
| Ambiguous requests within recovery | — | **19/24** | 13/24 | 12/24 |

Recovery rose from 40.00% to 95.42%. The final model passed three fewer BFCL cases than the base model. The transfer test changed tool names, domains and seeds within the same simulator. These are single-run project evaluations on reused task patterns.

**Deployment limit.** On 11 of 24 ambiguous requests the model called a lookup tool before resolving the ambiguity. Require an unambiguous record identifier and scope in the application before executing a lookup.

## Try a timeout scenario

The [hosted example](examples/check_reservation.py) loads the versioned model and supplies one read-only tool. It prints a proposed status lookup without sending a request. Run it on a worker with PyTorch and Transformers 5.24.0.

```bash
python examples/check_reservation.py
```

## How the release was built

1. Fine-tune [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) with LoRA on a curated mixture of recovery and general tool-use examples. Select SFT v3 step 600.
2. Train with 210 preference pairs and continue the resulting adapter with eight GRPO updates.
3. Replay saved trajectories, verify official BFCL scoring and compare matched workflow outcomes. Merge into the pinned base model and verify the saved tokenizer and weights.

The original blueprint proposed independent branches. The final run continued from DPO after a separate SFT-only GRPO pilot tied its reference.

## Repository guide

- [Training report and evidence](docs/training-report.md) explains checkpoint selection, evaluation limits and the decision regression.
- [Release instructions](releases/v1.0/README.md) identify the exact published artifact and verification procedure.
- [Source](src/agentforge) contains simulators, scoring and model integration. [Scripts](scripts) and [configs](configs) contain training and evaluation settings.

The project used Kaggle for training and evaluation. Private inputs, credentials and model weights stay outside Git. The development lockfile covers local tooling. Kaggle package versions are recorded separately.

## Development

Use Python 3.11 or later and uv for the simulator and unit tests.

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

The inference example additionally requires PyTorch and Transformers 5.24.0. Training runners expect private input bundles and Kaggle mounts. This public snapshot contains the core implementation and aggregate evidence. It excludes the original training and evaluation datasets.

## Model license

The [LFM Open License v1.0](releases/v1.0/LICENSE) and [modification notice](releases/v1.0/NOTICE) accompany the model. Review the commercial-use terms in section 5 before deployment.

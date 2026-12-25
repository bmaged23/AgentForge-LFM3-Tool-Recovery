[![AgentForge · LFM3 Tool Recovery · 1.7B · Open the Hugging Face model card](docs/assets/model.svg)](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0)

<p align="center">
  <a href="https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"><strong>🤗 Model card</strong></a> ·
  <a href="https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0/tree/v1.0">Weights</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="docs/training-report.md">Training report</a> ·
  <a href="https://github.com/bmaged23/AgentForge-LFM3-Tool-Recovery/releases/tag/v1.0">Release</a>
</p>

# AgentForge · Tool recovery for LFM3

A reservation request times out. The server might have accepted it, and retrying could create a duplicate. **What should the agent do next?**

AgentForge fine-tunes [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) to check state, repair tool arguments, verify completion and stop when an action is denied. On 480 simulated recovery trials, the released checkpoint passed **458**, up from **192** for the base model.

| Recovery | Workflow transfer | BFCL sample | Ambiguous requests |
|:---:|:---:|:---:|:---:|
| **95.42%** | **67.42%** | **86.40%** | **50.00%** |
| 458 of 480 | 89 of 132 | 432 of 500 | 12 of 24 |

The strongest gains came from argument correction and state tracking. The main weakness is knowing when to ask for clarification.

## Quickstart

The [v1.0 Hugging Face snapshot](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0/tree/v1.0) contains the complete **FP32 Safetensors** model, tokenizer and chat template. The adapter is already merged. No additional adapter or remote Python code is required.

On a hosted worker with PyTorch installed, run the [read-only example](examples/check_reservation.py).

```bash
git clone https://github.com/bmaged23/AgentForge-LFM3-Tool-Recovery.git
cd AgentForge-LFM3-Tool-Recovery
python -m pip install "transformers==5.24.0"
python examples/check_reservation.py
```

The example provides a single tool, `reservation_status`, and prints the proposed call for reservation key `R-42`. It never sends a request to a reservation service.

<details>
<summary><strong>Load the pinned model in Python</strong></summary>

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"
tokenizer = AutoTokenizer.from_pretrained(repo, revision="v1.0", trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    repo, revision="v1.0", dtype=torch.float32, trust_remote_code=False
).eval()
```

Use the supplied chat template with `enable_thinking=False` to match the evaluation setting. The [model card](docs/model-card.md) shows how to pass tool definitions and decode a response.

</details>

## Evaluation

Each column continues training from the previous checkpoint. A dash means the base model was not evaluated on that test.

| Matched test | Base | SFT v3 | + DPO | + GRPO |
|---|---:|---:|---:|---:|
| Recovery | 192/480 | 433/480 | 450/480 | **458/480** |
| Workflow transfer | — | 69/132 | 78/132 | **89/132** |
| BFCL single-turn sample | **435/500** | 431/500 | 432/500 | 432/500 |
| Ambiguous requests within recovery | — | **19/24** | 13/24 | 12/24 |

### Where did recovery improve?

![Recovery passes by stage. Stateful rose from 10 to 94, arguments from 4 to 96, verification from 72 to 96, workflow from 85 to 88 and decision from 21 to 84. Each row has 96 trials.](docs/assets/pools.svg)

The aggregate score hides a workflow regression. Supervised training raised total recovery but dropped workflow success from 85 to 56. Preference training recovered 23 cases. GRPO then fixed nine more workflows and lost one decision case, a net gain of eight.

[Per-task results](docs/training-report.md#matched-evaluation) · [Paired DPO and GRPO outcomes](results/m8-full/paired.json)

### Does recovery transfer to new tools?

![Timeout success before reservation rose from 20 to 25 to 32 out of 48. After reservation it rose from 14 to 18 to 22.](docs/assets/timeouts.svg)

The transfer test changed tool names, domains and seeds within the same simulator. **All 11 additional passes over DPO came from timeouts.** GRPO lost no previously passing cases and made no duplicate commits. It still missed 42 of 96 timeout trials. All three trained checkpoints passed 35 of 36 denial and rate-limit controls.

[Transfer results](results/m8-full/transfer.json) · [Scenario definitions](scripts/m8_transfer.py) · [Paired checker](scripts/kaggle_m8_pairs.py)

### What changed in general function calling?

![Change from the base model per 100 cases. Simple Python minus 3, multiple unchanged, parallel minus 8, parallel multiple minus 4, irrelevance plus 12.](docs/assets/bfcl.svg)

On this sample of the Berkeley Function Calling Leaderboard (BFCL), the release passed three fewer cases than the base model. It improved at declining irrelevant tools and lost ground on parallel calls. The official checker gave DPO and GRPO identical outcomes on all 500 cases.

[Base scores](results/m8-full/bfcl-base.json) · [Release scores](results/m8-full/compare_report.json) · [Chart source](docs/plot_evaluations.py)

### When should the agent ask for clarification?

> [!WARNING]
> The release made 11 unjustified lookups and requested the wrong field once in 24 ambiguous cases. Require a unique record and scope before dispatching a tool. If two sites share a permit code, ask the user which site they mean.

All three trained checkpoints passed the other 72 decision cases. If clarification is central to your application, compare against SFT v3 before choosing a checkpoint.

[Decision audit](results/m8-full/decision.json) · [Scoring rules](src/agentforge/holdout_choice.py)

### How to interpret the scores

The results describe a single replicate on reused task patterns. The BFCL sample is a project evaluation, not a leaderboard submission. CPU replay checked saved outputs against frozen cases. The benchmark scores come from adapter inference. The merged model passed a separate three-prompt comparison with a maximum absolute logit difference of 0.000092 after reload.

## Training

| Stage | Data | Selected checkpoint | Implementation |
|---|---|---|---|
| Supervised fine-tuning (SFT) | 7,019 training examples | LoRA step 600 | [Trainer](scripts/train_sft.py) · [Config](configs/m6_sft_v3.toml) |
| Direct preference optimization (DPO) | 210 preference pairs | 28 updates from SFT | [Trainer](scripts/train_dpo.py) · [Config](configs/m7_dpo.toml) |
| Group relative policy optimization (GRPO) | 140 simulated rollouts | 8 updates from DPO | [Trainer](scripts/train_grpo.py) · [Config](configs/m8_grpo_dpo.toml) |

A separate GRPO pilot started from SFT and tied its reference on the 24-case development test. The released checkpoint follows the sequential path above. See the [training report](docs/training-report.md) for the selection rationale.

## Explore the repository

| Goal | Start here |
|---|---|
| Trace one simulated failure | [Experiment guide](docs/repository-guide.md) · [Workflow simulator](src/agentforge/holdout_workflow.py) |
| Inspect the evaluation | [Validation](results/m8-full/validation.md) · [Scoring replay](scripts/kaggle_replay_m8.py) |
| Verify the download | [Release instructions](releases/v1.0/README.md) · [SHA-256 checksums](releases/v1.0/SHA256SUMS) |
| Check model provenance | [Manifest](releases/v1.0/release.json) · [Merge script](scripts/kaggle_merge_m8.py) |

For the simulator and unit tests, use Python 3.11 or later with uv.

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

Kaggle hosted training and evaluation. The public repository contains the implementation and aggregate results. Reproducing the full runs requires private input bundles and frozen evaluation records.

## Model license

The [LFM Open License v1.0](releases/v1.0/LICENSE) and [modification notice](releases/v1.0/NOTICE) accompany the model. Review the commercial-use terms in section 5 before deployment.

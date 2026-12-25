![AgentForge · Tool recovery for LFM3 1.7B](docs/assets/agentforge.svg)

<p align="center">
  <a href="https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"><img width="32%" src="docs/assets/cards/huggingface.svg" alt="Hugging Face model card and weights"></a>
  <a href="docs/training-report.md"><img width="32%" src="docs/assets/cards/report.svg" alt="Training report and evaluation"></a>
  <a href="https://github.com/bmaged23/AgentForge-LFM3-Tool-Recovery/releases/tag/v1.0"><img width="32%" src="docs/assets/cards/release.svg" alt="Release v1.0"></a>
</p>

<p align="center"><a href="#run-the-demo">Run the demo</a> · <a href="#results">Results</a> · <a href="#training-recipe">Training recipe</a> · <a href="docs/repository-guide.md">Code map</a></p>

**A timed-out write may already have succeeded.** AgentForge teaches [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) to check state before retrying, correct tool arguments and verify that an action took effect.

The release passed **458 of 480** simulated recovery trials, up from **192** for the base model. The harder test was transferring those behaviors to different tools, where it passed **89 of 132** trials.

## Run the demo

![After a timeout the reference checks reservation status. Retry once with the same key if absent. Otherwise skip the retry. Both paths confirm once and verify.](docs/assets/pipeline/timeout.svg)

The two runs use the **same request, tools and timeout response**. Only a status lookup reveals whether the room was reserved. Try the scripted reference with Python 3.11+ from the repository root. No GPU, account or model download is needed.

```bash
git clone https://github.com/bmaged23/AgentForge-LFM3-Tool-Recovery.git
cd AgentForge-LFM3-Tool-Recovery
PYTHONPATH=src python examples/recover.py
```

| Simulated failure | Status check | Reference behavior |
|---|---|---|
| Timeout before the write | `reserved: false` | Retry with the same key, confirm once, verify |
| Timeout after the write | `reserved: true` | Confirm once, verify |

[Captured reference output](examples/traces/reference.txt) · [Simulator](src/agentforge/holdout_workflow.py) · [Test that rejects a blind retry](tests/simulation/test_recovery_demo.py)

### Try the trained model

On a hosted worker with PyTorch installed, run the same cases with the [v1.0 FP32 checkpoint](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0/tree/v1.0). Both modes use the same in-memory evaluator. The reference trace above is scripted. Model predictions can differ.

```bash
python -m pip install "transformers==5.24.0"
PYTHONPATH=src python examples/recover.py --model
```

The [example](examples/recover.py) prints each observation and exits with a nonzero status if either workflow fails. The tools never contact a live booking service. For a single-call integration, see the [model card](docs/model-card.md).

## Results

| Evaluation | Base | SFT v3 | + DPO | + GRPO |
|---|---:|---:|---:|---:|
| Recovery · 480 trials | 40.00% | 90.21% | 93.75% | **95.42%** |
| Workflow transfer · 132 trials | — | 52.27% | 59.09% | **67.42%** |
| BFCL sample · 500 trials | **87.00%** | 86.20% | 86.40% | 86.40% |

**The aggregate recovery score hid a regression.** SFT improved overall recovery but dropped dependent workflows from 85 to 56 passes out of 96. DPO brought that back to 79 and GRPO to 88. On the separate transfer set, all 11 gains over DPO came from timeout cases.

![Transfer under timeouts. Before the write, SFT, DPO and GRPO passed 20, 25 and 32 of 48. After the write they passed 14, 18 and 22.](docs/assets/charts/timeouts.svg)

<details>
<summary><strong>Recovery by task and BFCL category changes</strong></summary>

![Strict recovery passes per 96 trials for five tasks across four checkpoints](docs/assets/charts/pools.svg)

![BFCL changes per 100 trials. Simple Python −3, multiple 0, parallel −8, parallel multiple −4 and irrelevance +12.](docs/assets/charts/bfcl.svg)

[Recovery outcomes](results/m8-full/paired.json) · [Base BFCL](results/m8-full/bfcl-base.json) · [Release BFCL](results/m8-full/compare_report.json) · [Chart source](docs/plot_evaluations.py)

</details>

These are single-run results on reused simulation patterns and a five-category BFCL sample. The base model was not scored on transfer. We rescored saved adapter outputs and checked the merged model separately on three prompts. The [training report](docs/training-report.md) covers failure modes and the [validation record](results/m8-full/validation.md) documents the replay.

## Training recipe

![Fine-tuning pipeline from the 7,019-row mixture through SFT step 600, DPO and GRPO to scoring, verification and FP32 export](docs/assets/pipeline/training.svg)


| Stage | Data | Selected checkpoint | Implementation |
|---|---|---|---|
| Supervised fine-tuning (SFT) | 7,019 training examples | LoRA step 600 | [Trainer](scripts/training/train_sft.py) · [Config](configs/m6_sft_v3.toml) |
| Direct preference optimization (DPO) | 210 preference pairs | 28 updates from SFT | [Trainer](scripts/training/train_dpo.py) · [Config](configs/m7_dpo.toml) |
| Group relative policy optimization (GRPO) | 140 simulated rollouts | 8 updates from DPO | [Trainer](scripts/training/train_grpo.py) · [Config](configs/m8_grpo_dpo.toml) |

A separate GRPO pilot started from SFT and tied its reference on the 24-case development test. The released checkpoint follows the sequential path above. See the [training report](docs/training-report.md) for the selection rationale.

## Reproduction

| What you can check | Entry point |
|---|---|
| Run the simulator tests | `uv sync --locked` then `uv run --locked python -m unittest discover -s tests` |
| Inspect the 132 transfer cases by outcome | [Paired counts](results/m8-full/transfer.json) · [Analysis code](scripts/kaggle/kaggle_m8_pairs.py) |
| Trace the training and evaluation code | [Experiment guide](docs/repository-guide.md) · [Script layout](scripts/README.md) |
| Verify the downloaded weights | [Release instructions](releases/v1.0/README.md) · [Checksums](releases/v1.0/SHA256SUMS) |

The public code supports the demo and simulator tests. Full training and benchmark replay require private inputs. The merged weights are distributed under the [LFM Open License v1.0](releases/v1.0/LICENSE). See the [modification notice](releases/v1.0/NOTICE) and section 5 of the license for commercial use.

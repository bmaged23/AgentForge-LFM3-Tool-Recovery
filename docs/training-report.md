# AgentForge-LFM3-1.7B-Tool-Recovery-v1.0 training report

## Selection

We selected the sequential SFT → DPO → GRPO checkpoint for tool recovery. It gained eight net recovery passes over DPO and eleven transfer passes, while every BFCL case retained its previous pass or fail outcome. For applications that prioritize clarification, the SFT checkpoint performed better on ambiguous requests.

## Training record

| Stage | Data and settings | Outcome |
|---|---|---|
| SFT v3 | 7,019 training rows, 825 development rows. LoRA rank 16, alpha 32, maximum length 1,536, learning rate 1e-4. | Step 600 passed selection. |
| DPO | 210 training pairs, 78 development pairs, beta 0.1, learning rate 5e-6. Frozen reference from SFT step 600. | 28 updates. Development preference accuracy stayed at 63/78. |
| GRPO from SFT | Separate pilot with 24 groups and 96 rollouts. | Four updates. Both models scored 12/24 on the swapped-tool development test. |
| GRPO from DPO | Temperature 1.25, learning rate 2e-6, clip 0.2, four rollouts per group. | 140 valid rollouts in 35 groups. 27 groups had no reward variation. Eight updates, 14/24 versus 12/24 for DPO. |

The SFT mixture combined 3,220 recovery rows, 3,500 general rows and 299 curated additions. The additions included only eight clarification requests. The experiments do not isolate the cause of the later decision regression. See the [curation notes](../results/m6c-data/final-mixture.md) and [DPO record](../results/m7-pilot/summary.md).

## Matched evaluation

![Pass counts for each of the five recovery tasks by stage](assets/charts/pools.svg)

| Recovery pool | Base | SFT v3 | DPO | GRPO |
|---|---:|---:|---:|---:|
| Stateful | 10 | 94 | 94 | 94 |
| Argument correction v2 | 4 | 96 | 96 | 96 |
| Verification | 72 | 96 | 96 | 96 |
| Workflow | 85 | 56 | 79 | 88 |
| Decision | 21 | 91 | 85 | 84 |
| **Total / 480** | **192** | **433** | **450** | **458** |

Each pool contains 96 trajectories. The revised argument set replaces the original argument set. The replay checked case identities, seeds and saved responses. GRPO fixed nine workflows relative to DPO and lost one decision. On five BFCL categories of 100 cases each, the official checker reproduced 432/500 (86.4%), 0.6 percentage points below the base model and within the two-point allowance.

## Function calling

![BFCL change in passes by category, base to final checkpoint](assets/charts/bfcl.svg)

The largest gain was on irrelevant tools (+12). Parallel calls lost eight cases and parallel multiple calls lost four. [Base audit](../results/m8-full/bfcl-base.json) · [Final scores](../results/m8-full/compare_report.json)

## Transfer and failure analysis

![Timeout outcomes before and after the reservation](assets/charts/timeouts.svg)

On 132 matched workflow trials, SFT passed 69, DPO passed 78 and GRPO passed 89. Relative to DPO, GRPO fixed seven timeout-before cases and four timeout-after cases, lost none and made no duplicate commits. All three passed 35/36 denial and rate-limit controls. The final checkpoint still failed 42/96 timeout trials. The paired analysis compared saved records from both runs.

All three trained checkpoints passed the 72 unambiguous decisions. On ambiguous requests, four unjustified calls persisted across all three checkpoints, six more appeared after DPO and one after GRPO. A further case requested the wrong clarification field throughout. Applications should ask for missing scope, such as site, term or region, before permitting a lookup. This safeguard was not implemented or evaluated here.

## What verification establishes

The results describe a single replicate on narrow simulations and a BFCL sample. Replaying saved outputs checks scoring, without repeating inference or establishing real-world reliability. Benchmark scores belong to the adapter run. The merged FP32 model and its reload were compared against the adapter on three probes. The largest absolute last-token logit difference was 0.00009153 against a tolerance of 0.005. Tokenizer IDs matched. See the [artifact manifest](../results/m8-full/manifest.json) and [case transitions](../results/m8-full/paired.json).

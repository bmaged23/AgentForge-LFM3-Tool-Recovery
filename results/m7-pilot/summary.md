# M7 DPO pilot, 24 December 2026

Private Kaggle run completed in 485 seconds excluding queue time. The policy was initialized from SFT v3 step 600. Frozen reference log probabilities were computed for both branches of every pair before training. The second T4 evaluated the unmodified adapter independently. No workflow prompt correction was applied.

The pilot used the approved 210 training pairs, 78 development pairs, one epoch, beta 0.1, learning rate 5e-6 and 640-token cap. The first pair was a single-update smoke check with loss 0.693147 and a nonzero parameter change. The remaining 209 pairs used accumulation groups of up to eight, for 28 total updates. Reported peak allocation at the final update was 8,877 MiB.

| Metric | SFT step 600 | DPO pilot |
|---|---:|---:|
| Development DPO loss | 0.6931 | 0.3377 |
| Mean chosen minus rejected log probability | 20.16 | 31.07 |
| Pairs preferring chosen output | 63/78 | 63/78 |
| Mean chosen log probability | −18.02 | −19.87 |
| Mean rejected log probability | −38.18 | −50.94 |
| Strict workflow success | 24/24 | 24/24 |
| Duplicate commits | 0 | 0 |

The relative preference margin improved on 75/78 pairs. The model assigned lower average log probability to both branches, with a much larger decline for rejected outputs. This explains the falling loss without an increase in preference accuracy. The workflow control has a ceiling effect. These pilot metrics alone do not measure downstream task success.

The subsequent matched evaluation is summarized in the [training report](../../docs/training-report.md).

The export is a standalone PEFT adapter for LiquidAI/LFM3-1.7B revision 1da06bec6a819da10b54c67e5c90972b46d81871. Load directly on the base model using the project RoPE configuration. Do not stack with the SFT adapter. The maximum absolute logit difference for one reload probe was zero. Downloaded files matched export.json.

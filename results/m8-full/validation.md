# AgentForge M8 validation

The workflow-focused selection is SFT v3 step 600 followed by DPO and eight GRPO updates. Keep the SFT checkpoint available for applications where ambiguity handling takes priority.

| Test | SFT v3 | DPO | DPO + GRPO |
|---|---:|---:|---:|
| Recovery | 433/480 | 450/480 | 458/480 |
| BFCL | 431/500 | 432/500 | 432/500 |
| Workflow transfer | 69/132 | 78/132 | 89/132 |
| Decision (within recovery) | 91/96 | 85/96 | 84/96 |
| Ambiguous (within decision) | 19/24 | 13/24 | 12/24 |

The CPU replay checked saved GRPO outputs against frozen cases and the official BFCL checker. Relative to DPO, GRPO gained nine recovery workflows and lost one decision. All BFCL pass/fail outcomes matched DPO. The workflow comparison matched saved per-case outcomes, seeds and tool order. GRPO fixed seven timeout-before and four timeout-after cases, lost none and recorded zero duplicate commits. These checks reuse saved generations. The workflow scenarios share a simulator and task templates.

## Ambiguity risk

All three checkpoints passed all 72 other decisions. Of the 24 ambiguous cases, four unjustified calls persisted across all checkpoints, six first appeared after DPO and one first appeared after GRPO. One incorrect clarification persisted throughout. The fixture requires a clarification of the missing scope, such as site, term or region. The scores establish a behavioral regression but cannot isolate its training cause.

Before allowing autonomous lookups, have the application verify that the scope is unambiguous and supplied by the user or trusted context. Otherwise request clarification. Test this safeguard separately. It is not part of the merged weights.

## Artifact provenance

- Base LiquidAI/LFM3-1.7B at 1da06bec6a819da10b54c67e5c90972b46d81871
- Adapter SHA-256 3001d9db3925677126a6b1f765326c2d23dcafa87d0cba008620f467effdc096
- [Public FP32 export](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0/tree/v1.0). Load the complete model and tokenizer without adding the adapter again.
- FP32 merge and tokenizer reload passed. Maximum absolute logit difference across three prompts was 0.00009153 against tolerance 0.005. Benchmark scores are from the adapter run.

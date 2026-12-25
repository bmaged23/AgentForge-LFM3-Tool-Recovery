---
base_model: LiquidAI/LFM3-1.7B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
- en
license: other
license_name: lfm1.0
license_link: LICENSE
tags:
- lfm3
- tool-calling
- function-calling
- conversational
- dpo
- grpo
- safetensors
---

# AgentForge · LFM3 Tool Recovery

**1.7B parameters · v1.0 · FP32 · merged Safetensors**

A reservation request times out. Did the server accept it? Retrying immediately could create a duplicate. AgentForge is a fine-tune of [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) for deciding what to check, when to retry and when to stop.

[Quickstart](#quickstart) · [Evaluation](#evaluation) · [Training report](training-report.md) · [Release manifest](../releases/v1.0/release.json) · [License](../releases/v1.0/LICENSE)

![Strict recovery passes out of 480 for the base model, SFT, DPO and GRPO](assets/charts/recovery.svg)

## Quickstart

Use Transformers 5.24.0 with PyTorch on a hosted worker. The repository contains the complete model, tokenizer and chat template. Load it directly without PEFT or remote model code. The example requests a read-only status check and prints the generated response. It executes no tools.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32, trust_remote_code=False
).to("cuda" if torch.cuda.is_available() else "cpu").eval()

tools = [{
    "type": "function",
    "function": {
        "name": "reservation_status",
        "description": "Check a reservation by its idempotency key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
}]
messages = [
    {"role": "system", "content": "Check uncertain state before retrying a write."},
    {"role": "user", "content": "Reservation R-42 timed out. Check its status using key R-42."},
]
inputs = tokenizer.apply_chat_template(
    messages, tools=tools, enable_thinking=False, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=128)
reply = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=False))
```

The template uses XML-style tool calls. Validate the function name and arguments before dispatch. For this example the only permitted action is a status lookup for key `R-42`. If a response is malformed, stop and request clarification.

## Evaluation

| Matched test | Base | SFT v3 | + DPO | + GRPO |
|---|---:|---:|---:|---:|
| Recovery, 480 trials | 192 | 433 | 450 | **458 (95.42%)** |
| BFCL sample, 500 trials | 435 | 431 | 432 | **432 (86.40%)** |
| Workflow transfer, 132 trials | — | 69 | 78 | **89 (67.42%)** |
| Ambiguous requests, 24 of the recovery trials | — | 19 | 13 | **12 (50%)** |

The largest gain over DPO came from timeouts. On the transfer set, GRPO fixed 11 timeout failures and lost no previously passing cases. It still missed 42 of 96 timeout trials. The other 36 trials tested denials and rate limits. The base model passed three more BFCL cases than the release.

These are single-replicate project measurements. The transfer scenarios use new domains and seeds in the same simulator. The BFCL sample covers five single-turn categories. Scores come from adapter inference with thinking disabled. Saved responses were rescored and the FP32 merge was checked separately on three prompts. The full benchmark was not repeated after merging.

## When to ask the user

**Ambiguous records are the main deployment risk.** The model attempted an unjustified lookup in 11 of 24 ambiguous cases and requested the wrong field once. In the other 72 decision cases it passed all 72.

Check that the record and scope are uniquely identified before enabling a lookup. When a permit code matches two sites, for example, ask which site the user means. Enforce permissions and idempotency in the host application. The simulations do not establish reliability for high-impact actions.

## Training and provenance

The selected lineage was LoRA SFT step 600 on a 7,019-row mixture, 28 DPO updates on 210 preference pairs, then eight GRPO updates from 140 simulated rollouts. The release includes two unquantized FP32 weight shards. Keep the supplied partial rotary configuration and chat template together.

**Modification notice.** AgentForge fine-tuned and merged the original Liquid AI weights, adapted the rotary configuration and re-exported the tokenizer, template and generation settings. This is an independent derivative. The [LFM Open License v1.0](../releases/v1.0/LICENSE) includes a commercial-use revenue threshold. Review section 5 before commercial use.


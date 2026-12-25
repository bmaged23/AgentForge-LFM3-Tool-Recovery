# AgentForge-LFM3-1.7B-Tool-Recovery-v1.0

Public snapshot [v1.0](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0/tree/v1.0) at commit `fa068690b6b9c23409eb10e55fb47c69a864f2a2`.

[Model and tokenizer](https://huggingface.co/bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0) · [Training report](../../docs/training-report.md) · [Manifest](release.json)

Version 1.0 identifies the exact unquantized Kaggle export. The versioned release manifest binds the upstream revision, adapter and eight runtime files by SHA-256. The Hugging Face model repository uses the root directory for Transformers loading. For repeatable access select the v1.0 revision.

## Verify the weights

Run the following command from a downloaded model snapshot containing the published checksum file.

```bash
sha256sum -c SHA256SUMS
```

The two model shards, their index, config, generation config, tokenizer, tokenizer config and chat template must all match. The adapter is already merged. No additional adapters are needed.

## Reproduce the analysis

1. Inspect the training configurations in configs and the curation notes in results/m6c-data.
2. Follow the stage order in docs/training-report.md. The final GRPO run used m8_grpo_dpo.toml. The earlier SFT-only branch used m8_grpo.toml.
3. The matched test used private frozen cases. Replace the original argument pool with argument correction v2. Compare identities and seeds before pairing results.
4. Review results/m8-full/paired.json for DPO-to-GRPO changes. In decision.json each label lists the scenario followed by SFT, DPO and GRPO behavior. In transfer.json each passed array follows that same checkpoint order.
5. The private Kaggle replay needs the saved predictions and frozen case files. The repository includes source, configuration and aggregate evidence. It excludes credentials, raw examples, generated private notebook bundles, logs and weights. Exact regeneration requires access to the private inputs.


# SFT v3 final data, 2026-12-23

Collection took 1,442 seconds. The replay reproduced 319 candidates from 600 prompts. Of 150 clarification prompts, 123 replies contained a tool call. Only 12 passed the original text check. Eight survived curation alongside the original 250 general clarification examples.

All 115 markup flags included a closing thinking marker. We discarded everything through that marker and dropped two wrong final answers (half of 52 and half of 20). Of two numerical flags, the 24 m conversion was correct and the 36 m conversion contradicted itself. Retained 113 of 115 markup flags and one numerical flag plus 185 unflagged records. In total 20 candidates were excluded (11 arithmetic or conversion, 5 declines, 4 clarification). Declines were shortened to a direct first sentence. Some optional follow-up questions were removed. The curated targets therefore differ from raw generations.

The private CPU build used scripts/data/curate_m6_v3.py with the hash-pinned candidates. It verified all four generated parts, checked new requests against the base splits and ran the tokenizer audit. The 299 additions comprise 155 direct answers, 136 declines and 8 clarification requests. The final mixture has 7,019 training and 825 unchanged development rows. The longest training record has 1,218 of 1,536 tokens. Recovery contributes 58.6% of trained tokens. See mixture_manifest.json and mixture_audit.json for exact hashes and counts.

The final run selected step 600. See the [training report](../../docs/training-report.md) for matched results.

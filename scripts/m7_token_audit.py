"""Audit DPO prompt equality and assistant-only labels with the pinned SFT tokenizer."""
import hashlib
import json
from pathlib import Path
import tomllib

from agentforge.m6_tokenize import encode, IGNORE


def encode_pair(row, tokenizer, max_length=1536):
    prompt = row["prompt"]
    tools = row["tools"]
    if not prompt or prompt[-1]["role"] != "tool":
        raise ValueError("preference must follow a tool observation")
    prefix = tokenizer.apply_chat_template(prompt, tools=tools, add_generation_prompt=True,
                                           enable_thinking=False, tokenize=False)
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    coded = {}
    for branch in ("chosen", "rejected"):
        tail = row[branch]
        if len(tail) != 1 or tail[0]["role"] != "assistant":
            raise ValueError("expected exactly one next assistant action")
        data = {"messages": prompt+tail, "tools": tools,
                "assistant_loss_mask": [False]*len(prompt)+[True]}
        batch = encode(data, tokenizer, max_length)
        n = len(prompt_ids)
        if batch["reply_starts"] != [n] or batch["input_ids"][:n] != prompt_ids:
            raise ValueError("tokenized prompt mismatch")
        if any(t != IGNORE for t in batch["labels"][:n]):
            raise ValueError("prompt label leakage")
        supervised = [t for t in batch["labels"] if t != IGNORE]
        if len(supervised) < 2 or tokenizer.decode(supervised[-1:]) != "<|im_end|>":
            raise ValueError("empty target or unrecognized assistant boundary")
        coded[branch] = batch
    if coded["chosen"]["labels"] == coded["rejected"]["labels"]:
        raise ValueError("identical preference targets")
    return coded, tuple(prompt_ids)


def audit(folder, log):
    from transformers import AutoTokenizer
    config = tomllib.loads(Path("configs/m6_sft_v3.toml").read_text())
    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"], trust_remote_code=False)
    manifest = json.loads((folder/"manifest.json").read_text())
    report = {"revision": model["revision"], "splits": {}, "training_approved": False}
    seen = set()
    for split in ("train", "dev"):
        path = folder / (split+".jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = manifest["artifacts"][path.name]
        if digest != expected["sha256"]:
            raise ValueError("data hash mismatch")
        sizes, targets = [], []
        for i, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line)
            pair, prefix = encode_pair(row, tokenizer, config["data"]["max_length"])
            if prefix in seen or row["split"] != split:
                raise ValueError("duplicate rendered prompt or wrong split")
            seen.add(prefix)
            sizes.append(max(len(x["input_ids"]) for x in pair.values()))
            targets.extend(sum(y != IGNORE for y in x["labels"]) for x in pair.values())
            if i % 20 == 0:
                log("tokenized", split=split, completed=i, total=expected["rows"])
        if not sizes or len(sizes) != expected["rows"]:
            raise ValueError("split count mismatch")
        report["splits"][split] = dict(pairs=len(sizes), sha256=digest, longest=max(sizes),
                                       over_512=sum(n>512 for n in sizes), shortest_target=min(targets),
                                       longest_target=max(targets))
    report["status"] = "passed_token_and_mask_checks"
    return report

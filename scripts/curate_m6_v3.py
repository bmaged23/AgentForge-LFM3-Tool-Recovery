"""Curate the hash-pinned Kaggle M6 run and verify the full SFT v3 mixture."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {
    "m6-distill-1:443accc7c8cc10001eab",
    "m6-distill-1:911dee7a51332595206e",
    "m6-distill-1:9aff8e5298406a0daba0",
    "m6-distill-1:1f925fc765dce1123599",
    "m6-distill-1:23f76e33e7bf52df8a83",
    "m6-distill-1:3e9bf06cc1ad6378b11b",
    "m6-distill-1:5610b09ecde8093a8c3b",
    "m6-distill-1:8c8fa25d94523aa526b9",
    "m6-distill-1:9a70ca12770f74e3404e",
    "m6-distill-1:ad706ff7cb3de9b98449",
    "m6-distill-1:ea7f8ed7395decb1758a",
    "m6-distill-1:6e09cb553512f5e60e80",
    "m6-distill-1:7ebc9d5880e3d893b67c",
    "m6-distill-1:a247de4e4beb70f22d26",
    "m6-distill-1:b6a152d00dc70737141e",
    "m6-distill-1:0ec9504189500e59fbe1",
    "m6-distill-1:284b7602e00ae2e72cdf",
    "m6-distill-1:40449141faf184c787f7",
    "m6-distill-1:7dc10decfb6efe5c102a",
    "m6-distill-1:b2d0e8988809229d5bcf",
}


def curate(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "2a05a69e345eed4e6cc55793cddb32a3406703ce2151a7d2a0032d464ed1298a":
        raise ValueError("Unexpected upstream candidates")
    rows = []
    for line in raw.splitlines():
        r = json.loads(line)
        if r["id"] in EXCLUDE:
            continue
        msg = r["messages"][-1]
        text = msg["content"].split("</think>")[-1].strip()
        if r["behaviour"] == "decline":
            text = text.partition(".")[0].strip() + "."
            if not re.search("don't|cannot|can't|unable|not have|no access", text, re.I):
                raise ValueError(r["id"])
        elif r["behaviour"] == "plain":
            numbers = re.findall(r"\d+", text.replace("{,}", "").replace(",", ""))
            if r["expected"]["answer"] not in numbers:
                raise ValueError(r["id"])
        elif r["behaviour"] == "missing":
            text = re.split(r"(?<=\?)\s+Also,", text)[0]
        if not text or re.search(r"<|>|https?://|www\.", text):
            raise ValueError(r["id"])
        msg["content"] = text
        rows.append(r)
    counts = Counter(r["behaviour"] for r in rows)
    if counts != {"plain": 155, "decline": 136, "missing": 8}:
        raise ValueError(counts)
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main():
    from agentforge import m6_general3, m6_recovery3
    source, = Path("/kaggle/input").rglob("distill_train.jsonl")
    extra = curate(source)
    parts = ROOT / "data/m6b"
    results = ROOT / "results/m6c-data"
    original = json.loads((results / "mixture_manifest.json").read_text())
    for split in ("train", "dev"):
        for name, generator in (("general3", m6_general3), ("recovery3", m6_recovery3)):
            file = parts / f"{name}_{split}.jsonl"
            if write(file, generator.build(split)) != original["parts"][file.name]:
                raise ValueError(file.name)
    distilled = ROOT / "data/m6c/distill_train.jsonl"
    write(distilled, extra)
    subprocess.run([sys.executable, "scripts/build_m6_mixture3.py", "--distill", str(distilled)], check=True)
    splits = {}
    for split in ("train", "dev"):
        splits[split] = [json.loads(s) for s in (ROOT / f"data/m6c/{split}.jsonl").read_text().splitlines()]
    if {r["id"] for r in splits["train"]} & {r["id"] for r in splits["dev"]}:
        raise ValueError("Overlapping IDs")
    requests = {m["content"] for rows in splits.values() for r in rows if r.get("source") != "self-distilled"
                for m in r["messages"] if m["role"] == "user"}
    if any(r["messages"][-2]["content"] in requests for r in extra):
        raise ValueError("Repeated request")
    print("Data verified, loading tokenizer", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.0"], check=True)
    from transformers import AutoTokenizer
    config = tomllib.loads((ROOT / "configs/m6_sft_v3.toml").read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(config["id"], revision=config["revision"], trust_remote_code=False)
    tokenizer.save_pretrained(ROOT / "models/LFM3-1.7B")
    audit = subprocess.check_output([sys.executable, "scripts/audit_m6_mixture.py", "--version", "3"], text=True)
    (results / "mixture_audit.json").write_text(audit)
    print(audit)
    import zipfile
    with zipfile.ZipFile("/kaggle/working/final.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [distilled, distilled.parent / "train.jsonl", distilled.parent / "dev.jsonl",
                     results / "mixture_manifest.json", results / "mixture_audit.json"]:
            archive.write(path, path.name)


if __name__ == "__main__":
    main()

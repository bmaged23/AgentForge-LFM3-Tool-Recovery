"""Merge the verified M8 DPO+GRPO adapter into its pinned base on Kaggle CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

BASE = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
ADAPTER_HASHES = {
    "adapter_model.safetensors": "3001d9db3925677126a6b1f765326c2d23dcafa87d0cba008620f467effdc096",
    "adapter_config.json": "cb4142e1d233adbffe92a96ab11c2c1a6a9d381a8bcc47dae66efece63a7283b",
}
PACKAGES = ["transformers==5.24.0", "peft==0.21.2", "accelerate==1.15.0"]
ROOT = Path("/kaggle/working/m8-merge")
START = time.monotonic()
RUN = datetime.now(timezone.utc).strftime("m8-merge-%Y%m%dT%H%M%SZ")
STATE = {"stage": "setup", "since": START, "last": START, "done": 0, "total": 0}
LOCK = threading.Lock()
STOP = threading.Event()


def log(event, **details):
    with LOCK:
        now = time.monotonic()
        row = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   run=RUN, stage=STATE["stage"], elapsed_s=round(now - START, 2),
                   stage_s=round(now - STATE["since"], 2),
                   since_progress_s=round(now - STATE["last"], 2),
                   completed=STATE["done"], total=STATE["total"], event=event, **details)
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        for name in ("progress.log", "metrics.jsonl"):
            with (ROOT / name).open("a", encoding="utf-8") as stream:
                print(line, file=stream, flush=True)


def stage(name, total=0):
    log("stage end")
    now = time.monotonic()
    STATE.update(stage=name, since=now, last=now, done=0, total=total)
    log("stage start")


def progress(done, **details):
    STATE.update(done=done, last=time.monotonic())
    log("progress", **details)


def heartbeat():
    while not STOP.wait(30):
        log("heartbeat")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(args, timeout):
    log("subprocess start", command=args)
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    log("subprocess end", exit_code=result.returncode,
        warnings=result.stderr.lower().count(b"warning"))
    result.check_returncode()


def builtin_config(config):
    parameters = config.rope_parameters
    full = parameters["full_attention"]
    if full.get("partial_rotary_factor") != 0.5 or full.get("rope_type") not in ("default", "proportional"):
        raise ValueError("unexpected full-attention RoPE settings")
    config.rope_parameters = {**parameters, "full_attention": {**full, "rope_type": "proportional"}}
    return config


def check_rotation(model):
    frequencies = model.model.rotary_emb.full_attention_inv_freq
    if int((frequencies != 0).sum()) * 2 != len(frequencies):
        raise ValueError("unexpected full-attention rotation")


def main():
    stage("install")
    command([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], 900)
    command([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], 300)
    stage("verify inputs", 2)
    candidates = list(Path("/kaggle/input").rglob("final_adapter"))
    if len(candidates) != 1:
        raise ValueError("expected exactly one final_adapter")
    adapter = candidates[0]
    for index, (name, expected) in enumerate(ADAPTER_HASHES.items(), 1):
        if sha(adapter / name) != expected:
            raise ValueError("adapter hash mismatch: " + name)
        progress(index, file=name, sha256=expected)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != BASE or adapter_config.get("peft_type") != "LORA":
        raise ValueError("unexpected adapter provenance")

    import torch
    import transformers
    import peft
    import accelerate
    if (transformers.__version__ != "5.24.0" or peft.__version__ != "0.21.2"
            or accelerate.__version__ != "1.15.0"):
        raise ValueError("dependency version mismatch")
    log("runtime", python=sys.version.split()[0], torch=torch.__version__,
        transformers=transformers.__version__, peft=peft.__version__,
        accelerate=accelerate.__version__, device="cpu", dtype="float32",
        base=BASE, revision=REVISION, cpu_threads=torch.get_num_threads())
    stage("load base and adapter")
    options = dict(revision=REVISION, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, **options)
    config = builtin_config(transformers.AutoConfig.from_pretrained(BASE, **options))
    from huggingface_hub import hf_hub_download
    config_path = Path(hf_hub_download(BASE, filename="config.json", revision=REVISION))
    log("snapshot verified by path", revision=config_path.parent.name)
    if config_path.parent.name != REVISION:
        raise ValueError("base revision could not be verified")
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, config=config, dtype=torch.float32, device_map={"": "cpu"}, **options).eval()
    check_rotation(base)
    model = peft.PeftModel.from_pretrained(base, str(adapter)).eval()
    # Fixed synthetic probes are used only for numerical equivalence.
    probes = ["Return a JSON object with the status field set to ready.",
              "The temperature is 21 degrees. Summarize the reading.",
              "Calculate the total of 7 and 12."]
    inputs = [tokenizer(text, return_tensors="pt") for text in probes]

    def probe(net):
        with torch.inference_mode():
            return [net(**item, use_cache=False).logits[0, -1].float().cpu().clone()
                    for item in inputs]

    def compare(expected, actual, label):
        errors = [(a - b).abs().max().item() for a, b in zip(expected, actual)]
        log("logit comparison", comparison=label, max_abs_errors=errors, tolerance=0.005)
        if not all(torch.isfinite(torch.tensor(e)).item() and e <= 0.005 for e in errors):
            raise ValueError(label + " logit mismatch")
        return errors

    stage("probe adapter", len(inputs))
    before = probe(model)
    progress(len(inputs))
    stage("merge")
    merged = model.merge_and_unload(safe_merge=True).eval()
    check_rotation(merged)
    merge_errors = compare(before, probe(merged), "adapter versus merged")
    stage("save merged model")
    destination = ROOT / "model"
    merged.save_pretrained(destination, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(destination)
    del model, base, merged
    import gc
    gc.collect()
    stage("reload and verify")
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(
        destination, trust_remote_code=False, dtype=torch.float32,
        device_map={"": "cpu"}, local_files_only=True).eval()
    check_rotation(reloaded)
    reload_errors = compare(before, probe(reloaded), "adapter versus reloaded")
    reloaded_tokenizer = transformers.AutoTokenizer.from_pretrained(
        destination, trust_remote_code=False, local_files_only=True)
    for text, original in zip(probes, inputs):
        if not torch.equal(reloaded_tokenizer(text, return_tensors="pt")["input_ids"], original["input_ids"]):
            raise ValueError("tokenizer reload mismatch")
    stage("hash artifacts")
    files = {str(path.relative_to(destination)): sha(path)
             for path in sorted(destination.rglob("*")) if path.is_file()}
    manifest = dict(status="verified", base=BASE, revision=REVISION,
                    adapter_hashes=ADAPTER_HASHES, packages=PACKAGES,
                    dtype="float32", merge_max_abs_errors=merge_errors,
                    reload_max_abs_errors=reload_errors, tolerance=0.005, files=files)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log("success", artifacts=str(destination), manifest=str(ROOT / "manifest.json"))


if __name__ == "__main__":
    if ROOT.exists():
        raise SystemExit("output directory already exists")
    ROOT.mkdir(parents=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        log("start")
        main()
    except Exception as exc:
        log("failure", error=type(exc).__name__,
            frames=[(Path(f.filename).name, f.lineno, f.name)
                    for f in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1) from None
    finally:
        STOP.set()

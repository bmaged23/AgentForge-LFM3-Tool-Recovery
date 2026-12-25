"""Train the M6 SFT adapter on a T4: 4-bit base, LoRA, FP16, resumable.

Run from the project root. Needs torch, transformers 5.24.0, peft,
bitsandbytes and accelerate, a CUDA GPU, the M6 data and a recorded approval.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from agentforge import train_sft  # noqa: E402
from agentforge.m6_tokenize import encode  # noqa: E402


def load_data(data_dir, manifest):
    splits = {}
    for split, item in manifest['splits'].items():
        payload = (Path(data_dir) / (split + '.jsonl')).read_bytes()
        if hashlib.sha256(payload).hexdigest() != item['sha256']:
            raise ValueError('data differs from the manifest: ' + split)
        splits[split] = [json.loads(line) for line in payload.splitlines() if line.strip()]
    return splits


def dev_subset(records, count, seed):
    """A fixed, evenly spread part of the development split for the loss curve."""
    if count >= len(records):
        return records
    return [records[i] for i in sorted(train_sft.epoch_order(len(records), seed, 'dev')[:count])]


def build_model(config):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from agentforge.hf_backend import builtin_config, check_partial_rotation
    name, revision = config['model']['id'], config['model']['revision']
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
    model_config = builtin_config(AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=False))
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, config=model_config, trust_remote_code=False,
        quantization_config=quantization, dtype=torch.float16, device_map={'': 0})
    check_partial_rotation(model)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = config['lora']
    # The new LoRA weights are random, so seed before creating them.
    torch.manual_seed(config['train']['seed'])
    model = get_peft_model(model, LoraConfig(
        r=lora['r'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
        target_modules=lora['target_modules'], task_type='CAUSAL_LM'))
    targeted = {n.split('.lora_A')[0].rsplit('.', 1)[-1] for n, _ in model.named_parameters() if '.lora_A' in n}
    if targeted != set(lora['target_modules']):
        raise ValueError(f'LoRA did not attach to every requested module: {sorted(targeted)}')
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return model, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/m6_sft_pilot.toml')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/m6')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'results/m6-data/manifest.json')
    parser.add_argument('--approval', type=Path, default=ROOT / 'results/m6-data/approval.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--stop-after-steps', type=int, help='stop early, for example to test resuming')
    options = parser.parse_args(argv)
    config = tomllib.loads(options.config.read_text())
    manifest = json.loads(options.manifest.read_text())
    approval = train_sft.require_approval(options.approval, manifest)
    splits = load_data(options.data, manifest)

    options.output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('train_sft')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)sZ %(message)s')
    formatter.converter = time.gmtime
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(options.output / 'progress.log')):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        import importlib.metadata
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('a CUDA GPU is required')
        logger.info('loading model on %s', torch.cuda.get_device_name(0))
        model, tokenizer = build_model(config)
        limit = config['data']['max_length']
        examples = [encode(r, tokenizer, limit) for r in splits['train']]
        settings = config['train']
        dev = [encode(r, tokenizer, limit)
               for r in dev_subset(splits['dev'], settings['eval_records'], settings['seed'])]
        versions = {n: importlib.metadata.version(n) for n in
                    ('torch', 'transformers', 'tokenizers', 'peft', 'bitsandbytes', 'accelerate')}
        run = {'config': config, 'data': {s: i['sha256'] for s, i in manifest['splits'].items()},
               'versions': versions, 'gpu': torch.cuda.get_device_name(0), 'approved_by': approval['approved_by'],
               'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'train_records': len(examples), 'dev_loss_records': len(dev)}
        (options.output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        logger.info('run %s', json.dumps(run))
        summary = train_sft.train(
            model, examples, dev, settings, options.output,
            {'model': config['model'], 'lora': config['lora'], 'data': run['data'], 'versions': versions},
            torch.device('cuda:0'), amp=True, max_seconds=options.max_seconds,
            stop_after_steps=options.stop_after_steps, log=logger.info)
        if summary['status'] == 'complete':
            model.save_pretrained(options.output / 'adapter')
            files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((options.output / 'adapter').iterdir()) if p.is_file()}
            (options.output / 'adapter_manifest.json').write_text(json.dumps(files, indent=2) + '\n')
        logger.info('finished %s', json.dumps(summary))
        return summary
    except BaseException:
        logger.exception('training failed')
        raise


if __name__ == '__main__':
    main()

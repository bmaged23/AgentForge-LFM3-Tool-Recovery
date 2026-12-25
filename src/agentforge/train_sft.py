"""Resumable supervised fine-tuning loop for pre-tokenized records.

``torch`` is imported lazily. One record is processed at a time and the loss is
averaged over every target token in an accumulation group, so no padding is
needed. Model construction lives with the caller.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import time

from . import train_checkpoints

IGNORE = -100


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def require_approval(approval_path, manifest):
    """Refuse to train until a person has approved exactly this data."""
    path = Path(approval_path)
    if not path.is_file():
        raise PermissionError('training data has no recorded approval')
    approval = json.loads(path.read_text())
    hashes = {split: item['sha256'] for split, item in manifest['splits'].items()}
    if approval.get('data_sha256') != hashes or not str(approval.get('approved_by', '')).strip():
        raise PermissionError('approval does not match this data')
    return approval


def epoch_order(count, seed, epoch):
    order = list(range(count))
    random.Random(f'{seed}:{epoch}').shuffle(order)
    return order


def total_steps(count, accumulation, epochs):
    return math.ceil(count / accumulation) * epochs


def learning_rate(step, total, base, warmup):
    """Linear warmup to ``base``, then linear decay; ``step`` counts from 0."""
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0, total - step) / max(1, total - warmup)


def _loss_sum(model, example, device, amp):
    import torch
    ids = torch.tensor([example['input_ids']], device=device)
    labels = torch.tensor([example['labels']], device=device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(input_ids=ids, use_cache=False).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten(), ignore_index=IGNORE, reduction='sum')


def _targets(example):
    return sum(label != IGNORE for label in example['labels'][1:])


def evaluate_loss(model, examples, device, amp):
    """Loss per target token without updating or changing the training mode."""
    import torch
    was_training = model.training
    model.eval()
    with torch.no_grad():
        loss = sum(float(_loss_sum(model, e, device, amp)) for e in examples)
    model.train(was_training)
    return loss / sum(_targets(e) for e in examples)


def train(model, examples, dev_examples, settings, output_dir, compatibility, device, amp=False,
          max_seconds=None, stop_after_steps=None, log=print, clock=time.monotonic):
    """Train until done, a time limit or ``stop_after_steps``; always resumable.

    Only parameters with ``requires_grad`` are optimized and checkpointed, so
    the frozen base model must be recreated identically before resuming.
    """
    import torch
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or not examples or any(_targets(e) == 0 for e in examples + dev_examples):
        raise ValueError('trainable parameters and records with targets are required')
    torch.manual_seed(settings['seed'])
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    accumulation = settings['accumulation']
    total = total_steps(len(examples), accumulation, settings['epochs'])
    per_epoch = math.ceil(len(examples) / accumulation)
    compatibility = digest([compatibility, settings, len(examples), sorted(trainable)])

    def cuda_rng():
        return torch.cuda.get_rng_state_all() if device.type == 'cuda' else []

    step = 0
    found = train_checkpoints.latest(output / 'checkpoints', compatibility, log)
    if found is not None:
        state = torch.load(found / 'state.pt', map_location='cpu', weights_only=True)
        with torch.no_grad():
            for name, parameter in trainable.items():
                parameter.copy_(state['adapter'][name])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step = state['step']
        log(f'resumed from {found.name} at optimizer step {step}')

    def record(event):
        with open(output / 'train_log.jsonl', 'a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
        log(json.dumps(event))

    def checkpoint():
        def write(folder):
            torch.save({'step': step, 'adapter': {n: p.detach().cpu() for n, p in trainable.items()},
                        'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': cuda_rng()}, folder / 'state.pt')

        def restore_check(folder):
            state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True)
            if state['step'] != step or set(state['adapter']) != set(trainable) or any(
                    not torch.equal(state['adapter'][n], p.detach().cpu()) for n, p in trainable.items()):
                raise ValueError('saved state does not match the live model')

        path = train_checkpoints.save(output / 'checkpoints', step, compatibility, write, restore_check,
                                      keep=settings['keep_checkpoints'])
        record({'event': 'checkpoint', 'step': step, 'name': path.name,
                'bytes': sum(p.stat().st_size for p in path.iterdir())})

    start, saved_step, status = clock(), step, 'complete'
    model.train()
    while step < total:
        if (stop_after_steps is not None and step >= stop_after_steps) or (
                max_seconds is not None and clock() - start >= max_seconds):
            status = 'stopped'
            break
        epoch, position = divmod(step, per_epoch)
        order = epoch_order(len(examples), settings['seed'], epoch)
        group = [examples[i] for i in order[position * accumulation:(position + 1) * accumulation]]
        count = sum(_targets(e) for e in group)
        rate = learning_rate(step, total, settings['learning_rate'], settings['warmup_steps'])
        for parameters in optimizer.param_groups:
            parameters['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        began, loss = clock(), 0.0
        for example in group:
            part = _loss_sum(model, example, device, amp)
            if not torch.isfinite(part):
                record({'event': 'non_finite_loss', 'step': step})
                raise FloatingPointError(f'non-finite loss at step {step}')
            scaler.scale(part / count).backward()
            loss += float(part.detach())
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), settings['grad_clip']))
        scale_before = scaler.get_scale()
        scaler.step(optimizer)  # skips the update itself if gradients are not finite
        scaler.update()
        skipped = not math.isfinite(norm) or scaler.get_scale() < scale_before
        if skipped and not amp:
            raise FloatingPointError(f'non-finite gradient at step {step}')
        step += 1
        seconds = clock() - began
        tokens = sum(len(e['input_ids']) for e in group)
        record({'event': 'step', 'step': step, 'total_steps': total, 'epoch': epoch,
                'loss': loss / count, 'learning_rate': rate,
                'grad_norm': norm if math.isfinite(norm) else None, 'skipped': skipped,
                'target_tokens': count, 'seconds': round(seconds, 3), 'tokens_per_second': round(tokens / seconds, 2) if seconds > 0 else None,
                'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None})
        if dev_examples and (step % settings['eval_every'] == 0 or step == total):
            record({'event': 'dev_loss', 'step': step,
                    'loss': evaluate_loss(model, dev_examples, device, amp)})
        if step % settings['save_every'] == 0 or step == total:
            checkpoint()
            saved_step = step
    if step != saved_step:
        checkpoint()
    summary = {'status': status, 'step': step, 'total_steps': total,
               'elapsed_seconds': round(clock() - start, 1)}
    record({'event': 'end', **summary})
    return summary

"""Completion-only online GRPO for the M8 pilot."""

from __future__ import annotations

import inspect
import math
import random
import time

import torch
from torch.nn import functional as F

from m8_rollout import rollout


GROUP_SIZE = 4
FLAT_WARMUP_GROUPS = 12


def _completion_logprobs(model, prompt_ids, output_ids, device, temperature, keep_logits):
    # The final prompt token predicts the first completion token.
    input_ids = torch.tensor([prompt_ids + output_ids[:-1]], device=device, dtype=torch.long)
    targets = torch.tensor(output_ids, device=device, dtype=torch.long)
    kwargs = {"input_ids": input_ids, "use_cache": False}
    if keep_logits:
        kwargs[keep_logits] = len(output_ids)
    logits = model(**kwargs).logits[0, -len(output_ids):, :]
    return -F.cross_entropy(logits.float() / temperature, targets, reduction="none")


def _memory_metrics(device):
    if device.type != "cuda":
        return {}
    return {
        "gpu_allocated_mib": round(torch.cuda.memory_allocated(device) / 2**20, 1),
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
    }


def train(model, tokenizer, records, out, log, config):
    """Run one optimizer step per usable reward group and return run metrics."""
    records = list(records)
    max_steps = int(config["max_steps"])
    max_groups = min(len(records), int(config.get("max_groups", len(records))))
    flat_warmup_groups = int(config.get("flat_warmup_groups", FLAT_WARMUP_GROUPS))
    if flat_warmup_groups < 0:
        raise ValueError("Flat warmup group limit must be nonnegative")
    temperature = float(config["temperature"])
    lr = float(config["lr"])
    epsilon = float(config.get("clip_epsilon", 0.2))
    score_tolerance = 0.02
    if not records or min(max_steps, max_groups) < 1:
        raise ValueError("GRPO requires records and positive step and group limits")
    if min(temperature, lr, epsilon) <= 0 or epsilon >= 1:
        raise ValueError("GRPO requires positive temperature and LR and clip epsilon in (0, 1)")
    if not all(map(math.isfinite, (temperature, lr, epsilon))):
        raise ValueError("GRPO settings must be finite")

    model.eval()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("GRPO requires trainable FP32 adapter parameters")
    device = model.get_input_embeddings().weight.device
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0, foreach=False)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    forward_parameters = inspect.signature(base.forward).parameters
    keep_logits = next(
        (name for name in ("logits_to_keep", "num_logits_to_keep") if name in forward_parameters),
        None,
    )
    rng = random.Random(int(config["seed"]))
    order = list(range(len(records)))
    rng.shuffle(order)
    step = flat_groups = unusable_groups = mismatched_groups = valid_rollouts = reward_sum = 0
    tokens = optimization_tokens = 0
    variance_sum = 0.0
    started = time.monotonic()
    stop_reason = "max_groups"
    log(
        "grpo_start", records=len(records), max_steps=max_steps, max_groups=max_groups,
        group_size=GROUP_SIZE, temperature=temperature, lr=lr, clip_epsilon=epsilon,
        seed=int(config["seed"]), score_tolerance=score_tolerance,
        flat_warmup_groups=flat_warmup_groups, **_memory_metrics(device),
    )

    for group in range(1, max_groups + 1):
        record = records[order[group - 1]]
        epoch = 1
        group_started = time.monotonic()
        samples = []
        with torch.no_grad():
            for sample_index in range(1, GROUP_SIZE + 1):
                sample = rollout(model, tokenizer, record, rng.randrange(2**32), temperature)
                samples.append(sample)
                log(
                    "grpo_rollout", group=group, group_total=max_groups, epoch=epoch,
                    completed=sample_index, total=GROUP_SIZE, reward=sample["reward"], valid=sample["valid"],
                    group_elapsed_seconds=round(time.monotonic() - group_started, 3),
                )

        rewards = [sample["reward"] for sample in samples]
        if any(reward not in (0, 1) for reward in rewards):
            raise ValueError("GRPO requires binary rollout rewards")
        turns = [
            [(list(prompt), list(output)) for prompt, output in sample["turns"] if len(output)]
            for sample in samples
        ]
        if any(not prompt for sequence in turns for prompt, _ in sequence):
            raise ValueError("Each scored completion requires a nonempty prompt")
        if any(reward and not sequence for reward, sequence in zip(rewards, turns)):
            raise ValueError("A rewarded rollout must contain completion tokens")
        lengths = [sum(len(output) for _, output in sequence) for sequence in turns]
        reward_mean = sum(rewards) / GROUP_SIZE
        variance = sum((reward - reward_mean) ** 2 for reward in rewards) / GROUP_SIZE
        group_valid = sum(bool(sample["valid"]) for sample in samples)
        reward_sum += sum(rewards)
        variance_sum += variance
        valid_rollouts += group_valid
        tokens += sum(lengths)
        group_metrics = {
            "group": group,
            "group_total": max_groups,
            "epoch": epoch,
            "reward_mean": reward_mean,
            "reward_variance": variance,
            "valid_rollouts": group_valid,
            "completion_tokens": sum(lengths),
        }
        if variance == 0:
            flat_groups += 1
            log("grpo_skip_flat", step=step, skipped_updates=flat_groups + unusable_groups + mismatched_groups,
                **group_metrics)
            if group == flat_warmup_groups and flat_groups == group:
                stop_reason = f"all_flat_first_{flat_warmup_groups}_groups"
                break
            continue

        scored_sequences = sum(length > 0 for length in lengths)
        advantages = [(reward - reward_mean) / math.sqrt(variance) for reward in rewards]
        # Cache only selected log probabilities. Release each turn's forward graph
        # immediately after backward so peak memory is independent of group size.
        with torch.no_grad():
            old = [
                [
                    _completion_logprobs(model, prompt, output, device, temperature, keep_logits)
                    for prompt, output in sequence
                ]
                for sequence in turns
            ]
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        clipped_count = torch.zeros((), device=device)
        kl_sum = torch.zeros((), device=device)
        max_logprob_delta = torch.zeros((), device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for sequence, old_sequence, length, advantage in zip(turns, old, lengths, advantages):
            for (prompt, output), old_logprobs in zip(sequence, old_sequence):
                new_logprobs = _completion_logprobs(
                    model, prompt, output, device, temperature, keep_logits,
                )
                log_ratio = new_logprobs - old_logprobs
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - epsilon, 1.0 + epsilon)
                objective = torch.minimum(ratio * advantage, clipped * advantage)
                loss = -objective.sum() / (length * scored_sequences)
                finite.logical_and_(
                    torch.isfinite(loss.detach()) & torch.isfinite(log_ratio.detach()).all()
                )
                loss.backward()
                with torch.no_grad():
                    max_logprob_delta = torch.maximum(max_logprob_delta, log_ratio.detach().abs().amax())
                    loss_sum.add_(loss.detach())
                    clipped_count.add_(((ratio < 1.0 - epsilon) | (ratio > 1.0 + epsilon)).sum())
                    kl_sum.add_((ratio - 1.0 - log_ratio).sum())

        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        if not bool(finite & torch.isfinite(grad_norm)):
            optimizer.zero_grad(set_to_none=True)
            unusable_groups += 1
            log("grpo_skip_nonfinite", step=step, skipped_updates=flat_groups + unusable_groups + mismatched_groups,
                **group_metrics)
            continue
        score_delta = float(max_logprob_delta)
        if score_delta > score_tolerance:
            optimizer.zero_grad(set_to_none=True)
            mismatched_groups += 1
            log("grpo_skip_score_mismatch", step=step, max_logprob_delta=score_delta,
                skipped_updates=flat_groups + unusable_groups + mismatched_groups, **group_metrics)
            continue
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        optimization_tokens += sum(lengths)
        elapsed = time.monotonic() - started
        step_metrics = {
            "step": step,
            "step_total": max_steps,
            "loss": float(loss_sum),
            "lr": lr,
            "gradient_norm": float(grad_norm),
            "skipped_updates": flat_groups + unusable_groups + mismatched_groups,
            "preupdate_clip_fraction": float(clipped_count) / sum(lengths),
            "preupdate_kl_proxy": float(kl_sum) / sum(lengths),
            "preupdate_max_logprob_delta": score_delta,
            "completion_tokens_per_second": round(tokens / elapsed, 3),
            "update_eta_seconds_estimate": round(elapsed / step * (max_steps - step), 1),
        }
        log("grpo_step", **step_metrics, **group_metrics, **_memory_metrics(device))
        if step >= max_steps:
            stop_reason = "max_steps"
            break

    elapsed = time.monotonic() - started
    summary = {
        "stop_reason": stop_reason,
        "optimizer_steps": step,
        "groups": group,
        "flat_groups": flat_groups,
        "nonfinite_groups": unusable_groups,
        "rollouts": group * GROUP_SIZE,
        "valid_rollouts": valid_rollouts,
        "reward_mean": reward_sum / (group * GROUP_SIZE),
        "reward_variance_mean": variance_sum / group,
        "completion_tokens": tokens,
        "optimization_tokens": optimization_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "completion_tokens_per_second": round(tokens / elapsed, 3),
        "score_mismatch_groups": mismatched_groups,
    }
    log("grpo_complete", **summary, **_memory_metrics(device))
    return summary


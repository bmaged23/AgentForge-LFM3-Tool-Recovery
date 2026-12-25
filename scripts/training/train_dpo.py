"""Reference-anchored DPO for the M7 adapter pilot."""
import json
import math
import random

import torch
from torch.nn import functional as F


def _logprob(model, example, device):
    # Score just the predictor positions for supervised tokens after the causal shift.
    input_ids = torch.tensor(example["input_ids"], device=device, dtype=torch.long)
    labels = torch.tensor(example["labels"][1:], device=device, dtype=torch.long)
    positions = (labels != -100).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("DPO response has no supervised tokens")
    predictors = model(
        input_ids=input_ids.unsqueeze(0), use_cache=False,
    ).logits[0].index_select(0, positions).float()
    if predictors.shape[0] != positions.numel():
        raise RuntimeError("model did not return target-only logits")
    return -F.cross_entropy(predictors, labels.index_select(0, positions), reduction="sum")


def _scores(model, pair, device):
    chosen, rejected = pair
    return _logprob(model, chosen, device), _logprob(model, rejected, device)


@torch.no_grad()
def _reference(model, pairs, device, log, split):
    model.eval()
    scores = []
    for index, pair in enumerate(pairs, 1):
        chosen, rejected = (score.item() for score in _scores(model, pair, device))
        if not math.isfinite(chosen) or not math.isfinite(rejected):
            raise RuntimeError(f"nonfinite reference log probability in {split} pair {index}")
        scores.append((chosen, rejected))
        if index % 20 == 0 or index == len(pairs):
            log("reference_progress", split=split, completed=index, total=len(pairs))
    return scores


@torch.no_grad()
def _evaluate(model, pairs, references, device, beta):
    model.eval()
    totals = dict(loss=0.0, chosen_logprob=0.0, rejected_logprob=0.0,
                  preference_margin=0.0, reward_margin=0.0, preference_accuracy=0.0,
                  reward_accuracy=0.0)
    for pair, (ref_chosen, ref_rejected) in zip(pairs, references, strict=True):
        chosen, rejected = _scores(model, pair, device)
        margin = chosen - rejected
        reward_margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
        loss = F.softplus(-reward_margin)
        values = (loss.item(), chosen.item(), rejected.item(), margin.item(),
                  reward_margin.item(), float(margin > 0), float(reward_margin > 0))
        if not all(map(math.isfinite, values)):
            raise RuntimeError("nonfinite development metric")
        for name, value in zip(totals, values, strict=True):
            totals[name] += value
    return {**{name: total / len(pairs) for name, total in totals.items()}, "pairs": len(pairs)}


def train(model, train_pairs, dev_pairs, out, log, config):
    """Update an initialized PEFT adapter against its frozen step-600 predictions."""
    beta = float(config["beta"])
    lr = float(config["lr"])
    accumulation = int(config["accumulation"])
    epochs = int(config["epochs"])
    seed = int(config["seed"])
    if not train_pairs or not dev_pairs or min(accumulation, epochs) < 1:
        raise ValueError("DPO requires nonempty splits and positive accumulation and epochs")
    if not all(math.isfinite(value) and value > 0 for value in (beta, lr)):
        raise ValueError("DPO requires positive, finite beta and learning rate")

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any(parameter.dtype != torch.float32 for parameter in trainable):
        raise ValueError("DPO requires trainable FP32 adapter parameters")
    device = model.get_input_embeddings().weight.device
    torch.manual_seed(seed)
    rng = random.Random(seed)
    ref_train = _reference(model, train_pairs, device, log, "train")
    ref_dev = _reference(model, dev_pairs, device, log, "dev")
    # At initialization the policy and reference are the same by construction.
    baseline_dev = dict(
        pairs=len(ref_dev), loss=math.log(2.0),
        chosen_logprob=sum(chosen for chosen, _ in ref_dev) / len(ref_dev),
        rejected_logprob=sum(rejected for _, rejected in ref_dev) / len(ref_dev),
        preference_margin=sum(chosen - rejected for chosen, rejected in ref_dev) / len(ref_dev),
        preference_accuracy=sum(chosen > rejected for chosen, rejected in ref_dev) / len(ref_dev),
        reward_margin=0.0, reward_accuracy=0.0,
    )
    log("baseline_dev", **baseline_dev)

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    smoke = None
    history = []
    for epoch in range(1, epochs + 1):
        # Evaluation mode keeps dropout off in both policy and reference scoring.
        # Autograd remains enabled during policy optimization.
        model.eval()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        batches = [order[start:start + accumulation] for start in range(
            0 if epoch > 1 else 1, len(order), accumulation
        )]
        if epoch == 1:
            batches.insert(0, order[:1])
        total_loss = 0.0
        completed = 0
        for indices in batches:
            batch_loss = 0.0
            for index in indices:
                chosen, rejected = _scores(model, train_pairs[index], device)
                ref_chosen, ref_rejected = ref_train[index]
                reward_margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
                loss = F.softplus(-reward_margin)
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"nonfinite DPO loss in train pair {index}")
                if optimizer_steps == 0 and abs(reward_margin.item()) > 1e-4:
                    raise RuntimeError("initial policy and cached reference scores differ")
                (loss / len(indices)).backward()
                batch_loss += loss_value
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
            if optimizer_steps == 0:
                if norm <= 0:
                    raise RuntimeError("DPO smoke step produced no adapter gradient")
                probe = max(
                    (p for p in trainable if p.grad is not None),
                    key=lambda p: p.grad.detach().abs().max().item(),
                )
                before = probe.detach().clone()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if optimizer_steps == 1:
                delta = (probe.detach() - before).abs().max().item()
                if not math.isfinite(delta) or delta <= 0:
                    raise RuntimeError("DPO smoke step did not produce a finite adapter update")
                smoke = dict(loss=batch_loss, grad_norm=norm, max_parameter_delta=delta,
                             pair_index=indices[0], optimizer_step=optimizer_steps)
                log("smoke_passed", **smoke)
                del before, probe
            total_loss += batch_loss
            completed += len(indices)
            log("optimizer_step", epoch=epoch, optimizer_step=optimizer_steps, completed=completed,
                total=len(order), lr=lr, skipped=False, peak_mib=round(torch.cuda.max_memory_allocated()/2**20), loss=batch_loss / len(indices), grad_norm=norm)

        dev = _evaluate(model, dev_pairs, ref_dev, device, beta)
        checkpoint = out / f"epoch-{epoch}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint)
        metrics = dict(epoch=epoch, optimizer_steps=optimizer_steps, train_loss=total_loss / len(order),
                       dev=dev, checkpoint=checkpoint.name)
        (checkpoint / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        history.append(metrics)
        log("epoch_complete", **metrics)

    return dict(status="complete", smoke=smoke, baseline_dev=baseline_dev, epochs=history,
                final_dev=history[-1]["dev"], optimizer_steps=optimizer_steps)

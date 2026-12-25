"""Choose an M6 checkpoint by task success on development cases only.

The model sees each development record's own instructions, request and tool
schemas; the unchanged M5 fixtures score the trajectory. Evaluation cases are
never loaded here.
"""
from collections import Counter
import hashlib
import json
import time

from .evaluation_protocol import case_seed
from .m6_data import POOLS, V1, domains
from .secondary_metric import summarise

PER_VARIANT = 5
SELECTION_RULE = ('most strict successes; then most strict successes plus correct actions with an '
                  'unreadable reply; then the earliest step')


def subset(records, per_variant=PER_VARIANT):
    """Hash-ranked records per behaviour, interleaved so early stops stay balanced."""
    groups = {}
    for record in records:
        if record['split'] != 'dev':
            raise ValueError('only development records may be used for selection')
        groups.setdefault((record['pool'], record['fault_type']), []).append(record)
    chosen = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
        if len(ranked) < per_variant:
            raise ValueError('too few records for a behaviour')
        chosen.append(ranked[:per_variant])
    return [record for group in zip(*chosen) for record in group]


def evaluate(records, factory, decoding, template, max_turns, deadline=None, clock=time.monotonic,
             log=lambda message: None, cfg=V1):
    """Roll out every record; return ``None`` if the deadline passes first."""
    rows = []
    with domains('dev', cfg):
        for record in records:
            if deadline is not None and clock() >= deadline:
                return None
            generate = factory(case_seed(record['id'], 0, 42), dict(decoding), dict(template))

            def shown(messages, tools, record=record, generate=generate):
                # Replace the engine's wording with this record's own wording.
                return generate(record['messages'][:2] + messages[2:], record['tools'])

            pool = record['pool']
            result = cfg.pools[pool].rollout(record['case'], shown, max_turns=max_turns[pool + '_turns'])
            rows.append({'id': record['case']['id'], 'kind': pool, 'result': result,
                         'usage': list(getattr(generate, 'usage', []))})
            if len(rows) % 25 == 0:
                log(f'{len(rows)} of {len(records)} development cases done')
    return score(records, rows, cfg)


def score(records, rows, cfg=V1):
    """Summarise rows that cover exactly these records, in order."""
    if [row['id'] for row in rows] != [record['case']['id'] for record in records]:
        raise ValueError('rows do not match the development cases')
    if cfg is V1:
        with domains('dev', cfg):
            pools = summarise(rows, [{'pool': r['pool'], 'case': r['case']} for r in records])
    else:
        # The extra decision variant has no secondary figure; count strict successes only.
        pools = {}
        for record, row in zip(records, rows):
            entry = pools.setdefault(record['pool'], {'total': 0, 'strict_passed': 0, 'actions_correct_format_wrong': 0})
            entry['total'] += 1
            entry['strict_passed'] += row['result']['success']
    passed = Counter()
    for record, row in zip(records, rows):
        passed[record['pool'] + ':' + record['fault_type']] += row['result']['success']
    return {'rows': rows, 'total': len(rows),
            'strict': sum(p['strict_passed'] for p in pools.values()),
            'actions_correct_format_wrong': sum(p['actions_correct_format_wrong'] for p in pools.values()),
            'pools': pools, 'strict_by_behaviour': dict(sorted(passed.items()))}


def select(results):
    """Apply ``SELECTION_RULE`` to ``{step: result}`` for completed checkpoints."""
    if not results:
        raise ValueError('no completed checkpoint evaluation')
    return max(results, key=lambda step: (results[step]['strict'],
                                          results[step]['strict'] + results[step]['actions_correct_format_wrong'],
                                          -step))


def load_base(config):
    """The FP16 built-in model used for the M5 baseline, and its tokenizer."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from .hf_backend import builtin_config, check_partial_rotation
    name, revision = config['model']['id'], config['model']['revision']
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
    model_config = builtin_config(AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=False))
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, config=model_config, trust_remote_code=False, dtype=torch.float16,
        device_map={'': 0})
    check_partial_rotation(model)
    return model.eval(), tokenizer


def wrap_lora(model, config):
    """Attach an untrained adapter with the training layout, in float32."""
    from peft import LoraConfig, get_peft_model
    lora = config['lora']
    wrapped = get_peft_model(model, LoraConfig(
        r=lora['r'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
        target_modules=lora['target_modules'], task_type='CAUSAL_LM'))
    for name, parameter in wrapped.named_parameters():
        if '.lora_' in name:
            parameter.data = parameter.data.float()
    return wrapped.eval()


def apply_checkpoint(model, path, step):
    """Copy a training checkpoint's adapter weights, requiring an exact match."""
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    parameters = {n: p for n, p in model.named_parameters() if '.lora_' in n}
    if state['step'] != step or set(state['adapter']) != set(parameters):
        raise ValueError('checkpoint does not match the adapter layout or step')
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state['adapter'][name])
    model.eval()


def run_selection(records, run_dir, output, candidates, backend_factory, config, decoding, template,
                  max_turns, max_seconds, log=print, clock=time.monotonic, base_result=None):
    """Evaluate the base model and each checkpoint, then pick one.

    ``backend_factory()`` returns ``(base_factory, use_step)``: a seeded
    generation factory for the untrained model, and a function that loads a
    checkpoint step and returns its generation factory. Pass ``base_result`` from
    ``score`` to reuse an earlier run of the untrained model on the same records.
    """
    from pathlib import Path
    run_dir, output = Path(run_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base_factory, use_step = backend_factory()
    deadline = clock() + max_seconds
    results, base = {}, None
    if base_result is not None:
        base = {key: value for key, value in base_result.items() if key != 'rows'}
        log(f'base model (reused): strict {base["strict"]}/{base["total"]}, '
            f'actions right but unreadable {base["actions_correct_format_wrong"]}')
    for step in ([] if base is not None else [0]) + list(candidates):
        factory = base_factory if step == 0 else use_step(step, run_dir / f'checkpoints/step-{step:08d}/state.pt')
        started = clock()
        result = evaluate(records, factory, decoding, template, max_turns, deadline, clock, log)
        if result is None:
            log(f'time limit reached before step {step} finished')
            break
        (output / f'step-{step:03d}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in result.pop('rows')))
        result['seconds'] = round(clock() - started, 1)
        log(f'{"base model" if step == 0 else f"step {step}"}: strict {result["strict"]}/{result["total"]}, '
            f'actions right but unreadable {result["actions_correct_format_wrong"]}, {result["seconds"]} s')
        if step == 0:
            base = result
        else:
            results[step] = result
    report = {'selection_rule': SELECTION_RULE, 'records': len(records), 'base': base,
              'checkpoints': {str(s): r for s, r in results.items()},
              'evaluated_all_candidates': sorted(results) == sorted(candidates),
              'selected_step': select(results) if results else None,
              'limitations': ['development cases only, one sample each; small differences are noise']}
    (output / 'selection.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def export_and_check(loaded, config, record, folder):
    """Save the selected adapter, reload it on a fresh base and compare logits."""
    import gc
    import torch
    from peft import PeftModel
    model, tokenizer = loaded['adapter'], loaded['tokenizer']
    inputs = tokenizer.apply_chat_template(
        record['messages'][:2], tools=record['tools'], enable_thinking=False, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        before = model(**inputs, use_cache=False).logits[0, -1].float().cpu()
    model.save_pretrained(folder)
    del model
    loaded.clear()
    gc.collect()
    torch.cuda.empty_cache()
    base, _ = load_base(config)
    reloaded = PeftModel.from_pretrained(base, folder).eval()
    with torch.inference_mode():
        after = reloaded(**inputs, use_cache=False).logits[0, -1].float().cpu()
    difference = float((before - after).abs().max())
    if int(before.argmax()) != int(after.argmax()) or difference > 1e-2:
        raise ValueError(f'reloaded adapter differs: largest logit difference {difference}')
    return {'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(folder.iterdir()) if p.is_file()},
            'reload_max_logit_difference': difference, 'dtype': 'float16 base, adapter as saved'}


# Selection for SFT v2: the BFCL guardrail limits which checkpoints may be chosen.
GUARDRAIL_RULE = ('among checkpoints whose guardrail total is at most 3 cases (2 points of 150) below the untouched '
                  'model, most strict development successes; then the higher guardrail total; then the earliest step; '
                  'if none qualifies, the highest guardrail total, flagged')
ALLOWED_GUARDRAIL_DROP = 3


def select_with_guardrail(recovery, guardrail, untouched_guardrail):
    """Return ``(step, qualified)`` under ``GUARDRAIL_RULE``; both inputs map step to a score."""
    if not recovery or set(recovery) != set(guardrail):
        raise ValueError('every checkpoint needs both scores')
    qualified = [s for s in recovery if guardrail[s] >= untouched_guardrail - ALLOWED_GUARDRAIL_DROP]
    if qualified:
        return max(qualified, key=lambda s: (recovery[s], guardrail[s], -s)), True
    return max(guardrail, key=lambda s: (guardrail[s], recovery[s], -s)), False


# SFT v3: guardrail and parallel-call development scores limit which checkpoint may win.
V3_RULE = ('among checkpoints whose guardrail total is at most 3 cases below the untouched model and whose parallel-call '
           'development score is at most 8 cases below the untouched model, most strict recovery development successes; '
           'then the higher guardrail total; then the higher parallel score; then the earliest step; if none qualifies, the '
           'highest guardrail total, then parallel score, flagged')
ALLOWED_PARALLEL_DROP = 8
GENERAL_OTHERS_PER_BEHAVIOUR = 20


def general_subset(records):
    """All parallel development cases plus a few of every other behaviour."""
    groups = {}
    for record in records:
        if record['split'] != 'dev':
            raise ValueError('only development records may be used for selection')
        groups.setdefault(record['behaviour'], []).append(record)
    chosen = []
    for behaviour in sorted(groups):
        ranked = sorted(groups[behaviour], key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
        chosen += ranked if behaviour == 'parallel' else ranked[:GENERAL_OTHERS_PER_BEHAVIOUR]
    return chosen


def evaluate_general(records, factory, decoding, template, deadline=None, clock=time.monotonic, log=lambda m: None):
    """Score general function-calling development records; ``None`` if the deadline passes."""
    from . import m6_general3
    passed, by_behaviour, rows = 0, Counter(), []
    totals = Counter(r['behaviour'] for r in records)
    for index, record in enumerate(records):
        if deadline is not None and clock() >= deadline:
            return None
        generate = factory(case_seed(record['id'], 0, 42), dict(decoding), dict(template))
        reply = generate(record['messages'][:-1], record['tools'])
        ok = m6_general3.score(record, reply)
        passed += ok
        by_behaviour[record['behaviour']] += ok
        rows.append({'id': record['id'], 'behaviour': record['behaviour'], 'ok': ok, 'reply': reply})
        if (index + 1) % 50 == 0:
            log(f'{index + 1} of {len(records)} general development cases done')
    return {'rows': rows, 'total': len(records), 'passed': passed,
            'parallel': by_behaviour['parallel'], 'parallel_total': totals['parallel'],
            'by_behaviour': {b: [by_behaviour[b], totals[b]] for b in sorted(totals)}}


def select_v3(recovery, guardrail, parallel, untouched_guardrail, untouched_parallel):
    """Return ``(step, qualified)`` under ``V3_RULE``; inputs map step to a score."""
    if not recovery or not (set(recovery) == set(guardrail) == set(parallel)):
        raise ValueError('every checkpoint needs all three scores')
    qualified = [s for s in recovery if guardrail[s] >= untouched_guardrail - ALLOWED_GUARDRAIL_DROP
                 and parallel[s] >= untouched_parallel - ALLOWED_PARALLEL_DROP]
    if qualified:
        return max(qualified, key=lambda s: (recovery[s], guardrail[s], parallel[s], -s)), True
    return max(recovery, key=lambda s: (guardrail[s], parallel[s], recovery[s], -s)), False

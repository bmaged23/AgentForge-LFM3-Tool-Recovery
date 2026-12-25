"""Resumable matched-seed runner for a frozen recovery evaluation set.

The runner loads no model. The caller supplies generation, the runtime snapshot
and the model fingerprint, so it cannot certify GPU determinism, model
provenance, case quality or that nobody inspected the cases. Output rows hold
raw cases' trajectories and must be stored as privately as the cases themselves.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

from . import (holdout_arguments, holdout_choice, holdout_stateful, holdout_verification,
               holdout_workflow)
from .evaluation_protocol import case_seed, digest, verify_binding
from .evaluation_runtime import verify_runtime_compatibility

ENGINES = {'stateful': holdout_stateful, 'verification': holdout_verification,
           'workflow': holdout_workflow, 'decision': holdout_choice,
           'arguments': holdout_arguments}
BUDGETS = {'stateful': 'stateful_turns', 'verification': 'verification_turns',
           'workflow': 'workflow_turns', 'decision': 'decision_turns',
           'arguments': 'arguments_turns'}
SOURCE_FILES = ('src/agentforge/__init__.py', 'src/agentforge/tool_calls.py',
                'src/agentforge/holdout_stateful.py', 'src/agentforge/holdout_verification.py',
                'src/agentforge/holdout_workflow.py', 'src/agentforge/holdout_loop.py',
                'src/agentforge/holdout_choice.py', 'src/agentforge/holdout_arguments.py',
                'src/agentforge/evaluation_protocol.py',
                'src/agentforge/evaluation_runtime.py', 'src/agentforge/hf_backend.py',
                'src/agentforge/final_runner.py',
                'src/agentforge/secondary_metric.py')
CASES_KEY = 'evaluation_cases_canonical_sha256'


def check_generation_parity(prompts, reference, candidate):
    """Stop unless two greedy generators return identical token IDs.

    Run this on development prompts before spending GPU time, for example to
    compare cache-off reference code with a faster cached implementation. Equal
    output on these prompts does not prove equivalence on other inputs.
    """
    if not isinstance(prompts, list) or not prompts:
        raise ValueError('parity prompts required')
    lengths = []
    for index, prompt in enumerate(prompts):
        expected = list(reference(deepcopy(prompt)))
        actual = list(candidate(deepcopy(prompt)))
        if not expected:
            raise ValueError(f'parity prompt {index}: reference generated nothing')
        if expected != actual:
            first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                         min(len(expected), len(actual)))
            raise ValueError(f'parity prompt {index}: outputs differ at token {first}')
        lengths.append(len(expected))
    return {'status': 'identical', 'prompts': len(prompts), 'token_counts': lengths}


def _plan(protocol, entries):
    policy = protocol['case_seed_policy']
    replicates, master = policy.get('replicates'), policy.get('master_seed')
    if (policy.get('algorithm') != 'agentforge-eval-seed-v1' or type(replicates) is not int
            or not 1 <= replicates <= 100):
        raise ValueError('invalid seed policy')
    if not isinstance(entries, list) or not entries:
        raise ValueError('evaluation cases required')
    for entry in entries:
        if (not isinstance(entry, dict) or entry.get('pool') not in ENGINES
                or not isinstance(entry.get('case'), dict)
                or not isinstance(entry['case'].get('id'), str) or not entry['case']['id']):
            raise ValueError('invalid evaluation entry')
        budget = protocol['task_budgets'].get(BUDGETS[entry['pool']])
        if type(budget) is not int or budget < 1:
            raise ValueError('missing task budget: ' + entry['pool'])
    if len({entry['case']['id'] for entry in entries}) != len(entries):
        raise ValueError('duplicate case IDs')
    if digest(entries) != protocol['dataset_hashes'].get(CASES_KEY):
        raise ValueError('cases do not match the frozen dataset hash')
    # Whole replicates come first, and pools alternate within a replicate, so a
    # run stopped early covers as many cases and pools as possible.
    position, ranks = {}, []
    for entry in entries:
        ranks.append(position.setdefault(entry['pool'], 0))
        position[entry['pool']] += 1
    ordered = [entry for _, _, entry in sorted(
        (rank, index, entry) for index, (rank, entry) in enumerate(zip(ranks, entries)))]
    return [(entry, replicate, case_seed(entry['case']['id'], replicate, master))
            for replicate in range(replicates) for entry in ordered]


def _check_sources(protocol, project_root):
    for name in SOURCE_FILES:
        actual = hashlib.sha256((Path(project_root) / name).read_bytes()).hexdigest()
        if protocol['source_hashes'].get(name) != actual:
            raise ValueError('source hash mismatch: ' + name)


def _append(path, value):
    line = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n'
    with open(path, 'ab') as stream:
        stream.write(line.encode('utf-8'))
        stream.flush()
        os.fsync(stream.fileno())


def _saved_rows(path, plan):
    """Return saved rows, discarding only an unterminated final line."""
    if not path.exists():
        return []
    payload = path.read_bytes()
    complete = payload.rfind(b'\n') + 1
    rows = [json.loads(line) for line in payload[:complete].split(b'\n') if line]
    if len(rows) > len(plan):
        raise ValueError('saved rows exceed the evaluation plan')
    for row, (entry, replicate, seed) in zip(rows, plan):
        if (row.get('id'), row.get('replicate'), row.get('seed'), row.get('kind')) != (
                entry['case']['id'], replicate, seed, entry['pool']):
            raise ValueError('saved rows do not follow the evaluation plan')
    if complete != len(payload):
        with open(path, 'r+b') as stream:
            stream.truncate(complete)
    return rows


def run_frozen(frozen, entries, generate_factory, model_fingerprint, runtime,
               project_root, output_dir, max_seconds=None, clock=time.monotonic):
    """Evaluate every case and replicate, saving each trajectory as it finishes.

    ``generate_factory(seed, decoding, template_settings)`` must apply those
    settings and return ``generate(messages, tools) -> str``. If ``generate``
    has a ``usage`` list, it is saved with the row. Re-running with the same
    output directory resumes, provided protocol, model and runtime still match.
    ``max_seconds`` stops between trajectories; it cannot interrupt one.
    Success counts are returned only once the whole plan is complete.
    """
    if not isinstance(frozen, dict) or frozen.get('status') != 'frozen':
        raise ValueError('a frozen protocol is required')
    protocol, binding = frozen.get('protocol'), frozen.get('integrity_binding')
    verify_binding(protocol, binding)
    _check_sources(protocol, project_root)
    plan = _plan(protocol, entries)
    if not isinstance(model_fingerprint, str) or not model_fingerprint.strip():
        raise ValueError('model fingerprint required')
    verify_runtime_compatibility(runtime, runtime)
    if not callable(generate_factory):
        raise ValueError('generation factory required')
    if max_seconds is not None and not max_seconds > 0:
        raise ValueError('time limit must be positive')

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    header = {'protocol_sha256': binding['protocol_sha256'],
              'model_fingerprint': model_fingerprint, 'runtime': deepcopy(runtime)}
    header_path, rows_path = output / 'run.json', output / 'rows.jsonl'
    if header_path.exists():
        if json.loads(header_path.read_text()) != header:
            raise ValueError('output directory belongs to a different protocol, model or runtime')
    else:
        if rows_path.exists():
            raise ValueError('saved rows have no run header')
        temporary = output / 'run.json.partial'
        temporary.write_text(json.dumps(header, indent=2, sort_keys=True) + '\n')
        os.replace(temporary, header_path)
    rows = _saved_rows(rows_path, plan)

    start = clock()
    for entry, replicate, seed in plan[len(rows):]:
        if max_seconds is not None and clock() - start >= max_seconds:
            break
        generate = generate_factory(seed, deepcopy(protocol['decoding']),
                                    deepcopy(protocol['template_settings']))
        if not callable(generate):
            raise ValueError('generation factory must return a callable')
        kind = entry['pool']
        result = ENGINES[kind].rollout(deepcopy(entry['case']), generate,
                                       max_turns=protocol['task_budgets'][BUDGETS[kind]])
        row = {'id': entry['case']['id'], 'replicate': replicate, 'seed': seed, 'kind': kind,
               'result': result, 'usage': deepcopy(getattr(generate, 'usage', None))}
        _append(rows_path, row)
        rows.append(row)

    done = len(rows) == len(plan)
    summary = {'status': 'complete' if done else 'incomplete',
               'completed': len(rows), 'planned': len(plan)}
    if done:
        summary['successes'] = {kind: {
            'passed': sum(row['result']['success'] for row in rows if row['kind'] == kind),
            'total': sum(row['kind'] == kind for row in rows)}
            for kind in sorted({row['kind'] for row in rows})}
    return {**header, 'summary': summary, 'cases': rows}

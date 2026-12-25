"""Development-only parity check and timing run before the frozen baseline.

Uses dedicated development tool families. It never reads candidate or holdout
files, and its success counts are not evaluation results.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

from . import final_runner
from .evaluation_protocol import bind, digest
from .final_runner import BUDGETS, ENGINES, SOURCE_FILES, check_generation_parity, run_frozen

SEED = 'calibration-development-only-v1'
DEVELOPMENT_DOMAINS = {
    'stateful': {'development_meeting': ('book_meeting', 'meeting_status', 'meeting_id', 'room')},
    'verification': {'development_publication': ('paper_read', 'paper_verify', 'paper_id')},
    'workflow': {'development_archive': (
        'reserve_folder', 'folder_reservation_status', 'file_document', 'document_status', 'document_id', 'folder')},
    'decision': {'development_locker': (
        'locker_record', 'locker_code', 'building', ('Cedar', 'Birch'), 'access tier',
        'What is the {attribute} for locker {identity}?')},
    'arguments': {'development_studio': (
        'book_studio', 'booking_ref', 'session_date', 'length', {'short': 'L1', 'half': 'L2', 'full': 'L3'},
        'member_pin', 'Reserve a {choice} studio session under {identity} on {date}.')},
}
DECODING = {'dtype': 'float16', 'use_cache': True, 'do_sample': True, 'temperature': 0.1, 'top_k': 50,
            'repetition_penalty': 1.1, 'max_new_tokens': 512}
TEMPLATE = {'enable_thinking': False, 'trust_remote_code': False}
TASK_BUDGETS = {'stateful_turns': 5, 'verification_turns': 5, 'workflow_turns': 8,
                'decision_turns': 4, 'arguments_turns': 5}


@contextmanager
def development_domains():
    """Swap every engine to development tool families, then restore them."""
    original = {pool: module.DOMAINS for pool, module in ENGINES.items()}
    try:
        for pool, module in ENGINES.items():
            module.DOMAINS = DEVELOPMENT_DOMAINS[pool]
        yield
    finally:
        for pool, module in ENGINES.items():
            module.DOMAINS = original[pool]


def development_entries():
    """One case per pool and variant; call inside ``development_domains``."""
    entries = []
    for pool, module in ENGINES.items():
        for case in module.candidates(1, SEED):
            if case['tool_family'] not in DEVELOPMENT_DOMAINS[pool]:
                raise ValueError('non-development tool family')
            case['status'] = 'development_only'
            entries.append({'pool': pool, 'case': case})
    return entries


def parity_prompts(entries):
    """Distinct opening prompts plus one tool-result continuation per pool."""
    prompts, seen, continued = [], set(), set()
    for entry in entries:
        exposed = ENGINES[entry['pool']].model_input(entry['case'])
        opening = {'messages': exposed['prompt'], 'tools': exposed['tools']}
        key = json.dumps(opening, sort_keys=True)
        if key not in seen:
            seen.add(key)
            prompts.append(opening)
        if entry['pool'] not in continued:
            continued.add(entry['pool'])
            function = exposed['tools'][0]['function']
            arguments = {name: 'example' for name in function['parameters']['required']}
            prompts.append({'tools': exposed['tools'], 'messages': exposed['prompt'] + [
                {'role': 'assistant', 'content': '', 'tool_calls': [{
                    'id': 'call_0', 'type': 'function',
                    'function': {'name': function['name'], 'arguments': arguments}}]},
                {'role': 'tool', 'tool_call_id': 'call_0', 'content': '{"error": "timeout"}'}]})
    return prompts


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def timing_report(rows, planned):
    """Summarise measured generation time without reporting any scores."""
    pools = {}
    for row in rows:
        pools.setdefault(row['kind'], []).append(row['usage'])
    report = {'trajectories_timed': len(rows), 'trajectories_planned': planned, 'pools': {}}
    for pool, usages in sorted(pools.items()):
        calls = [call for usage in usages for call in usage]
        seconds = sum(call['seconds'] for call in calls)
        report['pools'][pool] = {
            'trajectories': len(usages), 'generations': len(calls),
            'seconds_per_trajectory': round(seconds / len(usages), 2),
            'output_tokens_per_second': round(sum(c['output_tokens'] for c in calls) / seconds, 2) if seconds else None,
            'generations_at_token_cap': sum(c['hit_cap'] for c in calls)}
    if len(report['pools']) == len(ENGINES):
        # Pools are equally sized in a final selection, so weight them equally.
        mean = sum(p['seconds_per_trajectory'] for p in report['pools'].values()) / len(ENGINES)
        report['mean_seconds_per_trajectory'] = round(mean, 2)
        report['projected_trajectories_per_gpu_hour'] = int(3600 / mean) if mean else None
    return report


def calibrate(output_dir, project_root, load_reference, load_candidate, runtime,
              parity_tokens=96, max_seconds=900, log=print, clock=time.monotonic,
              require_parity=True):
    """Check cached generation against the reference, then time development runs.

    ``load_reference`` and ``load_candidate`` return ``(backend, release)``.
    The reference runs with the cache off and the candidate with it on. With
    ``require_parity`` a difference raises before any timing; without it the
    differences are recorded and reported next to the timing for review.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    with development_domains():
        entries = development_entries()
        prompts = parity_prompts(entries)
        outputs = {}
        for name, loader, use_cache in (('reference', load_reference, False), ('candidate', load_candidate, True)):
            log(f'loading {name} model')
            backend, release = loader()
            outputs[name] = []
            for index, prompt in enumerate(prompts):
                outputs[name].append(backend.greedy(prompt, parity_tokens, use_cache))
                log(f'{name} parity prompt {index + 1}/{len(prompts)}: {len(outputs[name][-1])} tokens')
            if name == 'reference':
                release()
                del backend
        matches = [a == b for a, b in zip(outputs['reference'], outputs['candidate'])]
        _write(output / 'parity.json', {'prompts': len(prompts), 'identical': sum(matches),
                                        'max_new_tokens': parity_tokens, 'matches': matches, **outputs})
        log(f'parity: {sum(matches)}/{len(prompts)} identical')
        if require_parity:
            check_generation_parity(list(range(len(prompts))),
                                    outputs['reference'].__getitem__, outputs['candidate'].__getitem__)
        elif not all(matches):
            log('WARNING: parity differences recorded; timing continues and needs review')

        protocol = {
            'base_model': 'LiquidAI/LFM3-1.7B', 'base_revision': 'calibration', 'tokenizer_revision': 'calibration',
            'template_settings': TEMPLATE, 'decoding': DECODING,
            'case_seed_policy': {'algorithm': 'agentforge-eval-seed-v1', 'master_seed': 42, 'replicates': 1},
            'task_budgets': {key: TASK_BUDGETS[key] for key in BUDGETS.values()},
            'parser': 'calibration', 'scorers': {pool: module.VERSION for pool, module in ENGINES.items()},
            'dataset_hashes': {final_runner.CASES_KEY: digest(entries)},
            'source_hashes': {name: hashlib.sha256((Path(project_root) / name).read_bytes()).hexdigest()
                              for name in SOURCE_FILES}}
        frozen = {'status': 'frozen', 'protocol': protocol, 'integrity_binding': bind(protocol)}
        # Interleave pools so a time limit still measures each of them.
        log('timing development trajectories')
        result = run_frozen(frozen, entries, backend.factory, 'calibration-base', runtime,
                            project_root, output / 'timing-run', max_seconds=max_seconds, clock=clock)
        report = timing_report(result['cases'], result['summary']['planned'])
        report['parity'] = {'identical': sum(matches), 'prompts': len(prompts), 'required': require_parity}
        _write(output / 'timing.json', {**report, 'runtime': runtime, 'decoding': DECODING,
               'limitations': ['one development case per pool and variant; real task lengths may differ']})
        log(json.dumps(report))
        return report

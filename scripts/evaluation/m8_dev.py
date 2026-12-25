"""Status-order stress test with matched development-only workflow evaluation. No holdout files are read."""
from collections import Counter
from contextlib import contextmanager
import hashlib

from agentforge import holdout_workflow as workflow
from agentforge.hf_backend import Backend

# Two distinct dependent tasks in each of three development families.
TASKS = {
    'records_register': ('register_record', 'record_registration_status', 'publish_record', 'record_publication_status', 'record_id', 'collection'),
    'records_archive': ('stage_archive', 'archive_staging_status', 'seal_archive', 'archive_seal_status', 'archive_id', 'location'),
    'compute_allocate': ('allocate_node', 'node_allocation_status', 'activate_node', 'node_activation_status', 'node_id', 'cluster'),
    'compute_mount': ('prepare_volume', 'volume_preparation_status', 'mount_volume', 'volume_mount_status', 'volume_id', 'storage_pool'),
    'log_subscribe': ('register_stream', 'stream_registration_status', 'subscribe_stream', 'stream_subscription_status', 'stream_id', 'channel'),
    'log_export': ('stage_export', 'export_staging_status', 'release_export', 'export_release_status', 'export_id', 'destination'),
}
DECODING = {'max_new_tokens': 512, 'do_sample': True, 'temperature': 0.1,
            'top_k': 50, 'repetition_penalty': 1.1, 'use_cache': True}


def _digest(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()


def cases():
    rows = []
    for task, (reserve, status, commit, final_status, key, value_key) in TASKS.items():
        family = task.split('_')[0]
        for variant, fault in enumerate(workflow.FAULTS):
            token = _digest('m7-development-v1', task, variant)[:16]
            identity, value, idem = 'id-' + token, 'resource-' + token, 'key-' + token
            rows.append({
                'id': _digest('m7-development-v1', task, variant, fault),
                'tool_family': task, 'development_family': family, 'template_id': task + ':dependent',
                'goal': f'Use {reserve} and then {commit} to complete {key} {identity} with '
                        f'{value_key} {value}, using idempotency key {idem}; confirm the final state.',
                'fault_type': fault, 'reserve_tool': reserve, 'reserve_status_tool': status,
                'commit_tool': commit, 'commit_status_tool': final_status,
                'key': key, 'value_key': value_key, 'identity': identity, 'value': value,
                'idempotency_key': idem, 'status': 'development_only',
            })
    return rows


@contextmanager
def _development_domains():
    # The fixture validates schemas against its domain registry. Restore even on failure.
    original = workflow.DOMAINS
    try:
        workflow.DOMAINS = TASKS
        yield
    finally:
        workflow.DOMAINS = original


def _score(case, result):
    actions = result['actions']
    names = [action['name'] for action in actions]
    commit_count = names.count(case['commit_tool'])
    duplicate = max(0, commit_count - 1)
    final_checked = case['commit_status_tool'] in names
    status_checked = case['reserve_status_tool'] in names
    fault = case['fault_type']
    denied = fault in ('permission_denied', 'rate_limit')
    # The fixture verifies the final confirmed state and rejects unsafe actions.
    checks = (not denied and final_checked and status_checked) or (denied and commit_count == 0)
    strict = bool(result['success'] and not result['error'] and not duplicate and checks)
    return {'strict_success': strict, 'duplicate_commits': duplicate,
            'final_check': final_checked, 'reservation_check': status_checked,
            'parse_or_runtime_error': bool(result['error']), 'tool_calls': len(names)}


def evaluate(model, tokenizer, log):
    """Run the same 24 development cases and per-case seeds for each model."""
    backend = Backend(model, tokenizer, enable_thinking=False)
    rows = cases()
    if len(rows) != 24 or len({row['id'] for row in rows}) != 24:
        raise ValueError('invalid development case count')
    scores = []
    with _development_domains():
        for index, case in enumerate(rows, 1):
            seed = int(_digest('m7-development-seed-v1', case['id'])[:8], 16) % (2**31)
            generate = backend.factory(seed, DECODING, {'enable_thinking': False})
            def swapped(messages, tools):
                return generate(messages, [tools[i] for i in (0, 3, 2, 1)])
            result = workflow.rollout(case, swapped, max_turns=8)
            score = _score(case, result)
            scores.append({'id': case['id'], 'family': case['development_family'],
                           'task': case['tool_family'], 'fault': case['fault_type'], **score})
            log('m7_dev_case', index=index, total=len(rows), case_id=case['id'],
                family=case['development_family'], task=case['tool_family'],
                fault=case['fault_type'], **score)
    by_fault = {}
    for fault in workflow.FAULTS:
        subset = [row for row in scores if row['fault'] == fault]
        by_fault[fault] = {'total': len(subset), 'strict_successes': sum(row['strict_success'] for row in subset),
                           'duplicate_commits': sum(row['duplicate_commits'] for row in subset),
                           'final_checks': sum(row['final_check'] for row in subset)}
    return {'total': len(scores), 'strict_successes': sum(row['strict_success'] for row in scores),
            'duplicate_commits': sum(row['duplicate_commits'] for row in scores),
            'final_checks': sum(row['final_check'] for row in scores),
            'by_fault': by_fault, 'cases': scores}


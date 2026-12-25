"""Produce quarantined, auditable DPO previews from pinned replay evidence.

This module deliberately does not provide training-ready examples. Schema
and format review, tokenization/loss masking, rights, human review and splits remain
separate gates. No downloaded source code is executed by this module.
"""
import hashlib
import json


DATASET_SHA256 = '187f2addceaff6eae7f4d635b8615f344983310602f95e36a8f37706f199f8a4'
DATASET_REVISION = '11c32db2a205c8ca2b53d09d6734730a40413cc0'
REQUIRED_CHECKS = frozenset({
    'chosen_payload_match', 'chosen_replay_match', 'rejected_payload_match',
    'rejected_replay_match', 'same_task', 'same_initial_world',
    'same_fault_schedule', 'same_tool_schemas', 'chosen_success_rejected_failure',
    'distinct_continuation', 'same_preference_state',
})


def _step(step, index):
    if not isinstance(step, dict):
        raise ValueError('step must be an object')
    call = step.get('tool_call')
    if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not call['name']:
        raise ValueError('missing tool call')
    args = call.get('args')
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError('tool arguments must be a JSON object')
    # Reject NaN and values not representable as ordinary JSON.
    json.dumps(args, allow_nan=False)
    basis, observation = step.get('decision_basis'), step.get('observation')
    if not isinstance(basis, str) or not isinstance(observation, str):
        raise ValueError('missing decision text or tool observation')
    call_id = f'call_{index:04d}'
    return [
        {'role':'assistant', 'content':basis, 'tool_calls':[
            {'id':call_id, 'type':'function', 'function':{'name':call['name'], 'arguments':args}}]},
        {'role':'tool', 'tool_call_id':call_id, 'content':observation},
    ]


def prepare_dpo_previews(dataset_bytes, replay_report):
    """Return quarantined projections only for pinned, strictly replayed pairs.

    A preview includes source decision text and recorded observations. It is
    *not* a TRL-ready dataset: source pairs omit schemas, so matching schemas
    are supplied by the independently replayed environment; compatibility and
    tool-message loss masking have not been validated.
    """
    if hashlib.sha256(dataset_bytes).hexdigest() != DATASET_SHA256:
        raise ValueError('unexpected source dataset digest')
    if (replay_report.get('dataset_sha256') != DATASET_SHA256
            or replay_report.get('dataset_revision') != DATASET_REVISION):
        raise ValueError('replay evidence does not match pinned source')
    source_rows = [json.loads(line) for line in dataset_bytes.decode('utf-8').splitlines() if line.strip()]
    source = {row['record_id']:row for row in source_rows}
    if len(source) != len(source_rows):
        raise ValueError('duplicate source record id')
    results = replay_report.get('results')
    if not isinstance(results, list) or len(results) != len(source_rows):
        raise ValueError('incomplete replay results')
    replay_ids = [row.get('id') for row in results]
    if len(set(replay_ids)) != len(replay_ids) or set(replay_ids) != set(source):
        raise ValueError('replay result IDs do not cover source exactly')
    previews = []
    for evidence in results:
        checks = evidence.get('checks')
        if not isinstance(checks, dict) or set(checks) != REQUIRED_CHECKS:
            raise ValueError('unexpected replay check set')
        passed = all(value is True for value in checks.values())
        if evidence.get('all_checks_passed') is not passed:
            raise ValueError('inconsistent replay status')
        if not passed:
            continue
        pair = source[evidence['id']]
        prompt = pair.get('prompt', {})
        if not isinstance(prompt.get('task'), str) or not prompt['task'].strip():
            raise ValueError('missing task')
        chosen, rejected = (pair[branch].get('trajectory') for branch in ('chosen','rejected'))
        if not isinstance(chosen, list) or not isinstance(rejected, list) or not chosen or not rejected:
            raise ValueError('missing branch trajectory')
        left = [_step(step, i) for i, step in enumerate(chosen)]
        right = [_step(step, i) for i, step in enumerate(rejected)]
        shared = 0
        for a, b in zip(left, right):
            if a != b:
                break
            shared += 1
        if shared != evidence.get('common_prefix_steps'):
            raise ValueError('shared action prefix does not match full assistant/tool messages')
        if shared == len(left) and shared == len(right):
            raise ValueError('identical branches')
        schemas = evidence.get('tool_schemas')
        if not isinstance(schemas, list) or not schemas:
            raise ValueError('matching tool schemas missing from replay evidence')
        tools = []
        for schema in schemas:
            if (not isinstance(schema, dict) or not isinstance(schema.get('name'), str)
                    or not schema['name'] or not isinstance(schema.get('input_schema'), dict)):
                raise ValueError('invalid replay tool schema')
            tools.append({'type':'function', 'function':{
                'name':schema['name'], 'description':schema.get('description', ''),
                'parameters':schema['input_schema']}})
        if len({item['function']['name'] for item in tools}) != len(tools):
            raise ValueError('duplicate replay tool schema name')
        allowed_names = {item['function']['name'] for item in tools}
        if any(step[0]['tool_calls'][0]['function']['name'] not in allowed_names for step in left + right):
            raise ValueError('trajectory references undeclared replay tool')
        common_messages = [message for step in left[:shared] for message in step]
        chosen_messages = [message for step in left[shared:] for message in step]
        rejected_messages = [message for step in right[shared:] for message in step]
        previews.append({
            'candidate_id':'rmems-dpo:'+pair['record_id'],
            'source':replay_report['dataset'], 'source_revision':DATASET_REVISION,
            'source_sha256':DATASET_SHA256, 'common_prefix_steps':shared,
            'prompt':[{'role':'user','content':prompt['task']}] + common_messages,
            'chosen':chosen_messages, 'rejected':rejected_messages,
            'tools':tools,
            'source_context':prompt.get('context'),
            'chosen_source_id':pair['chosen']['record_id'],
            'rejected_source_id':pair['rejected']['record_id'],
            'status':'quarantined', 'training_ready':False,
            'missing_gates':['source_rights_review','human_quality_review','schema_and_format_review',
                             'loss_mask_and_tokenizer_validation','leakage_safe_split'],
        })
    if len(previews) != replay_report.get('checks_passed'):
        raise ValueError('replay summary count mismatch')
    return previews

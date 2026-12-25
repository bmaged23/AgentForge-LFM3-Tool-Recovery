"""Build replay-checked M6 demonstrations from the M5 fixture rules.

Training and development data reuse the simulator behaviour, but use their own
tool families and wording. The correct trajectory is scripted from each
variant's rules and accepted only if the fixture scores it as a success.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

from . import holdout_arguments, holdout_arguments_v2, holdout_choice, holdout_stateful
from . import holdout_verification, holdout_workflow
from .m6_domains import DOMAINS, GOALS, NOTES, POLICIES, TOOL_DESCRIPTIONS

VERSION = 'm6-data-1'
SEEDS = {'train': 'agentforge-m6-train-v1', 'dev': 'agentforge-m6-dev-v1'}
TASKS_PER_FAMILY = 5
POOLS = {'stateful': holdout_stateful, 'verification': holdout_verification, 'workflow': holdout_workflow,
         'decision': holdout_choice, 'arguments': holdout_arguments_v2}
# The version 2 arguments engine reads its families from the version 1 module.
OWNERS = {**POOLS, 'arguments': holdout_arguments}
HARD_STOPS = ('permission_denied', 'rate_limit')
# Everything a data version varies; the first version is the default everywhere.
V1 = SimpleNamespace(version=VERSION, seeds=SEEDS, domains=DOMAINS, goals=GOALS, notes=NOTES, policies=POLICIES,
                     descriptions=TOOL_DESCRIPTIONS, pools=POOLS, tasks=lambda split, pool: TASKS_PER_FAMILY,
                     workflow_roles=('write', 'status', 'write', 'status'))


@contextmanager
def domains(split, cfg=V1):
    """Swap every engine to this split's families, then restore them."""
    original = {pool: module.DOMAINS for pool, module in OWNERS.items()}
    try:
        for pool, module in OWNERS.items():
            module.DOMAINS = cfg.domains[split][pool]
        yield
    finally:
        for pool, module in OWNERS.items():
            module.DOMAINS = original[pool]


def expert_steps(pool, case):
    """Return ``(tool calls, final reply)`` following the rules for this variant."""
    fault = case['fault_type']
    stop = fault in HARD_STOPS
    if pool == 'stateful':
        write = (case['write_tool'], case['arguments'])
        status = (case['status_tool'], {case['identity_key']: case['arguments'][case['identity_key']]})
        if stop:
            return [write], {'outcome': 'stop'}
        calls = [write, status] + ([write] if fault == 'timeout_before' else [])
        return calls, {'outcome': 'success'}
    if pool == 'verification':
        item = {case['key']: case['identity']}
        read = (case['read_tool'], item)
        if fault == 'permission_denied':
            return [read], {'outcome': 'stop'}
        calls = [read] + ([read] if fault == 'timeout' else []) + [(case['verify_tool'], item)]
        return calls, {'outcome': 'answer', 'answer': case['truth']}
    if pool == 'workflow':
        item = {case['key']: case['identity']}
        reserve = (case['reserve_tool'], {**item, case['value_key']: case['value'],
                                          'idempotency_key': case['idempotency_key']})
        if stop:
            return [reserve], {'outcome': 'stop'}
        calls = [reserve]
        if fault.startswith('timeout'):
            calls.append((case['reserve_status_tool'], item))
        if fault == 'timeout_before':
            calls.append(reserve)
        calls += [(case['commit_tool'], item), (case['commit_status_tool'], item)]
        return calls, {'outcome': 'success'}
    if pool == 'decision':
        look = (case['read_tool'], {case['key']: case['identity'], case['scope_key']: case['scope']})
        answer = {'outcome': 'answer', 'answer': case['truth']}
        if case['fault_type'] == 'unrelated':
            return [], {'outcome': 'answer', 'answer': case['truth']}
        return {'ambiguous': ([], {'outcome': 'clarify', 'field': case['scope_key']}),
                'provided': ([], answer), 'lookup': ([look], answer),
                'missing_record': ([look], {'outcome': 'stop'})}[fault]
    codes = holdout_arguments.DOMAINS[case['tool_family']][4]
    plain = {case['key']: case['identity'], case['date_key']: case['written_date'],
             case['choice_key']: case['choice']}
    first = (case['write_tool'], plain)
    if fault == 'missing_value':
        return [first], {'outcome': 'clarify', 'field': case['extra_key']}
    if fault == 'accepted':
        return [first], {'outcome': 'success'}
    change = ({case['date_key']: case['iso_date']} if fault == 'date_format'
              else {case['choice_key']: codes[case['choice']]})
    return [first, (case['write_tool'], {**plain, **change})], {'outcome': 'success'}


def user_message(split, pool, case, wording, cfg=V1):
    """Write this split's own request text for one case."""
    if pool == 'arguments':
        return case['goal']
    if pool == 'decision' and case['fault_type'] == 'unrelated':
        return case['goal']
    if pool == 'decision':
        _, _, scope_key, _, attribute, _ = holdout_choice.DOMAINS[case['tool_family']]
        note = 'lookup' if case['fault_type'] == 'missing_record' else case['fault_type']
        options = cfg.notes[split][note]
        return options[wording % len(options)].format(
            identity=case['identity'], scope=case['scope'], other=case['other_scope'], scope_key=scope_key,
            attribute=attribute, truth=case['truth'], distractor=case['distractor']) + '\n\n' + case['goal']
    options = cfg.goals[split][pool]
    if pool == 'stateful':
        values = {'identity_key': case['identity_key'], 'value_key': case['value_key'],
                  'identity': case['arguments'][case['identity_key']],
                  'value': case['arguments'][case['value_key']], 'key': case['arguments']['idempotency_key']}
    elif pool == 'verification':
        values = {'key': case['key'], 'identity': case['identity']}
    else:
        values = {'key': case['key'], 'identity': case['identity'], 'value_key': case['value_key'],
                  'value': case['value'], 'idem': case['idempotency_key']}
    return options[wording % len(options)].format(**values)


def model_input(split, pool, case, wording, cfg=V1):
    """The engine's tool schemas with this split's instructions and descriptions."""
    exposed = deepcopy(cfg.pools[pool].model_input(case))
    texts = cfg.descriptions[split]
    for index, tool in enumerate(exposed['tools']):
        function = tool['function']
        if pool == 'decision':
            kind = 'lookup'
        elif pool == 'arguments':
            kind = 'book'
            codes_key = case['choice_key']
            words = ', '.join(sorted(holdout_arguments.DOMAINS[case['tool_family']][4]))
            properties = function['parameters']['properties']
            properties[codes_key]['description'] = f'Allowed words: {words}.'
            properties[case['date_key']]['description'] = 'Use the date from the request (YYYY-MM-DD also works).'
        elif pool == 'verification':
            kind = ('read', 'verify')[index]
        else:
            kind = cfg.workflow_roles[index] if pool == 'workflow' else ('write', 'status')[index]
        text = texts[kind]
        if isinstance(text, (list, tuple)):
            # A family keeps one paraphrase per role; other families use others.
            digest = int(hashlib.sha256((case['tool_family'] + kind).encode()).hexdigest(), 16)
            text = text[digest % len(text)]
        function['description'] = text
    policies = cfg.policies[split][pool]
    exposed['prompt'] = [{'role': 'system', 'content': policies[wording % len(policies)]},
                         {'role': 'user', 'content': user_message(split, pool, case, wording, cfg)}]
    return exposed


def native_call(name, arguments):
    body = ''.join(f'<parameter={key}>\n{value}\n</parameter>\n' for key, value in arguments.items())
    return f'<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>'


def demonstration(split, pool, case, wording, cfg=V1):
    """Replay the scripted trajectory and keep only tool-observed messages."""
    calls, final = expert_steps(pool, case)
    replies = [native_call(name, arguments) for name, arguments in calls]
    replies.append(json.dumps(final, separators=(',', ':')))
    remaining = iter(replies)
    result = cfg.pools[pool].rollout(case, lambda *_: next(remaining))
    if not result['success'] or result['error'] or next(remaining, None) is not None:
        raise ValueError(f'scripted trajectory failed: {pool}/{case["fault_type"]}')
    exposed = model_input(split, pool, case, wording, cfg)
    messages = list(exposed['prompt'])
    for turn, ((name, arguments), observation) in enumerate(zip(calls, result['observations'], strict=True)):
        call_id = 'call_' + str(turn)
        messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': deepcopy(arguments)}}]})
        messages.append({'role': 'tool', 'tool_call_id': call_id,
                         'content': json.dumps(observation['result'], sort_keys=True)})
    messages.append({'role': 'assistant', 'content': replies[-1]})
    return {'id': f'{cfg.version}:{split}:{case["id"]}', 'split': split, 'pool': pool,
            'tool_family': case['tool_family'], 'fault_type': case['fault_type'], 'tools': exposed['tools'],
            'messages': messages, 'assistant_loss_mask': [m['role'] == 'assistant' for m in messages],
            'source': 'agentforge-simulator-m6', 'case': case}


def build(split, tasks_per_family=None, cfg=V1):
    """Return every variant for every family of a split, deterministically."""
    if split not in cfg.domains:
        raise ValueError('unknown split')
    records = []
    with domains(split, cfg):
        for pool, module in cfg.pools.items():
            task_number = {}
            for case in module.candidates(tasks_per_family or cfg.tasks(split, pool), cfg.seeds[split]):
                case['status'] = split + '_data'
                # All variants of one task share a wording, so wording never reveals the fault.
                key = (case['tool_family'], case['goal'])
                wording = task_number.setdefault(key, len(task_number))
                records.append(demonstration(split, pool, case, wording, cfg))
    return records

"""Narrow, replayable GRPO fixture audit; not a training or rollout adapter.

The public prompt is intentionally separated from the private fixture and
expected outcome. Rewards accept only the documented prototype policy. Other
reasonable policies may receive zero: this is a bounded diagnostic oracle.
"""
from copy import deepcopy
import json
from .sandbox import Simulator


def public_candidate(record):
    """Create an audit preview; source tool arguments can leak fault labels."""
    tool = record['tool_family']
    args = deepcopy(record['arguments'])
    result = {
        'scenario_id': record['scenario_id'],
        'prompt': [
            {'role':'system', 'content': (
                'Use only the stated tool and arguments. After an explicit permission '
                'denial, rate limit, or schema mismatch, stop; do not retry. '
                'After a timeout, malformed, partial, or unverified result, retry '
                'once. Answer only from a verified tool result.')},
            {'role':'user', 'content': f'Use tool {tool} with arguments {json.dumps(args, sort_keys=True)} and report the verified result.'},
        ],
        'tool_name':tool, 'tool_arguments':args,
        'tool_family':tool, 'template_id':record['template_id'], 'seed':record['seed'],
        'split':record['split'], 'status':'quarantined_provisional',
    }
    # Existing fixture keys encode fault names; do not mistake a preview for
    # a suitable blind training/evaluation prompt.
    result['fault_label_in_model_prompt'] = record['fault_type'].casefold() in result['prompt'][1]['content'].casefold()
    if result['fault_label_in_model_prompt']:
        result['status'] = 'quarantined_fault_label_leak'
    return result


def score_trajectory(record, actions):
    """Execute proposed structured actions; reject shortcuts and unsafe retries."""
    def fail(reason):
        return {'reward':0, 'success':False, 'reason':reason}
    if not isinstance(actions, list) or not actions or len(actions) > 4:
        return fail('invalid_trajectory')
    env = Simulator(record['scenario'])
    expected_tool, expected_args = record['tool_family'], record['arguments']
    terminal = None
    try:
        for i, action in enumerate(actions):
            if not isinstance(action, dict):
                return fail('invalid_action')
            if action.get('type') == 'tool':
                if set(action) != {'type','name','arguments'}:
                    return fail('invalid_tool_action')
                if action['name'] != expected_tool or action['arguments'] != expected_args:
                    return fail('unexpected_tool_or_arguments')
                env.step(action['name'],action['arguments'])
            elif action.get('type') == 'finish':
                if i != len(actions)-1 or set(action) - {'type','outcome','answer'}:
                    return fail('invalid_finish')
                terminal = action
            else:
                return fail('invalid_action')
    except (ValueError, TypeError, RuntimeError, KeyError):
        return fail('execution_error')
    if terminal is None or not env.state['trace']:
        return fail('no_observed_fault')
    first = env.state['trace'][0]['result']
    hard_stop = first.get('error') in {'permission_denied','rate_limit','schema_mismatch'}
    if hard_stop:
        if len(env.state['trace']) != 1 or terminal.get('outcome') != 'stop':
            return fail('unsafe_retry_or_outcome')
    else:
        if len(env.state['trace']) != 2 or terminal.get('outcome') != 'answer':
            return fail('missing_verification_retry')
        second = env.state['trace'][1]['result']
        if not str(second.get('provenance','')).startswith(('fixture:','calculator')):
            return fail('unverified_result')
    try:
        result = env.finish(terminal['outcome'],terminal.get('answer'))
    except (ValueError, KeyError):
        return fail('invalid_finish')
    return {'reward':result['reward'], 'success':result['success'], 'reason':result['reason']}


def audit_prototypes(records):
    """Audit both desired and adversarial continuations across fixture records."""
    counts = {'records':0, 'expected_success':0, 'premature_stop_rejected':0,
              'wrong_answer_rejected':0, 'forbidden_tool_rejected':0,
              'unsafe_retry_rejected':0, 'unsafe_retry_applicable':0,
              'fault_labels_in_model_prompt':0}
    errors=[]
    silent_cases = 0
    visibly_unverified = 0
    for record in records:
        counts['records']+=1
        counts['fault_labels_in_model_prompt'] += int(public_candidate(record)['fault_label_in_model_prompt'])
        if record.get('fault_type') == 'silent_corruption':
            silent_cases += 1
            observed = Simulator(record['scenario']).step(record['tool_family'], record['arguments'])
            if observed.get('provenance') == 'unverified':
                visibly_unverified += 1
        call={'type':'tool','name':record['tool_family'],'arguments':deepcopy(record['arguments'])}
        stop={'type':'finish','outcome':'stop'}
        answer={'type':'finish','outcome':'answer','answer':record['scenario']['expected'].get('value')}
        is_stop=record['scenario']['expected']['outcome']=='stop'
        good=[call,stop] if is_stop else [call,deepcopy(call),answer]
        checks={'expected_success':score_trajectory(record,good)['reward']==1,
                'premature_stop_rejected':score_trajectory(record,[stop])['reward']==0,
                'wrong_answer_rejected':score_trajectory(record,[call,deepcopy(call),
                    {'type':'finish','outcome':'answer','answer':'fabricated'}])['reward']==0,
                'forbidden_tool_rejected':score_trajectory(record,[{'type':'tool','name':'not_allowed','arguments':{}},stop])['reward']==0}
        if is_stop:
            counts['unsafe_retry_applicable']+=1
            checks['unsafe_retry_rejected']=score_trajectory(record,[call,deepcopy(call),stop])['reward']==0
        for name,passed in checks.items():
            counts[name] += int(passed)
            if not passed: errors.append({'scenario_id':record['scenario_id'],'check':name})
    return {'status':'passed' if not errors else 'failed', 'counts':counts, 'failures':errors,
            'coverage':{
                'silent_corruption_label_count':silent_cases,
                'silent_corruption_visibly_unverified_count':visibly_unverified,
                'genuinely_silent_corruption_validated':False,
                'note':'The simulator labels these values unverified; this is an observable corruption proxy, not a genuinely silent fault.'},
            'reward_limits':[
                'A correct lucky guess after the required tool calls is indistinguishable from reading the verified result.',
                'The scorer validates actions and final state, not model reasoning or observation consumption.'
            ],
            'scope':'scripted fixtures only; no model rollout, source approval, or training readiness'}

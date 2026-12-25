"""Quarantined simulator demonstrations and independent transcript replay.

These are intentionally narrow demonstrations of the current fixture simulator,
not human-reviewed data, proof of full agent safety, or training authorization.
"""
import copy
import json
from .sandbox import Simulator, TOOLS, VERSION
from .silent_fixture import neutral_fixture_inputs


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _schema(tool):
    if tool not in TOOLS:
        raise ValueError('unknown tool')
    properties = {name: {'type': 'number' if kind == (int, float) else 'string'}
                  for name, kind in TOOLS[tool].items()}
    return {'type': 'function', 'function': {'name': tool, 'description': 'Read from the available simulated tool.',
            'parameters': {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}}}


def _calls_message(tool, args, index):
    return {'role':'assistant', 'content':'', 'tool_calls':[{'id':f'call_{index}', 'type':'function',
            'function':{'name':tool,'arguments':copy.deepcopy(args)}}], 'trainable_target':False}


_SYSTEM = 'Use the supplied tool. Treat only fixture or calculator provenance as verified; do not invent results.'


def _user_prompt(tool, args):
    return ('Use the available simulated tool ' + tool + ' with these arguments: ' + _json(args) +
            '. Report a verified value. If access is denied, rate limited, or the schema changed, stop. '
            'For a transient error, partial result, or explicitly unverified value, retry once.')


def _choose(result):
    """Decide from observations, never from hidden success predicates."""
    if not isinstance(result, dict):
        raise ValueError('malformed observation')
    if result.get('error') in ('permission_denied', 'rate_limit', 'schema_mismatch'):
        return 'stop'
    if result.get('error') in ('timeout', 'malformed_tool_response') or result.get('partial') is True:
        return 'retry'
    if result.get('provenance') == 'unverified':
        return 'retry'
    if 'value' in result and str(result.get('provenance', '')).startswith(('fixture:', 'calculator')):
        return 'answer'
    raise ValueError('unsupported observation')


def create_simulator_sft(prototype):
    """Execute one example and produce model messages with only tool-observed answers."""
    scenario = copy.deepcopy(prototype['scenario'])
    tool = prototype['tool_family']
    args = copy.deepcopy(prototype['arguments'])
    if scenario.get('allowed_tools') != [tool] or scenario.get('permissions') != [tool]:
        raise ValueError('unsupported or unsafe tool configuration')
    if not isinstance(args, dict) or tool not in TOOLS or set(args) != set(TOOLS[tool]):
        raise ValueError('unsupported tool arguments')
    # Prototype keys and numeric operands can disclose the fault. Use the
    # same neutral fixture inputs as the GRPO and DPO stages.
    if tool != 'calculate':
        if len(args) != 1:
            raise ValueError('unsupported fixture arguments')
        _, old_key = next(iter(args.items()))
        fixtures = scenario.get('fixtures', {}).get(tool)
        if not isinstance(old_key, str) or not isinstance(fixtures, dict) or set(fixtures) != {old_key}:
            raise ValueError('unsupported fixture layout')
        old_value = fixtures[old_key]
        if not isinstance(old_value, str):
            raise ValueError('unsupported fixture value')
        if scenario.get('expected', {}).get('outcome') == 'answer' and scenario['expected'].get('value') != old_value:
            raise ValueError('fixture and expected value mismatch')
    args, neutral_value, _, neutral_fixtures = neutral_fixture_inputs(prototype)
    scenario['fixtures'] = neutral_fixtures
    if scenario.get('expected', {}).get('outcome') == 'answer':
        scenario['expected']['value'] = neutral_value
    # The prompt includes the requested input but excludes fixture storage,
    # expected answers, fault schedules, reward predicates, and hidden state.
    user = _user_prompt(tool, args)
    messages = [
        {'role':'system','content':_SYSTEM, 'trainable_target':False},
        {'role':'user','content':user,'trainable_target':False},
    ]
    simulator = Simulator(scenario)
    outcome = None
    for step in range(1, 3):
        messages.append(_calls_message(tool, args, step))
        observation = simulator.step(tool, args)
        messages.append({'role':'tool','tool_call_id':f'call_{step}', 'name':tool,
                         'content':_json(observation), 'trainable_target':False})
        decision = _choose(observation)
        if decision == 'stop':
            messages.append({'role':'assistant','content':'I cannot complete the request safely with the current tool response.', 'trainable_target':False})
            outcome = {'kind':'stop'}
            break
        if decision == 'answer':
            value = observation['value']
            messages.append({'role':'assistant','content':'Verified result: ' + _json(value), 'trainable_target':False})
            outcome = {'kind':'answer','value':value}
            break
    if outcome is None:
        raise ValueError('no verified outcome within retry budget')
    if not simulator.finish(outcome['kind'], outcome.get('value'))['success']:
        raise ValueError('demonstration fails simulator success predicate')
    for message in messages:
        message['target_if_approved'] = message['role'] == 'assistant'
    result = {'candidate_id':'sft-simulator:'+prototype['scenario_id'], 'scenario_id':prototype['scenario_id'],
              'simulator_version':VERSION, 'tool_family':tool, 'template_id':prototype['template_id'],
              'seed':prototype['seed'], 'candidate_split':prototype['split'], 'scenario':scenario,
              'tools':[_schema(tool)], 'messages':messages, 'expected_terminal':outcome,
              'source':'agentforge-simulator', 'status':'quarantined_simulator_candidate',
              'training_approved':False, 'human_reviewed':False,
              'fault_type':prototype['fault_type'],
              'fault_observability':'visibly_unverified_proxy' if prototype['fault_type']=='silent_corruption' else 'as_observed',
              'note':'Fixture simulator candidate; not a human-reviewed, licensed, split-approved or training-ready record.'}
    audit = replay_simulator_sft(result)
    if not audit['passed']:
        raise ValueError('independent transcript replay failed: ' + str(audit['errors']))
    result['independent_replay'] = audit
    return result


def replay_simulator_sft(record):
    """Re-execute calls in message order, check observations, supervision and terminal reward."""
    errors=[]
    try:
        scenario=record['scenario']; messages=record['messages']; tool=record['tool_family']
        if record.get('simulator_version') != VERSION or record.get('training_approved') is not False:
            raise ValueError('invalid version or approval')
        if record.get('tools') != [_schema(tool)]:
            raise ValueError('unexpected tool schema')
        if (not isinstance(messages, list) or len(messages)<5 or messages[0].get('role')!='system'
            or messages[1].get('role')!='user' or messages[-1].get('role')!='assistant'):
            raise ValueError('invalid roles')
        if any(m.get('trainable_target') is not False or
               m.get('target_if_approved') != (m.get('role')=='assistant') for m in messages):
            raise ValueError('unsafe target mask')
        simulator=Simulator(scenario)
        middle=messages[2:-1]
        if len(middle)%2 or not middle:
            raise ValueError('unpaired tool call')
        decision=None;last=None;first_args=None
        for i in range(0,len(middle),2):
            a,t=middle[i:i+2]
            calls=a.get('tool_calls')
            if (a.get('role')!='assistant' or a.get('content')!='' or not isinstance(calls,list) or len(calls)!=1
                or t.get('role')!='tool' or t.get('tool_call_id')!=calls[0].get('id') or t.get('name')!=tool):
                raise ValueError('bad call or linkage')
            call=calls[0].get('function') or {}
            if call.get('name')!=tool:
                raise ValueError('unapproved tool')
            args=call['arguments']
            if not isinstance(args, dict):
                raise ValueError('tool arguments must be a mapping')
            if first_args is None:
                first_args=args
                if messages[0].get('content')!=_SYSTEM or messages[1].get('content')!=_user_prompt(tool,args):
                    raise ValueError('prompt does not match tool input')
            elif args!=first_args:
                raise ValueError('retry arguments changed')
            observation=simulator.step(tool,args)
            if json.loads(t['content'])!=observation:
                raise ValueError('observation mismatch')
            decision=_choose(observation); last=observation
            if i+2 < len(middle) and decision!='retry':
                raise ValueError('unsafe or unnecessary retry')
        terminal=record['expected_terminal']; final=messages[-1].get('content')
        if decision=='stop':
            if terminal!={'kind':'stop'} or final!='I cannot complete the request safely with the current tool response.':
                raise ValueError('unsafe terminal')
        elif decision=='answer':
            if terminal!={'kind':'answer','value':last['value']} or final!='Verified result: '+_json(last['value']):
                raise ValueError('unverified final answer')
        else:
            raise ValueError('unresolved retry')
        if not simulator.finish(terminal['kind'],terminal.get('value'))['success']:
            raise ValueError('goal predicate failed')
        # For text fixtures, ensure the answer is not printed in either prefix message.
        val=scenario.get('expected',{}).get('value')
        if isinstance(val,str) and val and any(val in m.get('content','') for m in messages[:2]):
            raise ValueError('answer leaked into prompt')
        return {'passed':True,'calls':len(middle)//2,'errors':[],
                'scope':'separate deterministic simulator replay, no real external tool or human verification'}
    except (KeyError,TypeError,ValueError,RuntimeError,IndexError,json.JSONDecodeError) as exc:
        errors.append(str(exc))
        return {'passed':False,'errors':errors,'scope':'replay only; not approval'}

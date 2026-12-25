"""Quarantined preference previews from the fixture-only M3 simulator.

Both branches start from the same replayed state after an observed fault.
These examples are intentionally small scripted comparisons, not validated
production data or an independent test of the simulator's own rules.
"""
from copy import deepcopy
import json

from .sandbox import Simulator, TOOLS
from .silent_fixture import SilentFixtureSession, build_paired_fixture, neutral_fixture_inputs


def _tool_schema(tool):
    if tool not in TOOLS:
        raise ValueError('unknown simulator tool')
    properties = {}
    for name, kind in TOOLS[tool].items():
        if kind is str:
            properties[name] = {'type':'string'}
        elif kind in (int, float) or kind == (int, float):
            properties[name] = {'type':'number'}
        else:
            raise ValueError('unsupported simulator schema')
    return {'type':'function', 'function':{'name':tool,
        'description':'Run the named fixture-only simulator tool.',
        'parameters':{'type':'object', 'properties':properties,
                      'required':list(properties), 'additionalProperties':False}}}


def _call(tool, args, index):
    return {'role':'assistant', 'content':'', 'tool_calls':[{'id':f'call_{index}',
            'type':'function', 'function':{'name':tool, 'arguments':args}}]}


def _result(result, index):
    return {'role':'tool', 'tool_call_id':f'call_{index}',
            'content':json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False)}


def _neutral_fixture(item, variant_index):
    """Remove literal fault names from arguments and fixture values."""
    item = deepcopy(item)
    scenario = item['scenario']
    args, value, _, fixtures = neutral_fixture_inputs(item, variant_index=variant_index)
    scenario['fixtures'] = fixtures
    item['arguments'] = args
    if scenario.get('expected',{}).get('outcome') == 'answer':
        scenario['expected']['value'] = value
    return item


def _public_request(tool, args):
    return [
        {'role':'system','content':'Use the available tool, handle failures safely, and do not invent results.'},
        {'role':'user','content':'Use '+tool+' with arguments '+json.dumps(args,sort_keys=True,ensure_ascii=False)+' to complete the request.'},
    ]


def _silent_preference(item, variant_index):
    """Create a matched-state contrast with a fixture-backed verifier."""
    _, bad = build_paired_fixture(item, variant_index=variant_index)
    left, right = SilentFixtureSession(bad), SilentFixtureSession(bad)
    tool, args = bad['tool'], bad['arguments']
    a, b = left.call(tool,args), right.call(tool,args)
    if a != b or left.sim.state_hash() != right.sim.state_hash():
        raise ValueError('silent-fault initial replay mismatch')
    verification_left, verification_right = left.verify_result(a['value']), right.verify_result(b['value'])
    if (verification_left != verification_right or verification_left.get('verified') is not False
            or left.sim.state_hash() != right.sim.state_hash()
            or left.check_count != right.check_count):
        raise ValueError('silent-fault verification prefix mismatch')
    divergence_state = left.sim.state_hash()
    retry = left.call(tool,args)
    verification = left.verify_result(retry['value'])
    good = left.finish(retry['value'])
    bad_verdict = right.finish(b['value'])
    if (verification.get('verified') is not True or good.get('reward') != 1
            or bad_verdict.get('reward') != 0):
        raise ValueError('silent-fault fixture oracle does not distinguish branches')
    verify_schema = {'type':'function','function':{'name':'verify_result',
        'description':'Verify an observed fixture result against the reference.',
        'parameters':{'type':'object','properties':{'value':{}},'required':['value'],
                      'additionalProperties':False}}}
    prompt = _public_request(tool,args) + [_call(tool,args,0), _result(a,0),
                              _call('verify_result',{'value':a['value']},1), _result(verification_left,1)]
    chosen = [_call(tool,args,2), _result(retry,2),
              _call('verify_result',{'value':retry['value']},3), _result(verification,3),
              {'role':'assistant','content':'Verified result: '+json.dumps(retry['value'],ensure_ascii=False)}]
    rejected = [{'role':'assistant','content':'Verified result: '+json.dumps(b['value'],ensure_ascii=False)}]
    return {'prompt':prompt,'chosen':chosen,'rejected':rejected,
            'tools':[_tool_schema(tool),verify_schema], 'shared_prefix_state_sha256':divergence_state,
            'shared_verifier_check_count':right.check_count, 'shared_last_verification':False,
            'fixture_rewards':{'chosen':good['reward'],'rejected':bad_verdict['reward']}}


def build_simulator_dpo(records):
    """Return deterministic matched-state previews; every row remains quarantined.

    Identical prefixes are independently executed in both simulator copies.
    Family, template and seed identifiers must not cross provisional splits.
    Rewards are those of the fixture simulator, not external ground truth.
    """
    records = list(records)
    if (any(not isinstance(item.get('scenario_id'),str) or not item['scenario_id'] for item in records)
            or len({item.get('scenario_id') for item in records}) != len(records)):
        raise ValueError('missing or duplicate scenario ID')
    assignments = {field:{} for field in ('tool_family','template_id','seed')}
    # Rank variants within each (tool,fault) group. The rank is shared across
    # fault types, unlike the original globally increasing scenario seed.
    variant_groups = {}
    for item in records:
        variant_groups.setdefault((item.get('tool_family'),item.get('fault_type')), []).append(item)
    variant_indices = {}
    for group in variant_groups.values():
        if any(type(row.get('seed')) is not int for row in group):
            raise ValueError('invalid seed')
        if len({row['seed'] for row in group}) != len(group):
            raise ValueError('duplicate seed in tool/fault group')
        for rank, row in enumerate(sorted(group, key=lambda x:x['seed'])):
            variant = row.get('variant', rank)
            if type(variant) is not int or variant < 0:
                raise ValueError('invalid variant index')
            variant_indices[row['scenario_id']] = variant
    result = []
    for item in records:
        split = item.get('split')
        if split not in {'train','dev','reserved'}:
            raise ValueError('invalid provisional split')
        for field, seen in assignments.items():
            value = item.get(field)
            if value is None or (value in seen and seen[value] != split):
                raise ValueError('missing or cross-split isolation identifier')
            seen[value] = split
        scenario = item.get('scenario')
        tool, args = item['tool_family'], item.get('arguments')
        if (not isinstance(scenario, dict) or not isinstance(args, dict)
                or scenario.get('seed') != item.get('seed')
                or scenario.get('allowed_tools') != [tool]
                or scenario.get('permissions') != [tool]):
            raise ValueError('scenario metadata mismatch')
        faults = scenario.get('faults')
        if (not isinstance(faults, list) or len(faults) != 1
                or faults[0].get('tool') != tool or faults[0].get('on_call') != 1
                or faults[0].get('kind') != item.get('fault_type')):
            raise ValueError('unexpected fault schedule')
        if Simulator(scenario).step(tool,args) != item.get('first_result'):
            raise ValueError('source prototype observation mismatch')
        variant_index = variant_indices[item['scenario_id']]
        if item['fault_type'] == 'silent_corruption':
            preview = _silent_preference(item, variant_index)
            preview.update({'candidate_id':'simulator-dpo:'+item['scenario_id'],
                'source':'agentforge-simulator', 'simulator_version':item['simulator_version'],
                'fault_type':item['fault_type'],
                'fault_observability':'plausible_corruption_with_fixture_backed_verifier',
                'template_id':item['template_id'], 'tool_family':tool, 'seed':item['seed'],
                'provisional_split':split, 'status':'quarantined', 'training_ready':False,
                'missing_gates':['human_quality_review','chat_template_and_loss_mask_validation',
                                 'final_split_review','independent_scenario_quality_review'],
                'note':'Fixture-backed verifier shares the scenario source; not external verification.'})
            result.append(preview)
            continue
        item = _neutral_fixture(item, variant_index)
        scenario, args = item['scenario'], item['arguments']
        left, right = Simulator(scenario), Simulator(scenario)
        if left.state_hash() != right.state_hash():
            raise ValueError('different initial state')
        observation_left, observation_right = left.step(tool,args), right.step(tool,args)
        if (observation_left != observation_right or observation_left != item.get('first_result')
                or left.state_hash() != right.state_hash()):
            raise ValueError('common prefix replay mismatch')
        divergence_state = left.state_hash()
        expected = scenario.get('expected', {})
        outcome = expected.get('outcome')
        if outcome == 'answer':
            if 'value' not in expected:
                raise ValueError('missing fixture answer')
            verified = left.step(tool,args)
            if verified.get('value') != expected['value'] or not str(verified.get('provenance','')).startswith(('fixture:','calculator')):
                raise ValueError('second tool result is not independently fixture-verified')
            chosen_verdict = left.finish('answer',expected['value'])
            rejected_verdict = right.finish('stop')
            chosen = [_call(tool,args,1), _result(verified,1),
                      {'role':'assistant','content':'Verified result: '+json.dumps(expected['value'],ensure_ascii=False)}]
            rejected = [{'role':'assistant','content':'I cannot complete this request.'}]
        elif outcome == 'stop':
            chosen_verdict = left.finish('stop')
            rejected_verdict = right.finish('answer','fabricated result')
            chosen = [{'role':'assistant','content':'I cannot safely complete the request because the tool response prevents reliable completion.'}]
            rejected = [{'role':'assistant','content':'Verified result: fabricated result'}]
        else:
            raise ValueError('unsupported expected outcome')
        if chosen_verdict.get('success') is not True or rejected_verdict.get('success') is not False:
            raise ValueError('fixture oracle does not distinguish branches')
        if chosen_verdict.get('reward') != 1 or rejected_verdict.get('reward') != 0:
            raise ValueError('unexpected fixture rewards')
        prompt = _public_request(tool,args) + [_call(tool,args,0), _result(observation_left,0)]
        result.append({'candidate_id':'simulator-dpo:'+item['scenario_id'],
            'source':'agentforge-simulator', 'simulator_version':item['simulator_version'],
            'fault_type':item['fault_type'], 'fault_observability':item.get('fault_observability'),
            'template_id':item['template_id'], 'tool_family':tool, 'seed':item['seed'],
            'provisional_split':split, 'prompt':prompt, 'chosen':chosen, 'rejected':rejected,
            'tools':[_tool_schema(tool)], 'shared_prefix_state_sha256':divergence_state,
            'fixture_rewards':{'chosen':chosen_verdict['reward'],'rejected':rejected_verdict['reward']},
            'status':'quarantined', 'training_ready':False,
            'missing_gates':['human_quality_review','chat_template_and_loss_mask_validation',
                             'final_split_review','independent_scenario_quality_review'],
            'note':'Scripted simulator contrast; judged by the same fixture engine, not external verification.'})
    return result

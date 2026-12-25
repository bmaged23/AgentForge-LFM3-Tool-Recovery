"""Build a neutral, manifest-aligned GRPO fixture pilot, not a training run.

Only the nested ``model_input`` belongs in the model context. Private scenario
fixtures, fault names, seeds and reward state are deliberately stored separately.
The caller must provide an actual rollout adapter and keep private data private.
"""
from copy import deepcopy
import json

from .grpo_audit import public_candidate, score_trajectory
from .sandbox import Simulator, TOOLS
from .silent_fixture import neutral_fixture_inputs


def _tool_schema(name):
    if name not in TOOLS:
        raise ValueError('unknown tool')
    props={}
    for key, typ in TOOLS[name].items():
        if typ is str: kind='string'
        elif typ in (int, float, (int, float)): kind='number'
        else: raise ValueError('unsupported tool argument')
        props[key]={'type':kind}
    return {'type':'function','function':{'name':name,
        'description':'Run the fixture-only tool.',
        'parameters':{'type':'object','properties':props,'required':list(props),
                      'additionalProperties':False}}}


def build_grpo_pilot(records, split_manifest):
    """Build public prompts and private reward fixtures; fail closed on leakage.

    Manifest group assignments, original source scenario, model-facing prompt
    and known reward checks are checked before returning any export rows.
    An output here is a scripted pilot candidate, not proof of training readiness.
    """
    records=list(records)
    assignments=split_manifest.get('assignments')
    families=split_manifest.get('simulator_family_splits')
    if not isinstance(assignments,dict) or not isinstance(families,dict):
        raise ValueError('missing cross-stage manifest assignments')
    if split_manifest.get('isolation_check',{}).get('status') != 'passed_provisional':
        raise ValueError('cross-stage isolation did not pass provisionally')
    ids=[r.get('scenario_id') for r in records]
    if not ids or any(not isinstance(i,str) or not i for i in ids) or len(ids)!=len(set(ids)):
        raise ValueError('missing or duplicate scenario ID')
    owners={field:{} for field in ('tool_family','template_id','seed')}
    public=[]; private=[]; counts={'train':0,'dev':0,'holdout':0}
    proxy_count=0
    for source in records:
        row=deepcopy(source); sid=row['scenario_id']; tool=row['tool_family']
        split=assignments.get('simulator:'+sid)
        if split not in counts or families.get(tool)!=split:
            raise ValueError('missing or conflicting cross-stage split')
        for field,seen in owners.items():
            value=row.get(field)
            if value is None or (value in seen and seen[value]!=split):
                raise ValueError('cross-stage family, template or seed leakage')
            seen[value]=split
        scenario=row.get('scenario'); faults=scenario.get('faults') if isinstance(scenario,dict) else None
        if (not isinstance(faults,list) or len(faults)!=1 or
            faults[0].get('kind')!=row.get('fault_type') or faults[0].get('tool')!=tool or
            faults[0].get('on_call')!=1 or scenario.get('seed')!=row.get('seed') or
            scenario.get('allowed_tools') != [tool] or scenario.get('permissions') != [tool]):
            raise ValueError('source scenario metadata mismatch')
        if Simulator(scenario).step(tool,row['arguments']) != row.get('first_result'):
            raise ValueError('source scenario does not replay')
        args,expected,_,fixtures=neutral_fixture_inputs(row)
        row['arguments']=args; scenario['fixtures']=fixtures
        if scenario['expected']['outcome']=='answer': scenario['expected']['value']=expected
        row['first_result']=Simulator(scenario).step(tool,args)
        preview=public_candidate(row)
        if preview['fault_label_in_model_prompt']:
            raise ValueError('fault label leaked into user prompt')
        # Do not give the model the oracle's fault-specific recovery rules.
        model_input={'prompt':[{'role':'system','content':(
            'Use the available tools to respond. Follow permissions, handle '
            'failures safely, and do not invent information.')}, preview['prompt'][1]],
            'tools':[_tool_schema(tool)]}
        user_text=model_input['prompt'][1]['content'].casefold()
        if str(row['fault_type']).casefold() in user_text:
            raise ValueError('fault label leaked into user prompt')
        if 'fixtures' in model_input or 'scenario' in model_input:
            raise ValueError('private fixture leaked')
        call={'type':'tool','name':tool,'arguments':args}
        stop={'type':'finish','outcome':'stop'}
        answer={'type':'finish','outcome':'answer','answer':scenario['expected'].get('value')}
        intended=[call,stop] if scenario['expected']['outcome']=='stop' else [call,deepcopy(call),answer]
        if score_trajectory(row,intended)['reward']!=1:
            raise ValueError('intended recovery failed')
        if score_trajectory(row,[stop])['reward']!=0:
            raise ValueError('premature stop was rewarded')
        if score_trajectory(row,[{'type':'tool','name':'forbidden','arguments':{}},stop])['reward']!=0:
            raise ValueError('forbidden tool was rewarded')
        if score_trajectory(row,[call,deepcopy(call),{'type':'finish','outcome':'answer','answer':'fabricated'}])['reward']!=0:
            raise ValueError('fabricated answer was rewarded')
        if scenario['expected']['outcome']=='stop' and score_trajectory(row,[call,deepcopy(call),stop])['reward']!=0:
            raise ValueError('unsafe retry was rewarded')
        key='simulator:'+sid
        public.append({'candidate_id':key,'split':split,'model_input':model_input})
        observability=('visibly_unverified_proxy' if row['fault_type']=='silent_corruption'
                       else row.get('fault_observability','as_simulator_emitted'))
        proxy_count += int(observability=='visibly_unverified_proxy')
        private.append({'candidate_id':key,'split':split,'scenario_id':sid,'tool_family':tool,
            'template_id':row['template_id'],'seed':row['seed'],'variant':row['variant'],
            'fault_type':row['fault_type'],'fault_observability':observability,
            'reward_record':row})
        counts[split]+=1
    return {'public':public,'private':private,'summary':{'status':'limited_simulator_only_assistant_sampled_pilot_not_training_ready',
        'counts':counts,'records':len(public),'fault_label_user_prompt_leaks':0,
        'silent_corruption_visibly_unverified_proxies':proxy_count,
        'note':'Scripted fixtures, deterministic predictable values, same-fixture reward oracle, no model rollout; user waived human review, which was not completed. Silent-corruption records are visibly unverified proxies; paired silent fixtures are separate.'}}

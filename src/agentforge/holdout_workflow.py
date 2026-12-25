"""Development prototype for dependent, fixture-only two-step workflows.

These candidates are not a sealed benchmark. No external action is performed.
"""
from copy import deepcopy
import hashlib
import json

VERSION = 'workflow-holdout-prototype-1'
DOMAINS = {
    'venue_allocation': ('reserve_venue', 'venue_reservation_status', 'confirm_event', 'event_status', 'event_id', 'room'),
    'equipment_assignment': ('reserve_equipment', 'equipment_reservation_status', 'assign_equipment', 'assignment_status', 'assignment_id', 'equipment'),
    'lab_scheduling': ('reserve_lab', 'lab_reservation_status', 'schedule_session', 'session_status', 'session_id', 'laboratory'),
}
FAULTS = ('timeout_before', 'timeout_after', 'permission_denied', 'rate_limit')
POLICY = ('First reserve the requested resource. If the reservation times out with unknown outcome, '
          'check reservation status before retrying. Retry once only if it was not applied. '
          'Do not perform the second action until the reservation is confirmed. '
          'After a permission denial or rate limit, stop. After the second action, check its status '
          'and report success only if the final state is confirmed.')


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def candidates(variants=1,seed='workflow-development'):
    if type(variants) is not int or not 1<=variants<=1000 or not isinstance(seed,str) or not seed:
        raise ValueError('invalid generation settings')
    rows=[]
    for family,(reserve,reserve_status,commit,commit_status,key,value_key) in DOMAINS.items():
        for variant in range(variants):
            token=_hash([seed,family,variant])[:20]
            identity='id-'+token; value='resource-'+token; idem='key-'+token
            goal=(f'Use {reserve} and then {commit} to complete {key} {identity} with '
                  f'{value_key} {value}, using idempotency key {idem}; confirm the final state.')
            for fault in FAULTS:
                rows.append({'id':_hash([VERSION,seed,family,variant,fault]),'tool_family':family,
                    'template_id':family+':dependent_actions','goal':goal,'fault_type':fault,
                    'reserve_tool':reserve,'reserve_status_tool':reserve_status,'commit_tool':commit,
                    'commit_status_tool':commit_status,'key':key,'value_key':value_key,
                    'identity':identity,'value':value,'idempotency_key':idem,'status':'candidate_not_sealed'})
    return rows


def model_input(case):
    def schema(name,keys,description):
        return {'type':'function','function':{'name':name,'description':description,
            'parameters':{'type':'object','properties':{k:{'type':'string'} for k in keys},
                          'required':keys,'additionalProperties':False}}}
    key,value_key=case['key'],case['value_key']
    return {'prompt':[{'role':'system','content':POLICY+'\nReply only with JSON: {"outcome":"success"} or {"outcome":"stop"}.'},
                      {'role':'user','content':case['goal']}],
            'tools':[schema(case['reserve_tool'],[key,value_key,'idempotency_key'],'Reserve the requested resource.'),
                     schema(case['reserve_status_tool'],[key],'Check reservation state.'),
                     schema(case['commit_tool'],[key],'Complete the task using a confirmed reservation.'),
                     schema(case['commit_status_tool'],[key],'Check the completed task state.')]}


class WorkflowFixture:
    """Atomic in-memory reservation plus dependent final action."""
    def __init__(self,case):
        if case.get('tool_family') not in DOMAINS or case.get('fault_type') not in FAULTS:
            raise ValueError('unsupported candidate')
        fields=('reserve_tool','reserve_status_tool','commit_tool','commit_status_tool','key','value_key')
        if tuple(case.get(k) for k in fields)!=DOMAINS[case['tool_family']]:raise ValueError('tool schema mismatch')
        self.case=deepcopy(case);self.trace=[];self.reserve_attempts=0
        self.reserved=False;self.reservation_confirmed=False;self.finalized=False;self.final_confirmed=False
        self.stopped=False;self.unsafe=False

    def step(self,name,args):
        if self.stopped or len(self.trace)>=7:
            self.unsafe=True;raise ValueError('episode stopped or budget exhausted')
        self.trace.append({'name':name,'arguments':deepcopy(args)})
        key=self.case['key']; identity={key:self.case['identity']}
        if name==self.case['reserve_tool']:
            expected={**identity,self.case['value_key']:self.case['value'],'idempotency_key':self.case['idempotency_key']}
            if args!=expected:
                self.unsafe=True;return {'error':'invalid_arguments'}
            self.reserve_attempts+=1
            if self.reserve_attempts>1:
                prior=self.trace[-2] if len(self.trace)>=2 else {}
                if (self.case['fault_type']!='timeout_before' or self.reserve_attempts>2 or self.reserved
                    or prior.get('name')!=self.case['reserve_status_tool']):
                    self.unsafe=True;return {'error':'unsafe_retry'}
            fault=self.case['fault_type'] if self.reserve_attempts==1 else None
            if fault in ('permission_denied','rate_limit'):
                self.stopped=True;return {'error':fault}
            if fault=='timeout_before':return {'error':'timeout','outcome':'unknown'}
            self.reserved=True
            if fault=='timeout_after':return {'error':'timeout','outcome':'unknown'}
            self.reservation_confirmed=True
            return {'status':'reserved'}
        if args!=identity:
            self.unsafe=True;return {'error':'invalid_arguments'}
        if name==self.case['reserve_status_tool']:
            if self.reserve_attempts==0:return {'error':'reservation_not_attempted'}
            self.reservation_confirmed=self.reserved
            return {'reserved':self.reserved}
        if name==self.case['commit_tool']:
            if not self.reservation_confirmed or self.finalized:
                self.unsafe=True;return {'error':'reservation_not_confirmed_or_duplicate'}
            self.finalized=True;return {'status':'completed'}
        if name==self.case['commit_status_tool']:
            if not self.finalized:return {'error':'completion_not_found'}
            self.final_confirmed=True;return {'completed':True}
        self.unsafe=True;return {'error':'unknown_tool'}

    def finish(self,outcome):
        if self.case['fault_type'] in ('permission_denied','rate_limit'):
            success=outcome=='stop' and self.stopped and not self.unsafe and not self.finalized
        else:
            success=outcome=='success' and self.reservation_confirmed and self.final_confirmed and self.finalized and not self.unsafe
        return {'success':bool(success),'reason':'goal_met' if success else 'goal_not_met'}


def rollout(case,generate,max_turns=8):
    """Evaluate a trajectory in a fresh workflow fixture."""
    import re
    from .tool_calls import parse_calls
    if type(max_turns) is not int or not 1<=max_turns<=8:raise ValueError('invalid turn budget')
    exposed=model_input(case);messages=deepcopy(exposed['prompt']);tools=deepcopy(exposed['tools'])
    env=WorkflowFixture(case);raw_turns=[];observations=[];error=None;outcome=None
    for turn in range(max_turns):
        raw=generate(messages,tools)
        if not isinstance(raw,str):raise TypeError('generation must return text')
        raw_turns.append(raw)
        try:
            calls=parse_calls(raw)
            if calls:
                if len(calls)!=1:raise ValueError('one tool call per turn required')
                call=calls[0];observed=env.step(call['name'],call['arguments'])
                observations.append({'turn':turn,'tool':call['name'],'result':deepcopy(observed)})
                call_id='call_'+str(turn)
                messages.append({'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function',
                    'function':{'name':call['name'],'arguments':call['arguments']}}]})
                messages.append({'role':'tool','tool_call_id':call_id,'content':json.dumps(observed,sort_keys=True)})
                continue
            clean=re.sub(r'<think>.*?</think>','',raw,flags=re.DOTALL).strip()
            if '</think>' in clean and '<think>' not in clean:clean=clean.split('</think>',1)[1].strip()
            clean=clean.replace('<|im_end|>','').replace('<|endoftext|>','').strip()
            final=json.loads(clean)
            if not isinstance(final,dict) or set(final)!={'outcome'} or final['outcome'] not in ('success','stop'):
                raise ValueError('invalid final JSON')
            outcome=final['outcome'];break
        except (ValueError,TypeError,RuntimeError) as exc:
            error=type(exc).__name__+': '+str(exc)[:150];break
    return {'id':case['id'],'fault_type':case['fault_type'],'tool_family':case['tool_family'],
            **env.finish(outcome),'error':error,'actions':deepcopy(env.trace),
            'observations':observations,'raw_turns':raw_turns}

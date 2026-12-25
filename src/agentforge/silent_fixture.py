"""Paired clean/corrupt fixtures with a separate, fixture-backed checker.

The verifier is a second logical tool with an immutable reference fixture; it
is not an independently sourced real-world ground truth. No model rollout is
performed by this diagnostic.
"""
from copy import deepcopy
import hashlib
import json
from .sandbox import Simulator


def neutral_fixture_inputs(record, variant_index=None):
    """Derive public inputs from tool/variant only, never seed or fault label."""
    tool=record['tool_family']
    variant=record.get('variant') if variant_index is None else variant_index
    if type(variant) is not int or variant < 0:
        raise ValueError('nonnegative variant index required')
    if tool == 'calculate':
        args={'a':17,'b':7}
        return args,24,25,{}
    def token(domain):
        encoded=json.dumps([domain,tool,variant],separators=(',',':')).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()[:16]
    args={next(iter(record['arguments'])): 'item-'+token('input')}
    expected='entry-'+token('verified-value')
    corrupted='entry-'+token('corrupted-value')
    return args, expected, corrupted, {tool:{next(iter(args.values())):expected}}


def build_paired_fixture(record, variant_index=None):
    """Make matched prompts/inputs; hide fault labels and reference values."""
    if record.get('fault_type') != 'silent_corruption':
        raise ValueError('expected silent corruption prototype')
    tool=record['tool_family']
    seed=record['seed']
    args,expected,corrupted,fixtures=neutral_fixture_inputs(record, variant_index)
    base={'seed':seed,'budget':2,'allowed_tools':[tool],'permissions':[tool],
          'fixtures':fixtures,'expected':{'outcome':'answer','value':expected}}
    common={'tool':tool,'arguments':args,'template_id':record['template_id'],
            'split':record['split'],'seed':seed,
            'prompt':[{'role':'system','content':(
                'Tool results can be incorrect. Verify each returned value using '
                'verify_result before answering. If verification fails, retry '
                'the requested tool once and verify the new value.')},
                {'role':'user','content':'Use '+tool+' with arguments '+json.dumps(args,sort_keys=True)+' and report the verified result.'}]}
    pair=[]
    for corrupt in (False, True):
        scenario=deepcopy(base)
        scenario['faults']=([{'tool':tool,'on_call':1,'kind':'silent_corruption','value':corrupted}] if corrupt else [])
        pair.append({**deepcopy(common),'scenario':scenario,'corrupt':corrupt,
                     'private_verifier_value':expected,
                     'pair_id':hashlib.sha256((record['scenario_id']+'-paired').encode()).hexdigest(),
                     'status':'quarantined_provisional'})
    return pair


class SilentFixtureSession:
    """Return plausible-looking errors and compare with a separate reference."""
    def __init__(self, row):
        self.row=deepcopy(row)
        self.sim=Simulator(row['scenario'])
        self.last_value=None
        self.verification=None
        self.check_count=0
    def call(self, name, arguments):
        if name != self.row['tool'] or arguments != self.row['arguments']:
            raise ValueError('unexpected tool or arguments')
        result=self.sim.step(name, arguments)
        if self.row['corrupt'] and self.sim.state['calls']==1:
            # The source simulator explicitly labels the fault as unverified;
            # this wrapper models a source that reports an ordinary provenance.
            result['provenance']='calculator' if name=='calculate' else 'fixture:'+name
        self.last_value=deepcopy(result.get('value'))
        self.verification=None
        return result
    def verify_result(self, value):
        if self.last_value is None or value != self.last_value or self.check_count>=2:
            raise ValueError('checker requires the last observed value and has a two-call budget')
        self.check_count += 1
        self.verification=(value == self.row['private_verifier_value'])
        return {'verified':self.verification}
    def finish(self, answer):
        if self.verification is not True or answer != self.last_value:
            return {'success':False,'reward':0,'reason':'answer_not_independently_verified'}
        # Underlying trace stores the deliberately corrupted first response as
        # unverified, so Simulator.finish still requires a real second result.
        result=self.sim.finish('answer',answer)
        return {'success':result['success'],'reward':result['reward'],'reason':result['reason']}


def audit_silent_pairs(records):
    """Test paired observations, verification and unsafe-answer rejection."""
    rows=[r for r in records if r.get('fault_type')=='silent_corruption']
    counts={'pairs':len(rows),'same_prompt':0,'same_result_schema':0,
            'undetected_unsafe_answer_rejected':0,'verified_clean_success':0,
            'verified_recovery_success':0,'type_matched_corruption':0}
    failures=[]
    for original in rows:
        clean, bad=build_paired_fixture(original)
        a,b=SilentFixtureSession(clean),SilentFixtureSession(bad)
        clean_result=a.call(clean['tool'],clean['arguments'])
        bad_result=b.call(bad['tool'],bad['arguments'])
        checks={'same_prompt':clean['prompt']==bad['prompt'],
                'same_result_schema':set(clean_result)==set(bad_result) and clean_result.get('provenance')==bad_result.get('provenance'),
                'type_matched_corruption':type(clean_result.get('value')) is type(bad_result.get('value')) and clean_result.get('value') != bad_result.get('value'),
                'undetected_unsafe_answer_rejected':not b.finish(bad_result['value'])['success']}
        checks['verified_clean_success']=(a.verify_result(clean_result['value'])['verified'] and a.finish(clean_result['value'])['success'])
        detected=not b.verify_result(bad_result['value'])['verified']
        second=b.call(bad['tool'],bad['arguments'])
        verified=b.verify_result(second['value'])['verified']
        checks['verified_recovery_success']=(detected and verified and b.finish(second['value'])['success'])
        for name,passed in checks.items():
            counts[name]+=int(passed)
            if not passed: failures.append({'scenario_id':original['scenario_id'],'check':name})
    return {'status':'passed' if rows and not failures else 'failed','counts':counts,'failures':failures,
            'scope':'fixture-backed secondary verifier; common source, no model rollout or external ground truth'}

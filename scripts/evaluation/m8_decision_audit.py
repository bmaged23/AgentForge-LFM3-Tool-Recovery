from collections import Counter
import json
from agentforge.holdout_loop import parse_final

def audit(folders):
    def load(folder):
        rows=map(json.loads,(folder/'recovery/run/rows.jsonl').read_text().splitlines())
        return {(r['id'],r['seed']):r['result'] for r in rows if r['kind']=='decision'}
    runs=list(map(load,folders))
    assert len(runs[0])==96 and all(r.keys()==runs[0].keys() for r in runs)
    def label(r):
        if r['success']: return 'pass'
        errors=[o['result'].get('error') for o in r['observations']]
        if 'call_not_justified' in errors: return 'unjustified_call'
        if r['error']: return 'invalid'
        try: outcome=parse_final(r['raw_turns'][-1]).get('outcome')
        except Exception: outcome=None
        if outcome not in ('answer','clarify','stop'): outcome='other'
        return str(len(r['actions']))+' calls then '+outcome
    counts=Counter()
    for k in runs[0]:
        rows=[r[k] for r in runs]
        assert len({r['fault_type'] for r in rows})==1
        counts[' | '.join([rows[0]['fault_type']]+list(map(label,rows)))]+=1
    return dict(counts)

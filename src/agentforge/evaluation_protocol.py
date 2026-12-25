"""Integrity primitives for matched baseline and trained-model evaluations.

A bound protocol detects configuration changes. It does not certify benchmark
quality, non-contamination, randomness, reproducibility, or readiness to train.
"""
import hashlib
import json

REQUIRED = {'base_model','base_revision','tokenizer_revision','template_settings','decoding',
            'case_seed_policy','task_budgets','parser','scorers','dataset_hashes','source_hashes'}


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def case_seed(case_id,replicate,master_seed):
    """Give a stable 32-bit seed per case and replicate, independent of order."""
    if not isinstance(case_id,str) or not case_id or type(replicate) is not int or replicate<0 or type(master_seed) is not int or master_seed<0:
        raise ValueError('invalid seed inputs')
    return int.from_bytes(hashlib.sha256(_canonical(['agentforge-eval-seed-v1',master_seed,case_id,replicate])).digest()[:4],'big')


def bind(protocol):
    """Bind the entire comparison protocol; this is not an approval gate."""
    if not isinstance(protocol,dict) or set(protocol)!=REQUIRED:
        raise ValueError('protocol fields are incomplete or unexpected')
    for name in ('base_model','base_revision','tokenizer_revision','parser'):
        if not isinstance(protocol[name],str) or not protocol[name].strip():raise ValueError('invalid '+name)
    for name in REQUIRED-{'base_model','base_revision','tokenizer_revision','parser'}:
        if not isinstance(protocol[name],dict) or not protocol[name]:raise ValueError('invalid '+name)
    return {'version':1,'status':'integrity_binding_only','protocol_sha256':digest(protocol),
            'limitations':['does not prove data independence, environment equivalence, or readiness']}


def verify_binding(protocol,binding):
    if bind(protocol)!=binding:raise ValueError('evaluation protocol changed')
    return True


def verify_matched_runs(baseline,trained):
    """Check case-level seeds and the same integrity-bound protocol in two runs."""
    for run in (baseline,trained):
        if not isinstance(run,dict) or not isinstance(run.get('protocol_sha256'),str):raise ValueError('missing protocol hash')
        rows=run.get('cases')
        if not isinstance(rows,list) or not rows:raise ValueError('missing cases')
        pairs=[]
        for row in rows:
            if not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id'] or type(row.get('replicate')) is not int or row['replicate']<0 or type(row.get('seed')) is not int or not 0<=row['seed']<2**32:
                raise ValueError('invalid case seed record')
            pairs.append((row['id'],row['replicate']))
        if len(pairs)!=len(set(pairs)):raise ValueError('duplicate case/replicate')
    if baseline['protocol_sha256']!=trained['protocol_sha256']:raise ValueError('protocol mismatch')
    def keyed(run):return {(r['id'],r['replicate']):r['seed'] for r in run['cases']}
    if keyed(baseline)!=keyed(trained):raise ValueError('case or seed mismatch')
    return True

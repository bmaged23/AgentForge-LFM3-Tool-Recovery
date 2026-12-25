"""Fail-closed consistency checks for a prospective matched evaluation pair.

These checks do not authenticate model weights, independently verify GPU
execution, establish holdout quality, or authorize training.
"""
from .evaluation_protocol import case_seed,verify_binding,verify_matched_runs
from .evaluation_runtime import verify_runtime_compatibility


def verify_pair_integrity(protocol,binding,baseline,trained,expected_case_ids):
    """Compare bound settings, case coverage, deterministic seeds and runtimes."""
    verify_binding(protocol,binding)
    verify_matched_runs(baseline,trained)
    if baseline['protocol_sha256']!=binding['protocol_sha256']:
        raise ValueError('run protocol does not match binding')
    verify_runtime_compatibility(baseline.get('runtime'),trained.get('runtime'))
    for run in (baseline,trained):
        if not isinstance(run.get('model_fingerprint'),str) or not run['model_fingerprint'].strip():
            raise ValueError('model fingerprint missing')
    if not isinstance(expected_case_ids,list) or not expected_case_ids or any(not isinstance(i,str) or not i for i in expected_case_ids) or len(set(expected_case_ids))!=len(expected_case_ids):
        raise ValueError('invalid expected case IDs')
    policy=protocol['case_seed_policy'];replicates=policy.get('replicates');master=policy.get('master_seed')
    if policy.get('algorithm')!='agentforge-eval-seed-v1' or type(replicates) is not int or not 1<=replicates<=100:
        raise ValueError('invalid case seed policy')
    expected={(case_id,replicate) for case_id in expected_case_ids for replicate in range(replicates)}
    rows={(row['id'],row['replicate']):row['seed'] for row in baseline['cases']}
    if set(rows)!=expected:raise ValueError('incomplete or unexpected case coverage')
    if any(seed!=case_seed(case_id,replicate,master) for (case_id,replicate),seed in rows.items()):
        raise ValueError('recorded seed does not follow protocol')
    return True

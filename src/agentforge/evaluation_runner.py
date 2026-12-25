"""Development-only matched-seed runner for prototype recovery fixtures.

This runner deliberately rejects private candidate/holdout rows. A final runner
must enforce a sealed dataset, trusted runtime and adapter provenance before use.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
from . import holdout_stateful,holdout_verification,holdout_workflow
from .evaluation_protocol import case_seed, digest, verify_binding

ENGINES={'stateful':holdout_stateful,'verification':holdout_verification,'workflow':holdout_workflow}
BUDGETS={'stateful':'stateful_turns','verification':'verification_turns','workflow':'workflow_turns'}
SOURCE_FILES=('src/agentforge/holdout_stateful.py','src/agentforge/holdout_verification.py',
              'src/agentforge/holdout_workflow.py','src/agentforge/tool_calls.py',
              'src/agentforge/evaluation_protocol.py','src/agentforge/evaluation_runner.py')


def run_development(protocol,binding,records,generate_factory,model_fingerprint,project_root):
    """Evaluate only explicit development records using stable per-case seeds.

    The caller's factory must actually apply the seed and decoding/template
    settings. The runner cannot certify GPU determinism or model provenance.
    Raw outputs are returned to the caller, who controls artifact storage.
    """
    verify_binding(protocol,binding)
    if not isinstance(model_fingerprint,str) or not model_fingerprint.strip():raise ValueError('model fingerprint required')
    if not callable(generate_factory):raise ValueError('generation factory required')
    seed_config=protocol['case_seed_policy']
    if seed_config.get('algorithm')!='agentforge-eval-seed-v1' or type(seed_config.get('replicates')) is not int or not 1<=seed_config['replicates']<=100:
        raise ValueError('invalid seed policy')
    for name in SOURCE_FILES:
        expected=protocol['source_hashes'].get(name)
        path=Path(project_root)/name
        if not isinstance(expected,str) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('source hash mismatch: '+name)
    if not isinstance(records,list) or not records:raise ValueError('development cases required')
    ids=[]
    for entry in records:
        if not isinstance(entry,dict) or entry.get('kind') not in ENGINES or not isinstance(entry.get('case'),dict):
            raise ValueError('invalid development entry')
        case=entry['case']
        if case.get('status')!='development_only' or not isinstance(case.get('id'),str) or not case['id']:
            raise ValueError('only explicit development-only cases allowed')
        ids.append(case['id'])
    if len(ids)!=len(set(ids)):raise ValueError('duplicate development case IDs')
    expected_digest = protocol['dataset_hashes'].get('development_cases_canonical_sha256')
    if digest(records) != expected_digest:
        raise ValueError('development cases do not match the bound dataset hash')
    rows=[]
    for entry in records:
        kind=entry['kind'];case=entry['case'];budget=protocol['task_budgets'].get(BUDGETS[kind])
        for replicate in range(seed_config['replicates']):
            seed=case_seed(case['id'],replicate,seed_config['master_seed'])
            generate=generate_factory(seed,deepcopy(protocol['decoding']),deepcopy(protocol['template_settings']))
            if not callable(generate):raise ValueError('generation factory must return a callable')
            result=ENGINES[kind].rollout(case,generate,max_turns=budget)
            rows.append({'id':case['id'],'replicate':replicate,'seed':seed,'kind':kind,'result':result})
    return {'status':'development_run_only','protocol_sha256':binding['protocol_sha256'],
            'model_fingerprint':model_fingerprint,'cases':rows,
            'limitations':['callback must enforce seed and decoding settings; runtime is not independently verified',
                           'development-only; no private holdout or training readiness claim']}

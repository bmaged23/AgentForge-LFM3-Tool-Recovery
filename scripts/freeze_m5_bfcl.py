"""Lock the BFCL baseline sample, settings, source and benchmark data by hash."""
import hashlib
import json
from pathlib import Path
import subprocess

from agentforge import calibration
from agentforge.evaluation_protocol import bind, case_seed, digest, verify_binding

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'configs/m5_bfcl_frozen.json'
UPSTREAM = ROOT / '.cache/gorilla-pinned'
BFCL_REVISION = '6ea57973c7a6097fd7c5915698c54c17c5b1b6c8'
CATEGORIES = ('simple_python', 'multiple', 'parallel', 'parallel_multiple', 'irrelevance')
PER_CATEGORY = 100
SAMPLE_SEED = 'agentforge-bfcl-sample-v1'
MASTER_SEED = 42
SOURCES = ('src/agentforge/__init__.py', 'src/agentforge/tool_calls.py', 'src/agentforge/bfcl_adapter.py',
           'src/agentforge/bfcl_official_handler.py', 'src/agentforge/evaluation_protocol.py',
           'src/agentforge/evaluation_runtime.py', 'src/agentforge/hf_backend.py')


def data_files(category):
    names = ['bfcl_eval/data/BFCL_v4_' + category + '.json']
    if category != 'irrelevance':
        names.append('bfcl_eval/data/possible_answer/BFCL_v4_' + category + '.json')
    return names


def sample(ids_by_category, per_category):
    """Hash-ranked cases per category, interleaved so an early stop covers all."""
    ranked = []
    for category in CATEGORIES:
        ids = sorted(ids_by_category[category],
                     key=lambda i: hashlib.sha256(f'{SAMPLE_SEED}:{i}'.encode()).hexdigest())
        if len(ids) != len(set(ids)) or len(ids) < per_category:
            raise ValueError('invalid or too few cases: ' + category)
        ranked.append(ids[:per_category])
    return [case_id for group in zip(*ranked) for case_id in group]


def load_verified():
    frozen = json.loads(FROZEN.read_text())
    protocol = frozen['protocol']
    verify_binding(protocol, frozen['integrity_binding'])
    for name, expected in protocol['source_hashes'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('source changed after freezing: ' + name)
    if digest(frozen['case_ids']) != protocol['dataset_hashes']['case_ids_canonical_sha256']:
        raise ValueError('case list changed after freezing')
    return frozen


def main():
    if FROZEN.exists():
        raise FileExistsError('already frozen; refusing to overwrite')
    head = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if head != BFCL_REVISION or subprocess.check_output(
            ['git', '-C', str(UPSTREAM), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('BFCL checkout is not the clean pinned revision')
    base = UPSTREAM / 'berkeley-function-call-leaderboard'
    hashes, ids = {}, {}
    for category in CATEGORIES:
        for name in data_files(category):
            hashes[name] = hashlib.sha256((base / name).read_bytes()).hexdigest()
        ids[category] = [json.loads(line)['id']
                         for line in (base / data_files(category)[0]).read_bytes().splitlines() if line.strip()]
    case_ids = sample(ids, PER_CATEGORY)
    recovery = json.loads((ROOT / 'configs/m5_baseline_frozen.json').read_text())
    revision = recovery['protocol']['base_revision']
    protocol = {
        'base_model': 'LiquidAI/LFM3-1.7B', 'base_revision': revision, 'tokenizer_revision': revision,
        'template_settings': calibration.TEMPLATE, 'decoding': calibration.DECODING,
        'case_seed_policy': {'algorithm': 'agentforge-eval-seed-v1', 'master_seed': MASTER_SEED, 'replicates': 1},
        'task_budgets': {'bfcl_turns': 1}, 'parser': 'agentforge-bfcl-native-adapter',
        'scorers': {'bfcl': 'official-evaluate-task-' + BFCL_REVISION + '-custom-handler'},
        'dataset_hashes': {**hashes, 'case_ids_canonical_sha256': digest(case_ids)},
        'source_hashes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}}
    frozen = {'status': 'frozen', 'bfcl_revision': BFCL_REVISION, 'categories': list(CATEGORIES),
              'per_category': PER_CATEGORY, 'sample_seed': SAMPLE_SEED, 'case_ids': case_ids,
              'seeds': {i: case_seed(i, 0, MASTER_SEED) for i in case_ids},
              'protocol': protocol, 'integrity_binding': bind(protocol),
              'expected_runtime': recovery['expected_runtime'],
              'limitations': [
                  'hash-ranked sample of five single-turn categories; not the full benchmark or a leaderboard score',
                  'custom handler and registry entry; a tool call that cannot be decoded counts as no call, '
                  'which the official checker scores as correct for irrelevance',
                  'public cases; some were inspected during earlier development runs']}
    FROZEN.write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps({'cases': len(case_ids), 'protocol_sha256': frozen['integrity_binding']['protocol_sha256']}))


if __name__ == '__main__':
    main()

"""Lock the M5 baseline settings, code and selected cases by hash."""
import hashlib
import json
from pathlib import Path

from agentforge import calibration, secondary_metric
from agentforge.evaluation_protocol import bind, digest, verify_binding
from agentforge.final_runner import CASES_KEY, ENGINES, SOURCE_FILES

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / 'configs/m5_baseline_frozen.json'
REVISION = '1da06bec6a819da10b54c67e5c90972b46d81871'


def load_selection(root=ROOT):
    path = root / 'data/final-selection/private-selection.jsonl'
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def load_verified():
    """Return the frozen file and cases, failing if anything bound has changed."""
    frozen = json.loads(FROZEN.read_text())
    protocol = frozen['protocol']
    verify_binding(protocol, frozen['integrity_binding'])
    for name, expected in protocol['source_hashes'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('source changed after freezing: ' + name)
    entries = load_selection()
    if digest(entries) != protocol['dataset_hashes'][CASES_KEY]:
        raise ValueError('cases changed after freezing')
    return frozen, entries


def main():
    if FROZEN.exists():
        raise FileExistsError('already frozen; refusing to overwrite')
    audit = json.loads((ROOT / 'results/m5-final-selection/audit.json').read_text())
    entries = load_selection()
    if audit['status'] != 'passed_not_sealed' or audit['selection_canonical_sha256'] != digest(entries):
        raise ValueError('selection has no matching passed audit')
    runtime = json.loads((ROOT / 'results/m5-calibration-v3/m5_calibration/results/timing.json').read_text())['runtime']
    protocol = {
        'base_model': 'LiquidAI/LFM3-1.7B', 'base_revision': REVISION, 'tokenizer_revision': REVISION,
        'template_settings': calibration.TEMPLATE, 'decoding': calibration.DECODING,
        'case_seed_policy': {'algorithm': 'agentforge-eval-seed-v1', 'master_seed': 42, 'replicates': 1},
        'task_budgets': calibration.TASK_BUDGETS,
        'parser': 'agentforge-native-xml-strict-final-json-v1',
        'scorers': {**{pool: module.VERSION for pool, module in ENGINES.items()},
                    'primary': 'strict-fixture-success', 'secondary': secondary_metric.VERSION},
        'dataset_hashes': {CASES_KEY: digest(entries)},
        'source_hashes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}}
    frozen = {'status': 'frozen', 'protocol': protocol, 'integrity_binding': bind(protocol),
              'cases': len(entries), 'expected_runtime': runtime,
              'limitations': ['narrow template-based pilot written by the scorer author; not independently reviewed',
                              'hashes detect changes; they do not prove blindness or data independence',
                              'one replicate, so run-to-run variation is not measured',
                              'BFCL settings are not covered by this file']}
    FROZEN.write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps({'cases': len(entries), 'protocol_sha256': frozen['integrity_binding']['protocol_sha256']}))


if __name__ == '__main__':
    main()

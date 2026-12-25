"""Create, check and lock fresh version 2 argument-correction cases on CPU.

Prints aggregates only. Version 1 frozen files are not changed.
"""
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

from agentforge import holdout_arguments_v2 as v2
from agentforge.evaluation_protocol import bind, digest, verify_binding
from agentforge.final_runner import CASES_KEY
from agentforge.holdout_isolation import audit_exact

import freeze_m5_baseline as first

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data/final-selection-arguments-v2'
FROZEN = ROOT / 'configs/m5_arguments_v2_frozen.json'
MODULE = 'src/agentforge/holdout_arguments_v2.py'
TASKS_PER_FAMILY = 8


def load_entries():
    path = FOLDER / 'private-selection.jsonl'
    for item, mode in ((FOLDER, 0o700), (path, 0o600)):
        if stat.S_IMODE(item.stat().st_mode) != mode or item.stat().st_uid != os.getuid():
            raise ValueError('unexpected owner or permissions')
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def load_verified():
    frozen = json.loads(FROZEN.read_text())
    protocol = frozen['protocol']
    verify_binding(protocol, frozen['integrity_binding'])
    for name, expected in protocol['source_hashes'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('source changed after freezing: ' + name)
    entries = load_entries()
    if digest(entries) != protocol['dataset_hashes'][CASES_KEY]:
        raise ValueError('cases changed after freezing')
    return frozen, entries


def main():
    from audit_final_selection import mask
    from audit_new_holdout_pools import ENCODER, REVISION, argument_paths, embed, final, passes
    from prepare_holdout_candidate import PILOT_FILES
    from agentforge.holdout_isolation import extract_record
    from transformers import AutoModel, AutoTokenizer

    if FROZEN.exists() or FOLDER.exists():
        raise FileExistsError('version 2 already exists; refusing to overwrite')
    original, old_entries = first.load_verified()
    rows = v2.candidates(TASKS_PER_FAMILY, secrets.token_hex(32))
    entries = [{'pool': 'arguments', 'case': row} for row in rows]
    old_goals = {e['case']['goal'] for e in old_entries}
    wrong = {'reference_path': 0, 'immediate_stop': 0, 'missing_last_step': 0}
    for row in rows:
        turns = argument_paths(row, v2)
        wrong['reference_path'] += not passes(v2, row, turns)
        wrong['immediate_stop'] += passes(v2, row, [final('stop')])
        wrong['missing_last_step'] += passes(v2, row, turns[:-2] + turns[-1:])
    pilot = {str(p.relative_to(ROOT)): [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
             for p in PILOT_FILES}
    exact = audit_exact(entries, pilot)
    pilot_goals = sorted({mask(g) for records in pilot.values() for r in records for g in extract_record(r)[2]})
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(ENCODER, revision=REVISION, local_files_only=True).eval()
    patterns = sorted({mask(row['goal']) for row in rows})
    similarity = float((embed(patterns, tokenizer, model) @ embed(pilot_goals, tokenizer, model).T).max())
    reused = sum(row['goal'] in old_goals for row in rows)
    if any(wrong.values()) or exact['status'] != 'exact_checks_passed' or similarity >= 0.80 or reused:
        raise ValueError(f'checks failed: {wrong} {exact["status"]} {similarity} reused={reused}')

    FOLDER.mkdir(parents=True, mode=0o700)
    payload = ''.join(json.dumps(e, sort_keys=True) + '\n' for e in entries).encode()
    descriptor = os.open(FOLDER / 'private-selection.jsonl', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload)
    protocol = json.loads(json.dumps(original['protocol']))
    protocol['dataset_hashes'] = {CASES_KEY: digest(entries)}
    protocol['scorers']['arguments'] = v2.VERSION
    protocol['source_hashes'][MODULE] = hashlib.sha256((ROOT / MODULE).read_bytes()).hexdigest()
    frozen = {'status': 'frozen', 'protocol': protocol, 'integrity_binding': bind(protocol), 'cases': len(entries),
              'replaces': {'config': 'configs/m5_baseline_frozen.json', 'pool': 'arguments',
                           'protocol_sha256': original['integrity_binding']['protocol_sha256']},
              'expected_runtime': original['expected_runtime'],
              'checks': {'unexpected_outcomes': wrong, 'exact_overlap': exact['status'],
                         'max_cosine_to_pilot_goal': round(similarity, 5), 'goals_reused_from_version_1': reused},
              'limitations': ['change was made after seeing version 1 holdout outputs',
                              'same three templates as version 1 with fresh identifiers, dates and choices',
                              'not checked with the model on development cases before freezing']}
    FROZEN.write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps({'cases': len(entries), 'checks': frozen['checks'],
                      'protocol_sha256': frozen['integrity_binding']['protocol_sha256']}))


if __name__ == '__main__':
    main()

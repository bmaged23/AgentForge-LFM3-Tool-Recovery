"""Replay a downloaded baseline run against the frozen files; prints aggregates only.

This re-scores saved replies. It cannot verify that the model generated them.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from agentforge.evaluation_protocol import case_seed
from agentforge.final_runner import BUDGETS, ENGINES
from agentforge.secondary_metric import summarise
from freeze_m5_baseline import load_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='downloaded m5_baseline directory')
    parser.add_argument('--arguments-v2', action='store_true', help='audit the version 2 arguments rerun')
    options = parser.parse_args()
    root = options.run
    if options.arguments_v2:
        from agentforge import holdout_arguments_v2
        import freeze_m5_arguments_v2
        holdout_arguments_v2.activate()
        frozen, entries = freeze_m5_arguments_v2.load_verified()
    else:
        frozen, entries = load_verified()
    protocol = frozen['protocol']
    header = json.loads((root / 'run/run.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    rows = [json.loads(line) for line in (root / 'run/rows.jsonl').read_text().splitlines()]
    if header['protocol_sha256'] != frozen['integrity_binding']['protocol_sha256']:
        raise ValueError('run used a different protocol')
    policy = protocol['case_seed_policy']
    cases = {entry['case']['id']: entry for entry in entries}
    expected = {(case_id, replicate): case_seed(case_id, replicate, policy['master_seed'])
                for case_id in cases for replicate in range(policy['replicates'])}
    if {(r['id'], r['replicate']): r['seed'] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError('case coverage or seeds differ from the plan')
    cap = protocol['decoding']['max_new_tokens']
    variants, capped, generations = Counter(), Counter(), 0
    for row in rows:
        entry = cases[row['id']]
        pool, case = entry['pool'], entry['case']
        replies = iter(row['result']['raw_turns'])
        replay = ENGINES[pool].rollout(case, lambda *_: next(replies),
                                       max_turns=protocol['task_budgets'][BUDGETS[pool]])
        if row['kind'] != pool or replay != row['result'] or next(replies, None) is not None:
            raise ValueError('replay differs from the saved result')
        if len(row['usage']) != len(row['result']['raw_turns']):
            raise ValueError('usage records do not match generations')
        generations += len(row['usage'])
        capped[pool] += any(call['output_tokens'] >= cap for call in row['usage'])
        variants[pool + ':' + case['fault_type']] += replay['success']
    by_pool = summarise(rows, entries)
    if summary['status'] != 'complete' or summary['by_pool'] != by_pool or any(
            summary['successes'][p] != {'passed': c['strict_passed'], 'total': c['total']}
            for p, c in by_pool.items()):
        raise ValueError('summary differs from the replay')
    print(json.dumps({
        'status': 'replay_verified', 'trajectories': len(rows), 'generations': generations,
        'protocol_sha256': header['protocol_sha256'], 'model_fingerprint': header['model_fingerprint'],
        'runtime': header['runtime'],
        'strict_passed': sum(c['strict_passed'] for c in by_pool.values()),
        'actions_correct_format_wrong': sum(c['actions_correct_format_wrong'] for c in by_pool.values()),
        'by_pool': by_pool,
        'strict_passed_by_variant_of_24': {name: variants[name] for name in sorted(
            {e['pool'] + ':' + e['case']['fault_type'] for e in entries})},
        'trajectories_reaching_token_cap_by_pool': {pool: capped[pool] for pool in by_pool},
        'limitations': ['re-scores saved replies; does not authenticate model weights or generation',
                        'one replicate; narrow template-based pilot']}, indent=2))


if __name__ == '__main__':
    main()

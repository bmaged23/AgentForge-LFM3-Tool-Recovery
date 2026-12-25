"""Report only aggregate action roles for failed M6 workflow trajectories."""
import json
from collections import Counter
from pathlib import Path


def patterns(source):
    entries = Path('data/final-selection/private-selection.jsonl').read_text().splitlines()
    cases = {e['case']['id']: e['case'] for e in map(json.loads, entries) if e['pool'] == 'workflow'}
    failures = Counter()
    for line in (source / 'recovery/run/rows.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['kind'] != 'workflow' or row['result']['success']:
            continue
        case = cases[row['id']]
        roles = {case[k]: k.removesuffix('_tool') for k in (
            'reserve_tool', 'reserve_status_tool', 'commit_tool', 'commit_status_tool')}
        actions = [roles.get(a['name'], 'other') for a in row['result']['actions']]
        failures[case['fault_type'] + ' / ' + ' > '.join(actions)] += 1
    return dict(failures.most_common())

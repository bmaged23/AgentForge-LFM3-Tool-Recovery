"""Keyed selection of whole task groups from all five candidate pools.

Sampling is not evidence of task diversity, validity, secrecy or independence.
"""
from collections import defaultdict
import hashlib
import hmac
import json

from .final_runner import ENGINES


def select(pools, groups_per_family, key):
    """Choose complete variant groups per tool family without seeing outcomes."""
    if not isinstance(pools, dict) or set(pools) != set(ENGINES):
        raise ValueError('expected all candidate pools')
    if type(groups_per_family) is not int or groups_per_family < 1:
        raise ValueError('invalid group count')
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('selection key must be at least 32 bytes')
    groups, seen, owner = defaultdict(list), set(), {}
    for pool, rows in pools.items():
        for row in rows:
            if any(not isinstance(row.get(k), str) or not row[k] for k in ('id', 'tool_family', 'goal', 'fault_type')):
                raise ValueError('invalid candidate')
            if row.get('status') != 'candidate_not_sealed':
                raise ValueError('unexpected candidate status')
            if row['id'] in seen:
                raise ValueError('duplicate candidate ID')
            seen.add(row['id'])
            if owner.setdefault(row['tool_family'], pool) != pool:
                raise ValueError('family shared across pools')
            groups[(pool, row['tool_family'], row['goal'])].append(row)
    families = defaultdict(list)
    for (pool, family, goal), rows in groups.items():
        variants = sorted(ENGINES[pool].FAULTS)
        if sorted(row['fault_type'] for row in rows) != variants:
            raise ValueError('incomplete or duplicate variant group')
        message = json.dumps([pool, family, goal]).encode()
        families[(pool, family)].append((hmac.new(key, message, hashlib.sha256).hexdigest(), rows))
    if len({pool for pool, _ in families}) != len(ENGINES):
        raise ValueError('empty candidate pool')
    chosen = []
    for family in sorted(families):
        ranked = sorted(families[family], key=lambda item: item[0])
        if len(ranked) < groups_per_family:
            raise ValueError('insufficient task groups')
        for _, rows in ranked[:groups_per_family]:
            chosen.extend({'pool': family[0], 'case': row}
                          for row in sorted(rows, key=lambda row: row['fault_type']))
    return chosen

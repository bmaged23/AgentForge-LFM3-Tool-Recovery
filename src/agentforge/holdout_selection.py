"""Deterministic, grouped draft sampling of private holdout candidates.

Sampling is not evidence of task diversity, validity, secrecy, or independence.
"""
import hashlib
import hmac
import json
from collections import defaultdict

EXPECTED = {
    'stateful':frozenset({'timeout_before','timeout_after','permission_denied','rate_limit'}),
    'verification':frozenset({'clean','silent_corruption','timeout','permission_denied'}),
    'workflow':frozenset({'timeout_before','timeout_after','permission_denied','rate_limit'}),
}


def select(pools,groups_per_family,key):
    """Choose whole paired-fault groups without reading the model's outcomes."""
    if not isinstance(pools,dict) or set(pools)!=set(EXPECTED):raise ValueError('expected all candidate pools')
    if type(groups_per_family) is not int or groups_per_family<1:raise ValueError('invalid group count')
    if not isinstance(key,bytes) or len(key)<32:raise ValueError('selection key must be at least 32 bytes')
    groups=defaultdict(list);ids=set();family_owner={}
    for pool,rows in pools.items():
        if not isinstance(rows,list) or not rows:raise ValueError('empty candidate pool')
        for row in rows:
            if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k] for k in ('id','tool_family','goal','fault_type')):
                raise ValueError('invalid candidate')
            if row.get('status')!='candidate_not_sealed':raise ValueError('unexpected candidate status')
            if row['id'] in ids:raise ValueError('duplicate candidate ID')
            ids.add(row['id']);family=row['tool_family']
            if family in family_owner and family_owner[family]!=pool:raise ValueError('family shared across pools')
            family_owner[family]=pool
            groups[(pool,family,row['goal'])].append(row)
    by_family=defaultdict(list)
    for (pool,family,goal),rows in groups.items():
        if len(rows)!=len(EXPECTED[pool]) or {r['fault_type'] for r in rows}!=EXPECTED[pool]:
            raise ValueError('incomplete or duplicate paired fault group')
        message=json.dumps([pool,family,goal],ensure_ascii=False,separators=(',',':')).encode()
        rank=hmac.new(key,message,hashlib.sha256).hexdigest()
        by_family[(pool,family)].append((rank,goal,rows))
    chosen=[]
    for family in sorted(by_family):
        groups_for_family=sorted(by_family[family],key=lambda item:(item[0],item[1]))
        if len(groups_for_family)<groups_per_family:raise ValueError('insufficient task groups')
        for _,_,rows in groups_for_family[:groups_per_family]:
            chosen.extend({'pool':family[0],'case':row} for row in sorted(rows,key=lambda item:item['fault_type']))
    return chosen

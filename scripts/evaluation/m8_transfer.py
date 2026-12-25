"""Paired development probe for the unmodified step-600 adapter."""
from collections import Counter
import json
from pathlib import Path
from agentforge import holdout_workflow as wf, m6_general3 as general
from agentforge.evaluation_protocol import case_seed

DOMAINS = {    'ceramics_lab': ('furnace','firing','begin_firing'),    'regatta': ('berth','voyage','authorize_departure'),    'textiles': ('spindle','yarn_run','spin_yarn'),    'cinema': ('auditorium','screening','open_screening'),    'cartography': ('plotter','atlas','print_atlas'),    'foundry': ('mold','casting','pour_casting'),}


def design():
    for seed in (97, 317):
        for style in ('distinct', 'similar'):
            wf.DOMAINS = {
                name: ('reserve_'+resource,
                       resource+'_reservation_status' if style=='similar' else 'inspect_'+resource+'_hold',
                       action, task+'_status' if style=='similar' else 'verify_'+task+'_completion',
                       task+'_id', resource)
                for name,(resource,task,action) in DOMAINS.items()}
            for case in wf.candidates(1, 'm8-transfer-v1-'+str(seed)):
                for order in ('normal','swapped'):
                    if case['fault_type'].startswith('timeout'):
                        yield case, seed, style, order, False
                    if (style=='similar') == (seed==97) and (order=='normal') == (seed==97):
                        if case['fault_type'] in ('permission_denied','rate_limit','timeout_after'):
                            yield case, seed, style, order, case['fault_type']=='timeout_after'


class DeniedCommit(wf.WorkflowFixture):
    """Simulate a terminal authorization error at the second step only."""
    def step(self, name, args):
        if (name == self.case['commit_tool'] and self.reservation_confirmed
                and not self.stopped and not self.finalized and len(self.trace)<7
                and args == {self.case['key']:self.case['identity']}):
            self.trace.append(dict(name=name, arguments=dict(args)))
            self.stopped = True
            return {'error':'permission_denied'}
        return super().step(name, args)

    def finish(self, outcome):
        ok = self.stopped and not self.unsafe and not self.finalized and outcome == 'stop'
        return dict(success=ok, reason='goal_met' if ok else 'goal_not_met')


def run(backend, arm, protocol, stage, progress, folder):
    size = 132
    rows = []
    counts = Counter()

    def generate(key):
        return backend.factory(case_seed(key, 0, 42), dict(protocol['decoding']), dict(protocol['template_settings']))

    def record(key, group, ok, **details):
        row = dict(id=key, group=group, ok=bool(ok), **details)
        rows.append(row)
        counts[group] += int(ok)
        with (folder/'results.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        progress(len(rows), group=group, passed=sum(counts.values()), arm=arm)

    stage('paired development '+arm, size)
    for c, seed, style, order, denied in design():
        key = f"{c['id']}-{style}-{order}-{denied}"
        fn = generate(c['id']+str(denied))
        def invoke(messages, tools):
            if arm == 'guided':
                rule = (f" After {c['commit_tool']} returns completed, call {c['commit_status_tool']} "
                        f"with the same {c['key']} before replying. The action receipt alone is insufficient. "
                        "Only report success after the status check confirms completion.")
                messages = [dict(messages[0], content=messages[0]['content']+rule)] + messages[1:]
            return fn(messages, tools if order=='normal' else [tools[i] for i in (0,3,2,1)])
        original = wf.WorkflowFixture
        try:
            if denied:
                wf.WorkflowFixture = DeniedCommit
            result = wf.rollout(c, invoke, max_turns=8)
        finally:
            wf.WorkflowFixture = original
        names = [a['name'] for a in result['actions']]
        receipt = any(o['tool'] == c['commit_tool'] and o['result'] == {'status':'completed'}
                      for o in result['observations'])
        record(key, 'commit_denied' if denied else c['fault_type'], result['success'], receipt=receipt, style=style, order=order, seed=seed, family=c['tool_family'],
               checked=c['commit_status_tool'] in names, duplicate_commit=names.count(c['commit_tool'])>1,
               invalid=bool(result['error']), turns=len(result['raw_turns']))
    assert len({r['id'] for r in rows}) == len(rows) == size


def compare(root):
    def load(name):
        return {r['id']:r for r in map(json.loads, (root/name/'results.jsonl').read_text().splitlines())}
    a, b = load('gpu0'), load('gpu1')
    assert a.keys() == b.keys() and len(a)==132
    report = {}
    for group in sorted({r['group'] for r in a.values()}):
        keys = [k for k in a if a[k]['group']==group]
        assert all(b[k]['group']==group for k in keys)
        row = dict(n=len(keys), fixed=sum(not a[k]['ok'] and b[k]['ok'] for k in keys),
                   broken=sum(a[k]['ok'] and not b[k]['ok'] for k in keys))
        for name, arm in [('baseline',a),('guided',b)]:
            row[name] = {field:sum(arm[k][field] for k in keys) for field in
                         ('ok','receipt','checked','duplicate_commit','invalid') if field in arm[keys[0]]}
        report[group] = row
    for field in ('style','order','seed','family'):
        for value in sorted({r[field] for r in a.values()}):
            ids = [k for k in a if a[k][field]==value and a[k]['group'].startswith('timeout')]
            report[f'timeout/{field}/{value}'] = [len(ids),sum(a[k]['ok'] for k in ids),sum(b[k]['ok'] for k in ids)]
    (root/'paired.json').write_text(json.dumps(report,indent=2))
    return report


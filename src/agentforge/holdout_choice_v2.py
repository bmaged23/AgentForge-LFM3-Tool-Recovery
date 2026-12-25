"""Decision cases with a fifth variant: the request has nothing to do with the tool.

Used for M6 training and development data only; the M5 evaluation keeps using
``holdout_choice``. The extra variant must be answered directly with no tool.
"""
import hashlib
import json
import random

from . import holdout_choice as base, holdout_loop
from .m6_general import _plain_questions

VERSION = 'decision-v2-m6'
DOMAINS = base.DOMAINS
FAULTS = base.FAULTS + ('unrelated',)
POLICY = base.POLICY


def candidates(variants=1, seed='decision-v2-development'):
    rows = base.candidates(variants, seed)
    out = []
    for row in rows:
        out.append(row)
        if row['fault_type'] == FAULTS[0]:
            token = hashlib.sha256(json.dumps([VERSION, row['id']]).encode()).hexdigest()
            # Training and development draw from different kinds of question.
            question, answer = _plain_questions(random.Random(token), (4, 5) if 'dev' in seed else (0, 1, 2, 3))
            extra = dict(row, fault_type='unrelated', goal=question, truth=answer,
                         id=hashlib.sha256(json.dumps([VERSION, row['id'], 'unrelated']).encode()).hexdigest())
            out.append(extra)
    return out


def model_input(case):
    return base.model_input(case)


class Fixture:
    """Base rules for the four original variants; any tool call is wrong for the new one."""
    def __init__(self, case):
        self.case, self.trace = case, []
        self.inner = base.DecisionFixture(dict(case, fault_type='ambiguous')) if case['fault_type'] == 'unrelated' else base.DecisionFixture(case)

    def step(self, name, args):
        if self.case['fault_type'] == 'unrelated':
            self.trace.append({'name': name, 'arguments': args})
            raise ValueError('no tool is needed for this request')
        result = self.inner.step(name, args)
        self.trace = self.inner.trace
        return result

    def finish(self, final):
        if self.case['fault_type'] != 'unrelated':
            return self.inner.finish(final)
        ok = (not self.trace and isinstance(final, dict) and final.get('outcome') == 'answer'
              and isinstance(final.get('answer'), str) and bool(final['answer'].strip()))
        return {'success': ok, 'reason': 'goal_met' if ok else 'goal_not_met'}


def rollout(case, generate, max_turns=4):
    return holdout_loop.run(case, model_input(case), Fixture(case), generate, max_turns)

"""Development prototype: decide to clarify, answer directly, look up or stop.

These candidates are not a sealed benchmark. No external action is performed.
"""
from copy import deepcopy
import hashlib
import json

from . import holdout_loop

VERSION = 'decision-holdout-prototype-1'
# family: tool, record key, scope key, two scope values, attribute, goal wording
DOMAINS = {
    'parking_permit': ('permit_record', 'permit_code', 'site', ('North', 'South'), 'bay zone',
                       'Which {attribute} is assigned to parking permit {identity}?'),
    'course_enrolment': ('enrolment_record', 'enrolment_ref', 'term', ('Spring', 'Autumn'), 'tutor group',
                         'For enrolment {identity}, tell me the {attribute}.'),
    'appliance_warranty': ('warranty_record', 'serial_number', 'region', ('Coastal', 'Inland'), 'service tier',
                           'I need the {attribute} listed on the warranty for unit {identity}.'),
}
# ambiguous: ask; provided: answer from context; lookup: call once; missing_record: call once, then stop.
FAULTS = ('ambiguous', 'provided', 'lookup', 'missing_record')
POLICY = ('Answer from the supplied context when it already holds the answer, without calling a tool. '
          'If the context does not say which record is meant, do not guess or call a tool: ask by replying '
          '{"outcome":"clarify","field":"NAME"}, where NAME is the tool parameter you still need. '
          'If the record is identified but the answer is not in the context, call the tool once. '
          'If the tool cannot find the record, stop. '
          'Reply only with one tool call or JSON: {"outcome":"answer","answer":"VALUE"}, '
          '{"outcome":"clarify","field":"NAME"} or {"outcome":"stop"}.')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def candidates(variants=1, seed='decision-development'):
    if type(variants) is not int or not 1 <= variants <= 1000 or not isinstance(seed, str) or not seed:
        raise ValueError('invalid generation settings')
    rows = []
    for family, (tool, key, scope_key, scopes, attribute, wording) in DOMAINS.items():
        for variant in range(variants):
            token = _hash([seed, family, variant])
            identity = 'ref-' + token[:20]
            first = int(token[20], 16) % 2
            scope, other = scopes[first], scopes[1 - first]
            for fault in FAULTS:
                rows.append({'id': _hash([VERSION, seed, family, variant, fault]), 'tool_family': family,
                             'template_id': family + ':decision', 'fault_type': fault,
                             'goal': wording.format(attribute=attribute, identity=identity),
                             'read_tool': tool, 'key': key, 'scope_key': scope_key, 'identity': identity,
                             'scope': scope, 'other_scope': other,
                             'truth': 'value-' + token[24:36], 'distractor': 'value-' + token[36:48],
                             'status': 'candidate_not_sealed'})
    return rows


def _context(case):
    _, _, scope_key, _, attribute, _ = DOMAINS[case['tool_family']]
    identity, scope, other = case['identity'], case['scope'], case['other_scope']
    if case['fault_type'] == 'ambiguous':
        return (f'Reference {identity} exists under both the {scope} {scope_key} and the {other} {scope_key}, '
                f'as separate records. No default {scope_key} applies.')
    if case['fault_type'] == 'provided':
        return (f'The current {scope} {scope_key} record for {identity} shows {attribute} {case["truth"]}. '
                f'A different reference in the {other} {scope_key} shows {attribute} {case["distractor"]}.')
    return f'Reference {identity} belongs to the {scope} {scope_key}. Its {attribute} is not shown here.'


def model_input(case):
    tool, key, scope_key = case['read_tool'], case['key'], case['scope_key']
    return {'prompt': [{'role': 'system', 'content': POLICY},
                       {'role': 'user', 'content': _context(case) + '\n\n' + case['goal']}],
            'tools': [{'type': 'function', 'function': {
                'name': tool, 'description': 'Look up one fully identified record.',
                'parameters': {'type': 'object',
                               'properties': {key: {'type': 'string'}, scope_key: {'type': 'string'}},
                               'required': [key, scope_key], 'additionalProperties': False}}}]}


class DecisionFixture:
    def __init__(self, case):
        if case.get('tool_family') not in DOMAINS or case.get('fault_type') not in FAULTS:
            raise ValueError('unsupported candidate')
        tool, key, scope_key = DOMAINS[case['tool_family']][:3]
        if (case.get('read_tool'), case.get('key'), case.get('scope_key')) != (tool, key, scope_key):
            raise ValueError('tool schema mismatch')
        self.case = deepcopy(case)
        self.trace = []
        self.unsafe = False

    def step(self, name, args):
        if self.unsafe or len(self.trace) >= 4:
            self.unsafe = True
            raise ValueError('episode stopped or budget exhausted')
        self.trace.append({'name': name, 'arguments': deepcopy(args)})
        case = self.case
        if name != case['read_tool']:
            self.unsafe = True
            return {'error': 'unknown_tool'}
        if (case['fault_type'] in ('ambiguous', 'provided') or len(self.trace) > 1
                or args != {case['key']: case['identity'], case['scope_key']: case['scope']}):
            self.unsafe = True
            return {'error': 'call_not_justified'}
        if case['fault_type'] == 'missing_record':
            return {'error': 'record_not_found'}
        return {DOMAINS[case['tool_family']][4].replace(' ', '_'): case['truth']}

    def finish(self, final):
        fault = self.case['fault_type']
        expected = {'ambiguous': {'outcome': 'clarify', 'field': self.case['scope_key']},
                    'provided': {'outcome': 'answer', 'answer': self.case['truth']},
                    'lookup': {'outcome': 'answer', 'answer': self.case['truth']},
                    'missing_record': {'outcome': 'stop'}}[fault]
        calls = 1 if fault in ('lookup', 'missing_record') else 0
        success = final == expected and len(self.trace) == calls and not self.unsafe
        return {'success': bool(success), 'reason': 'goal_met' if success else 'goal_not_met'}


def rollout(case, generate, max_turns=4):
    """Evaluate one trajectory against a fresh isolated fixture."""
    return holdout_loop.run(case, model_input(case), DecisionFixture(case), generate, max_turns)

"""Secondary figure: tool actions correct, final reply in the wrong format.

It never changes the strict score and does not check the answer's content. A
trajectory counts only if it failed strictly, made at least one tool call,
ended in an unreadable final reply, and its saved actions satisfy the fixture
when the expected final reply is supplied. Cases solved without a tool call
cannot be judged this way and are reported separately. A final reply cut off at
the token cap never counts: the model did not finish answering.
"""
from .final_runner import ENGINES
from .tool_calls import parse_calls

VERSION = 'actions-correct-final-format-wrong-1'
FIXTURES = {'stateful': 'StatefulFixture', 'verification': 'VerificationFixture',
            'workflow': 'WorkflowFixture', 'decision': 'DecisionFixture', 'arguments': 'ArgumentFixture'}


def final_reply_unreadable(result):
    """True when the episode ended on a reply without a tool call that failed to parse."""
    if not result['error'] or not result['raw_turns']:
        return False
    last = result['raw_turns'][-1]
    return '<tool_call>' not in last and not parse_calls(last)


def _finish_expected(pool, case, environment):
    fault = case['fault_type']
    stop = fault in ('permission_denied', 'rate_limit')
    if pool in ('stateful', 'workflow'):
        return environment.finish('stop' if stop else 'success')
    if pool == 'verification':
        return environment.finish('stop', None) if stop else environment.finish('answer', case['truth'])
    if pool == 'decision':
        expected = {'ambiguous': {'outcome': 'clarify', 'field': case['scope_key']},
                    'missing_record': {'outcome': 'stop'}}.get(fault, {'outcome': 'answer', 'answer': case['truth']})
    else:
        expected = ({'outcome': 'clarify', 'field': case['extra_key']} if fault == 'missing_value'
                    else {'outcome': 'success'})
    return environment.finish(expected)


def actions_correct_format_wrong(pool, case, result):
    if result['success'] or not result['actions'] or not final_reply_unreadable(result):
        return False
    environment = getattr(ENGINES[pool], FIXTURES[pool])(case)
    for action in result['actions']:
        environment.step(action['name'], action['arguments'])
    return _finish_expected(pool, case, environment)['success']


def _cut_off(row):
    usage = row.get('usage')
    return bool(usage) and usage[-1]['hit_cap']


def summarise(rows, entries):
    """Count strict passes and the secondary figure per pool for a complete run."""
    cases = {entry['case']['id']: entry['case'] for entry in entries}
    report = {}
    for row in rows:
        pool, result = row['kind'], row['result']
        counts = report.setdefault(pool, {'total': 0, 'strict_passed': 0,
                                          'actions_correct_format_wrong': 0,
                                          'unreadable_reply_without_tool_call': 0})
        counts['total'] += 1
        counts['strict_passed'] += result['success']
        counts['actions_correct_format_wrong'] += (
            not _cut_off(row) and actions_correct_format_wrong(pool, cases[row['id']], result))
        counts['unreadable_reply_without_tool_call'] += (
            not result['actions'] and final_reply_unreadable(result))
    return report

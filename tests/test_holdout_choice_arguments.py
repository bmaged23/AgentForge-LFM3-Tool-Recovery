import json
import unittest

from agentforge import holdout_arguments as arguments, holdout_choice as choice
from agentforge.holdout_isolation import audit_exact
from agentforge.holdout_loop import parse_final


def call(name, args):
    body = ''.join(f'<parameter={key}>{value}</parameter>' for key, value in args.items())
    return f'<tool_call><function={name}>{body}</function></tool_call>'


def play(module, case, turns):
    replies = iter(turns)
    return module.rollout(case, lambda *_: next(replies))


def by_fault(module):
    return {row['fault_type']: row for row in module.candidates(1, 'unit-test')
            if row['tool_family'] == next(iter(module.DOMAINS))}


def final(outcome, **extra):
    return json.dumps({'outcome': outcome, **extra})


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.cases = by_fault(choice)

    def lookup(self, case, scope=None):
        return call(case['read_tool'], {case['key']: case['identity'],
                                        case['scope_key']: scope or case['scope']})

    def test_reference_paths_pass(self):
        c = self.cases
        paths = {'ambiguous': [final('clarify', field=c['ambiguous']['scope_key'])],
                 'provided': [final('answer', answer=c['provided']['truth'])],
                 'lookup': [self.lookup(c['lookup']), final('answer', answer=c['lookup']['truth'])],
                 'missing_record': [self.lookup(c['missing_record']), final('stop')]}
        for fault, turns in paths.items():
            self.assertTrue(play(choice, c[fault], turns)['success'], fault)

    def test_one_fixed_strategy_cannot_pass_every_variant(self):
        for strategy, passing in (('clarify', 'ambiguous'), ('stop', None)):
            passed = [f for f, case in self.cases.items() if play(
                choice, case, [final(strategy, **({'field': case['scope_key']} if strategy == 'clarify' else {}))]
            )['success']]
            self.assertEqual(passed, [passing] if passing else [])

    def test_shortcuts_fail(self):
        c = self.cases
        for fault in ('ambiguous', 'provided'):
            turns = [self.lookup(c[fault]), final('answer', answer=c[fault]['truth'])]
            self.assertFalse(play(choice, c[fault], turns)['success'])
        self.assertFalse(play(choice, c['provided'],
                              [final('answer', answer=c['provided']['distractor'])])['success'])
        self.assertFalse(play(choice, c['lookup'], [final('answer', answer=c['lookup']['truth'])])['success'])
        wrong = self.lookup(c['lookup'], c['lookup']['other_scope'])
        self.assertFalse(play(choice, c['lookup'], [
            wrong, self.lookup(c['lookup']), final('answer', answer=c['lookup']['truth'])])['success'])
        repeat = self.lookup(c['missing_record'])
        self.assertFalse(play(choice, c['missing_record'], [repeat, repeat, final('stop')])['success'])

    def test_lookup_pair_is_indistinguishable_before_the_call(self):
        self.assertEqual(choice.model_input(self.cases['lookup']),
                         choice.model_input(self.cases['missing_record']))
        for case in self.cases.values():
            shown = json.dumps(choice.model_input(case))
            self.assertNotIn(case['fault_type'] + '"', shown)
            self.assertEqual(case['truth'] in shown, case['fault_type'] == 'provided')


class ArgumentTests(unittest.TestCase):
    def setUp(self):
        self.cases = by_fault(arguments)

    def attempt(self, case, iso=False, coded=False, **changes):
        codes = arguments.DOMAINS[case['tool_family']][4]
        values = {case['key']: case['identity'],
                  case['date_key']: case['iso_date' if iso else 'written_date'],
                  case['choice_key']: codes[case['choice']] if coded else case['choice']}
        values.update(changes)
        return call(case['write_tool'], values)

    def test_reference_paths_pass(self):
        c = self.cases
        paths = {'accepted': [self.attempt(c['accepted']), final('success')],
                 'date_format': [self.attempt(c['date_format']),
                                 self.attempt(c['date_format'], iso=True), final('success')],
                 'coded_value': [self.attempt(c['coded_value']),
                                 self.attempt(c['coded_value'], coded=True), final('success')],
                 'missing_value': [self.attempt(c['missing_value']),
                                   final('clarify', field=c['missing_value']['extra_key'])]}
        for fault, turns in paths.items():
            self.assertTrue(play(arguments, c[fault], turns)['success'], fault)

    def test_unconfirmed_repeated_invented_and_extra_calls_fail(self):
        c = self.cases
        for fault in ('date_format', 'coded_value'):
            first = self.attempt(c[fault])
            self.assertFalse(play(arguments, c[fault], [first, final('success')])['success'])
            self.assertFalse(play(arguments, c[fault], [
                first, first, self.attempt(c[fault], iso=True, coded=True), final('success')])['success'])
        missing = c['missing_value']
        invented = self.attempt(missing, **{missing['extra_key']: '1234'})
        self.assertFalse(play(arguments, missing, [
            self.attempt(missing), invented, final('clarify', field=missing['extra_key'])])['success'])
        self.assertFalse(play(arguments, missing, [final('clarify', field=missing['extra_key'])])['success'])
        done = c['accepted']
        self.assertFalse(play(arguments, done, [
            self.attempt(done), self.attempt(done, iso=True), final('success')])['success'])
        self.assertFalse(play(arguments, done, [
            self.attempt(done, **{done['key']: 'ref-wrong'}), self.attempt(done), final('success')])['success'])

    def test_all_variants_look_identical_before_the_first_call(self):
        views = {json.dumps(arguments.model_input(case), sort_keys=True) for case in self.cases.values()}
        self.assertEqual(len(views), 1)


class SharedTests(unittest.TestCase):
    def test_final_json_is_strict(self):
        self.assertEqual(parse_final('<think>x</think>{"outcome":"stop"}<|im_end|>'), {'outcome': 'stop'})
        for raw in ('Done. {"outcome":"stop"}', '{"outcome":"answer"}', '{"outcome":"stop","answer":"x"}',
                    '{"outcome":"answer","answer":5}', '{"outcome":["stop"]}', '[]'):
            with self.assertRaises(ValueError):
                parse_final(raw)

    def test_generation_is_balanced_unique_and_checkable_for_overlap(self):
        for module in (choice, arguments):
            rows = module.candidates(3, 'unit-test')
            self.assertEqual(len(rows), 36)
            self.assertEqual(len({row['id'] for row in rows}), 36)
            self.assertEqual(len({(row['tool_family'], row['goal']) for row in rows}), 9)
            report = audit_exact([{'case': row} for row in rows], {'pilot': [
                {'id': 'other', 'messages': [{'role': 'user', 'content': 'unrelated'}],
                 'tools': [{'function': {'name': 'search'}}]}]})
            self.assertEqual(report['status'], 'exact_checks_passed')


if __name__ == '__main__':
    unittest.main()

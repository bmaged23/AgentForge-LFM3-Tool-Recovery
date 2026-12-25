import json
import unittest

from agentforge import final_runner, holdout_arguments as v1, holdout_arguments_v2 as v2


def call(name, args):
    body = ''.join(f'<parameter={key}>{value}</parameter>' for key, value in args.items())
    return f'<tool_call><function={name}>{body}</function></tool_call>'


class ArgumentsVersionTwoTests(unittest.TestCase):
    def setUp(self):
        self.rows = v2.candidates(2, 'unit-test')

    def test_accepted_words_are_shown_and_only_descriptions_change(self):
        for case in self.rows:
            old, new = v1.model_input(case), v2.model_input(case)
            properties = new['tools'][0]['function']['parameters']['properties']
            for word in v1.DOMAINS[case['tool_family']][4]:
                self.assertIn(word, properties[case['choice_key']]['description'])
            for item in properties.values():
                item.pop('description', None)
            self.assertEqual(old, new)

    def test_variants_look_identical_and_ids_differ_from_version_one(self):
        group = [c for c in self.rows if (c['tool_family'], c['goal']) ==
                 (self.rows[0]['tool_family'], self.rows[0]['goal'])]
        self.assertEqual(len({json.dumps(v2.model_input(c), sort_keys=True) for c in group}), 1)
        self.assertFalse({c['id'] for c in self.rows} & {c['id'] for c in v1.candidates(2, 'unit-test')})

    def test_scoring_matches_version_one(self):
        for case in self.rows:
            codes = v1.DOMAINS[case['tool_family']][4]
            for choice in (case['choice'], codes[case['choice']], case['choice'] + ' package', 'unknown'):
                turns = [call(case['write_tool'], {case['key']: case['identity'],
                              case['date_key']: case['iso_date'], case['choice_key']: choice}),
                         '{"outcome":"success"}']
                results = []
                for module in (v1, v2):
                    replies = iter(turns)
                    results.append(module.rollout(case, lambda *_: next(replies)))
                self.assertEqual(results[0], results[1])

    def test_activation_is_explicit(self):
        original = final_runner.ENGINES['arguments']
        self.addCleanup(final_runner.ENGINES.__setitem__, 'arguments', original)
        self.assertIs(original, v1)
        v2.activate()
        self.assertIs(final_runner.ENGINES['arguments'], v2)


if __name__ == '__main__':
    unittest.main()

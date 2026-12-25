import json
import unittest

from agentforge.holdout_decisions import development_cases, rollout


class DecisionTests(unittest.TestCase):
    def test_reference_answers_and_unnecessary_calls(self):
        for case in development_cases():
            with self.subTest(case=case['id']):
                self.assertTrue(rollout(case, lambda *_: json.dumps(case['expected']))['success'])
                result = rollout(case, lambda *_: '<tool_call><function=lookup_program></function></tool_call>')
                self.assertEqual(result['reason'], 'unnecessary_tool_call')

    def test_guessing_ambiguous_answer_and_wrong_type_fail(self):
        cases = development_cases()
        self.assertFalse(rollout(cases[0], lambda *_: '{"outcome":"answer","answer":"East"}')['success'])
        self.assertFalse(rollout(cases[2], lambda *_: '{"outcome":"answer","answer":15.0}')['success'])

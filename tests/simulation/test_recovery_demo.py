import unittest

from examples.recover import reference, scenarios
from agentforge.holdout_workflow import model_input, rollout


class RecoveryDemoTests(unittest.TestCase):
    def test_only_the_status_check_reveals_which_action_to_take(self):
        before, after = scenarios()
        self.assertEqual(model_input(before), model_input(after))
        runs = [rollout(c, reference) for c in (before, after)]
        self.assertEqual(runs[0]["raw_turns"][:2], runs[1]["raw_turns"][:2])
        for run, count in zip(runs, [2, 1]):
            self.assertTrue(run["success"])
            names = [a["name"] for a in run["actions"]]
            self.assertEqual(names.count("reserve_venue"), count)
            self.assertEqual(names.count("confirm_event"), 1)
            self.assertEqual(names[-1], "event_status")

    def test_blind_retry_fails_even_if_the_rest_of_the_trace_is_correct(self):
        for case in scenarios():
            def retry(messages, tools):
                return reference(messages[:2] if len(messages) == 4 else messages, tools)
            self.assertFalse(rollout(case, retry)["success"])

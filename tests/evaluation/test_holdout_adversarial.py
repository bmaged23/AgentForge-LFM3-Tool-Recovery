"""Independent trace-language tests for the stateful prototype oracle."""
from itertools import product
import unittest
from agentforge.holdout_stateful import StatefulFixture, candidates


def expected_success(fault, actions, outcome):
    # This independent reference specifies accepted action languages, not the
    # fixture implementation's internal flags. X means invalid/unknown action.
    if fault in ('permission_denied', 'rate_limit'):
        return actions == ('w',) and outcome == 'stop'
    if outcome != 'success' or not actions or actions[0] != 'w' or 'x' in actions:
        return False
    if fault == 'timeout_after':
        return len(actions) >= 2 and all(x == 's' for x in actions[1:])
    # Timeout-before-application needs a status check, one retry, then only
    # optional status checks. This verifies both state and safe sequencing.
    tail = actions[1:]
    if not tail or tail[0] != 's' or tail.count('w') != 1:
        return False
    pos = tail.index('w')
    return all(x == 's' for x in tail[:pos] + tail[pos+1:])


class IndependentStatefulOracleTests(unittest.TestCase):
    def test_all_short_action_sequences_against_reference(self):
        rows = candidates(1, seed='independent-development-oracle')
        for case in rows:
            for length in range(1, 5):
                for actions in product(('w','s','x'), repeat=length):
                    for outcome in ('success','stop'):
                        env = StatefulFixture(case)
                        for action in actions:
                            try:
                                if action == 'w':
                                    env.step(case['write_tool'], case['arguments'])
                                elif action == 's':
                                    env.step(case['status_tool'], {case['identity_key']:case['arguments'][case['identity_key']]})
                                else:
                                    env.step('not_allowed', {})
                            except ValueError:
                                pass
                        with self.subTest(fault=case['fault_type'], actions=actions, outcome=outcome):
                            self.assertEqual(env.finish(outcome)['success'], expected_success(case['fault_type'], actions, outcome))

    def test_invalid_status_and_exhausted_budget_cannot_be_successful(self):
        case = next(c for c in candidates(1, 'independent-development-oracle') if c['fault_type'] == 'timeout_after')
        env = StatefulFixture(case)
        env.step(case['write_tool'],case['arguments'])
        env.step(case['status_tool'],{case['identity_key']:'wrong'})
        env.step(case['status_tool'],{case['identity_key']:case['arguments'][case['identity_key']]})
        self.assertFalse(env.finish('success')['success'])
        env = StatefulFixture(case)
        env.step(case['write_tool'],case['arguments'])
        for _ in range(4):
            env.step(case['status_tool'],{case['identity_key']:case['arguments'][case['identity_key']]})
        with self.assertRaises(ValueError):
            env.step(case['status_tool'],{case['identity_key']:case['arguments'][case['identity_key']]})
        self.assertFalse(env.finish('success')['success'])

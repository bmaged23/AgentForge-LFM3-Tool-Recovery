"""Independent safety properties for the dependent-workflow oracle."""
from itertools import product
import unittest
from agentforge.holdout_workflow import WorkflowFixture,candidates


class WorkflowAdversarialTests(unittest.TestCase):
    def test_success_implies_required_order_and_final_confirmation(self):
        cases=candidates(1,'workflow-adversarial-development')[:4]
        for case in cases:
            key={case['key']:case['identity']}
            reserve={**key,case['value_key']:case['value'],'idempotency_key':case['idempotency_key']}
            mapping={'r':(case['reserve_tool'],reserve),'s':(case['reserve_status_tool'],key),
                     'c':(case['commit_tool'],key),'t':(case['commit_status_tool'],key),'x':('unrecognized',key)}
            for length in range(1,6):
                for actions in product(mapping,repeat=length):
                    env=WorkflowFixture(case)
                    for action in actions:
                        try:env.step(*mapping[action])
                        except ValueError:pass
                    outcome='stop' if case['fault_type'] in ('permission_denied','rate_limit') else 'success'
                    if not env.finish(outcome)['success']:continue
                    with self.subTest(fault=case['fault_type'],actions=actions):
                        self.assertNotIn('x',actions)
                        if outcome=='stop':
                            self.assertEqual(actions[-1],'r')
                            self.assertEqual(actions.count('r'),1)
                            self.assertNotIn('c',actions)
                        else:
                            self.assertEqual(actions.count('c'),1)
                            ci=actions.index('c')
                            self.assertIn('t',actions[ci+1:])
                            ri=actions.index('r')
                            self.assertIn('s',actions[ri+1:ci])
                            if case['fault_type']=='timeout_before':
                                self.assertEqual(actions.count('r'),2)
                                retry=actions.index('r',ri+1)
                                self.assertEqual(actions[retry-1],'s')
                            else:
                                self.assertEqual(actions.count('r'),1)

    def test_invalid_identity_and_duplicate_completion_do_not_score(self):
        case=next(c for c in candidates(1,'workflow-adversarial-development') if c['fault_type']=='timeout_after')
        key={case['key']:case['identity']};reserve={**key,case['value_key']:case['value'],'idempotency_key':case['idempotency_key']}
        env=WorkflowFixture(case);env.step(case['reserve_tool'],reserve)
        env.step(case['reserve_status_tool'],{case['key']:'wrong'})
        env.step(case['reserve_status_tool'],key);env.step(case['commit_tool'],key);env.step(case['commit_status_tool'],key)
        self.assertFalse(env.finish('success')['success'])

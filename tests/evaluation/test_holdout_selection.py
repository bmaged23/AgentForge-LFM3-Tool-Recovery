import unittest
from agentforge.holdout_selection import select
from agentforge.holdout_stateful import candidates as stateful
from agentforge.holdout_verification import candidates as verification
from agentforge.holdout_workflow import candidates as workflow


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.pools={'stateful':stateful(3,'selection-development'),
                    'verification':verification(3,'selection-development'),
                    'workflow':workflow(3,'selection-development')}
        self.key=b'k'*32

    def test_paired_selection_is_reproducible_and_order_independent(self):
        first=select(self.pools,2,self.key)
        other={name:list(reversed(rows)) for name,rows in self.pools.items()}
        self.assertEqual(first,select(other,2,self.key))
        self.assertEqual(len(first),9*2*4)
        self.assertEqual(len({r['case']['id'] for r in first}),len(first))

    def test_rejects_incomplete_group_and_duplicate_ids(self):
        broken={name:list(rows) for name,rows in self.pools.items()};broken['stateful'].pop()
        with self.assertRaisesRegex(ValueError,'incomplete'):
            select(broken,2,self.key)
        broken={name:list(rows) for name,rows in self.pools.items()};broken['workflow'].append(broken['workflow'][0])
        with self.assertRaisesRegex(ValueError,'duplicate candidate ID'):
            select(broken,2,self.key)

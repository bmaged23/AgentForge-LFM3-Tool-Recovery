import unittest
from agentforge.holdout import seal, verify


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.dev = [{'id':'d', 'tool_family':'search', 'template_id':'d1', 'goal':'Find the record', 'fault_type':'timeout'}]
        self.hold = [{'id':'h', 'tool_family':'catalog', 'template_id':'h1', 'goal':'Read the catalog', 'fault_type':'timeout'}]
        self.config = {'seed':42, 'max_turns':4}

    def test_detects_changed_cases_and_settings(self):
        manifest = seal(self.hold, self.dev, self.config)
        self.assertTrue(verify(manifest, self.hold, self.dev, self.config))
        with self.assertRaises(ValueError):
            verify(manifest, self.hold, self.dev, {'seed':43, 'max_turns':4})
        with self.assertRaises(ValueError):
            verify(manifest, [dict(self.hold[0], fault_type='partial')], self.dev, self.config)

    def test_rejects_split_leaks(self):
        for field, value in [('id','d'), ('tool_family','Search'), ('template_id','d1'), ('goal',' FIND  the record ')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                seal([dict(self.hold[0], **{field:value})], self.dev, self.config)

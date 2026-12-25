import unittest

from agentforge.simulator import Environment


class EnvironmentTests(unittest.TestCase):
    def test_replay_and_restore(self):
        env = Environment({"search": {"query": {"error": "rate_limit"}}}, 2)
        start = env.snapshot()
        first = env.step("search", "query")
        first_hash = env.state_hash()
        env.restore(start)
        self.assertEqual(env.step("search", "query"), first)
        self.assertEqual(env.state_hash(), first_hash)

    def test_budget_and_unknown_tool(self):
        env = Environment({}, 1)
        self.assertEqual(env.step("send_email", "x"), {"error": "unknown_tool"})
        with self.assertRaises(RuntimeError):
            env.step("send_email", "x")


if __name__ == "__main__":
    unittest.main()

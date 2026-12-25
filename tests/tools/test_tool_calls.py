import unittest

from agentforge.tool_calls import parse_calls


class ToolCallTests(unittest.TestCase):
    def test_extracts_arguments_and_multiple_calls(self):
        text = ("<tool_call><function=add><parameter=x>2</parameter>"
                "<parameter=y> 3 </parameter></function></tool_call>")
        self.assertEqual(parse_calls(text + text), [
            {"name": "add", "arguments": {"x": "2", "y": "3"}},
            {"name": "add", "arguments": {"x": "2", "y": "3"}},
        ])

    def test_rejects_truncated_and_duplicate_arguments(self):
        with self.assertRaises(ValueError):
            parse_calls("<tool_call><function=add>")
        with self.assertRaises(ValueError):
            parse_calls("<tool_call><function=add><parameter=x>1</parameter>"
                        "<parameter=x>2</parameter></function></tool_call>")

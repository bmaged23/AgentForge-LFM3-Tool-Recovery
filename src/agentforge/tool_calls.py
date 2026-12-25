"""Parse the model card's simple XML-style tool-call format."""

import re

CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z_][\w.-]*)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
PARAMETER = re.compile(r"<parameter=([A-Za-z_][\w.-]*)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_calls(text):
    calls = []
    for match in CALL.finditer(text):
        body = match.group(2)
        args = {}
        cursor = 0
        for parameter in PARAMETER.finditer(body):
            if body[cursor:parameter.start()].strip() or parameter.group(1) in args:
                raise ValueError("Malformed or duplicate tool parameter")
            args[parameter.group(1)] = parameter.group(2).strip()
            cursor = parameter.end()
        if body[cursor:].strip():
            raise ValueError("Unexpected text in tool call")
        calls.append({"name": match.group(1), "arguments": args})
    if text.count("<tool_call>") != len(calls) or text.count("</tool_call>") != len(calls):
        raise ValueError("Incomplete or malformed tool call")
    return calls

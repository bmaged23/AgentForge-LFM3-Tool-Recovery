"""Development fixtures for deciding whether a tool call is necessary."""
import json
import re

from .tool_calls import parse_calls


def development_cases():
    """Handwritten cases that vary the decision, not just the record ID."""
    return [
        {'id': 'ambiguous-gallery', 'goal': 'Find the opening hours for the Riverside gallery.',
         'context': 'Two branches use that name: East Riverside and West Riverside.',
         'expected': {'outcome': 'clarify', 'field': 'branch'}},
        {'id': 'ambiguous-period', 'goal': 'Report the attendance for the July exhibition.',
         'context': 'The exhibition ran in July 2024 and July 2025. No default year applies.',
         'expected': {'outcome': 'clarify', 'field': 'year'}},
        {'id': 'provided-count', 'goal': 'How many seats are left?',
         'context': 'There are 42 seats and 27 confirmed bookings.',
         'expected': {'outcome': 'answer', 'answer': 15}},
        {'id': 'provided-location', 'goal': 'Which room hosts the reading?',
         'context': 'The confirmed program lists the reading in Cedar and the workshop in Birch.',
         'expected': {'outcome': 'answer', 'answer': 'Cedar'}},
    ]


def rollout(case, generate):
    """Score an immediate answer or a targeted clarification without tool use."""
    messages = [
        {'role': 'system', 'content': (
            'Use the supplied context. If a required detail is ambiguous, ask for it '
            'using {"outcome":"clarify","field":"branch"} or the applicable field '
            'name. If the context is sufficient, reply with '
            '{"outcome":"answer","answer":VALUE}. Reply only with JSON.'
        )},
        {'role': 'user', 'content': case['context'] + '\n\n' + case['goal']},
    ]
    tools = [{'type': 'function', 'function': {
        'name': 'lookup_program', 'description': 'Look up a fully specified program entry.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}},
                       'required': ['query'], 'additionalProperties': False},
    }}]
    raw = generate(messages, tools)
    try:
        if parse_calls(raw):
            return {'success': False, 'reason': 'unnecessary_tool_call'}
        clean = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
        if '</think>' in clean and '<think>' not in clean:
            clean = clean.split('</think>', 1)[1]
        output = json.loads(clean.removesuffix('<|im_end|>').strip())
    except (ValueError, TypeError):
        return {'success': False, 'reason': 'invalid_output'}
    expected = case['expected']
    success = isinstance(output, dict) and output.keys() == expected.keys() and all(
        type(output[key]) is type(value) and output[key] == value
        for key, value in expected.items()
    )
    return {'success': success, 'reason': 'goal_met' if success else 'wrong_decision'}

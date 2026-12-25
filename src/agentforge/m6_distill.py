"""Self-distilled replies: the untouched model's own words for no-call answers.

Tool-call replies would equal the synthetic targets once they pass the check, so
only plain answers, declines and requests for a missing value are collected, on
requests that differ from the fixed-sentence data. A reply is kept only if a
simple rule accepts it.
"""
import hashlib
import json
import random
import re

from . import m6_general3 as general
from .tool_calls import parse_calls

VERSION = 'm6-distill-1'
COUNTS = {'plain': 200, 'decline': 250, 'missing': 150}
DECLINES = (
    'Is the {city} ferry delayed this morning?', "What are today's opening hours at the {city} museum?",
    'Which {sport} team leads the league at the moment?', 'How much traffic is on the road into {city} right now?',
    "What is today's pollen level in {city}?", 'How many seats are left on flight {reference}?',
    'What is the latest price of a barrel of oil?', 'Is the {city} swimming pool open this afternoon?',
    'Who is on duty at the {city} pharmacy tonight?', 'How long is the wait at the {company} service desk?',
    'How full is the car park in {city} now?', 'What is the tide height in {city} at this moment?',
    'Has {company} published new results today?', 'What did the {city} mayor announce this morning?')
DECLINE_WORDS = ('cannot', "can't", 'can not', 'do not have', "don't have", 'unable', 'not able', 'no function', 'none of',
                 'not available', "doesn't", 'does not', 'no access', 'real-time', 'real time', 'live')


def _plain(rng):
    kind = rng.randrange(4)
    n = rng.randint(3, 60)
    if kind == 0:
        return f'How many centimetres are in {n} metres?', str(n * 100)
    if kind == 1:
        return f'Convert {n} kilometres into metres.', str(n * 1000)
    if kind == 2:
        a, b = rng.randint(50, 150), rng.randint(5, 49)
        return f'What is {a} minus {b}?', str(a - b)
    return f'What is half of {2 * n}?', str(n)


def prompts(excluded=()):
    """Fresh prompts with expectations; none repeats a training or development request."""
    rng = random.Random(VERSION)
    pool = general.tools('train')
    banned = set(excluded)
    out, seen = [], set()

    def shown():
        return [general.schema(t) for t in rng.sample(pool, rng.randint(1, 4))]

    def add(behaviour, user, tools, expected):
        if user in banned or user in seen:
            return
        seen.add(user)
        system = rng.choice(general.SYSTEMS)
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': user}]
        key = hashlib.sha256(json.dumps([behaviour, user, [t['function']['name'] for t in tools]]).encode()).hexdigest()
        out.append({'id': f'{VERSION}:{key[:20]}', 'split': 'train', 'pool': 'general', 'behaviour': behaviour, 'tools': tools,
                    'messages': messages, 'expected': expected})

    while sum(r['behaviour'] == 'plain' for r in out) < COUNTS['plain']:
        question, answer = _plain(rng)
        add('plain', question, shown(), {'answer': answer})
    attempts = 0
    while sum(r['behaviour'] == 'decline' for r in out) < COUNTS['decline'] and attempts < 20000:
        attempts += 1
        values = {'city': rng.choice(general.CITIES), 'sport': rng.choice(general.SPORTS),
                  'company': rng.choice(general.COMPANIES), 'reference': general.PARAMS['reference'][1](rng)}
        add('decline', rng.choice(DECLINES).format(**values), shown(), {'decline': True})
    for record in general.build('train', {'single': 0, 'choose': 0, 'parallel': 0, 'plain': 0, 'decline': 0,
                                          'missing': COUNTS['missing'] * 2}, seed=VERSION):
        if sum(r['behaviour'] == 'missing' for r in out) >= COUNTS['missing']:
            break
        add('missing', record['messages'][-2]['content'], record['tools'], record['expected'])
    return out


def _ok_text(reply):
    return bool(reply) and len(reply) <= 400 and '<tool_call>' not in reply and '<think>' not in reply and '```' not in reply


def keep(record, reply):
    """True if the model's reply is a usable no-call answer."""
    text = reply.replace('<|im_end|>', '').strip()
    if not _ok_text(text) or parse_calls(text):
        return False
    behaviour, expected = record['behaviour'], record['expected']
    if behaviour == 'plain':
        return re.search(rf'(?<![\d.,]){re.escape(expected["answer"])}(?![\d])', text.replace(',', '')) is not None
    if behaviour == 'decline':
        return any(word in text.lower() for word in DECLINE_WORDS)
    if behaviour == 'missing':
        label = general.PARAMS[expected['ask_for']][2].lower().replace('the ', '')
        return '?' in text and any(word in text.lower() for word in label.split()[:2])
    return False


def to_record(record, reply):
    """A training record whose final assistant message is the model's own text."""
    text = reply.replace('<|im_end|>', '').strip()
    messages = record['messages'] + [{'role': 'assistant', 'content': text}]
    return dict(record, messages=messages, source='self-distilled',
                assistant_loss_mask=[m['role'] == 'assistant' for m in messages])

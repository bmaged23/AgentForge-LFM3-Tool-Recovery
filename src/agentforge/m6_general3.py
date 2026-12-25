"""Larger synthetic general function-calling data for SFT v3.

Tools are composed from a shared library of typed parameters and a list of
everyday objects with several actions each, giving about 70 training tools and
12 development tools. Behaviours: one call, tool choice, parallel calls (2 to 4),
plain answers, declining requests no tool can serve, and asking for a missing
value. Every target is computed from the request. Names are checked against BFCL.
"""
import hashlib
import json
import random

from . import m6_general as base
from .tool_calls import parse_calls

VERSION = 'm6-general-3'
SYSTEMS = base.SYSTEMS
CITIES, PEOPLE, THINGS, WORDS = base.CITIES, base.PEOPLE, base.THINGS, base.WORDS
COMPANIES = ('Northwind Freight', 'Lumen Optics', 'Harbor Mills', 'Cobalt Ferries', 'Sable Energy', 'Quarry Foods')
SPORTS = ('rowing', 'curling', 'cycling', 'handball', 'fencing')
LANGS = ('Portuguese', 'Japanese', 'Swahili', 'Estonian', 'Vietnamese', 'Georgian')
PRIORITIES = ('low', 'medium', 'high')
CATEGORIES = ('maintenance', 'billing', 'travel', 'garden', 'kitchen', 'study')
NOTES = ('ring the bell twice', 'leave it at the gate', 'bring a spare key', 'call before arriving', 'fragile contents')


def _date(rng):
    return f'2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}'


def _time(rng):
    return f'{rng.randint(7, 20):02d}:{rng.choice(("00", "15", "30", "45"))}'


def _window(rng):
    start = rng.randint(7, 15)
    return {'start': f'{start:02d}:00', 'end': f'{start + rng.randint(1, 3):02d}:00'}


# key: type, sampler, label, clause templates ({v}, or {start}/{end} for a window)
PARAMS = {
    'city': ('string', lambda r: r.choice(CITIES), 'the city', ('in {v}', 'for {v}')),
    'origin': ('string', lambda r: r.choice(CITIES), 'the departure city', ('leaving from {v}', 'starting out in {v}')),
    'destination': ('string', lambda r: r.choice(CITIES), 'the destination', ('heading to {v}', 'going to {v}')),
    'guest_count': ('integer', lambda r: r.randint(2, 12), 'the number of guests', ('for {v} guests', 'with {v} people')),
    'start_date': ('string', _date, 'the start date', ('beginning {v}', 'with a start on {v}')),
    'end_date': ('string', _date, 'the end date', ('until {v}', 'ending on {v}')),
    'on_date': ('string', _date, 'the date', ('on {v}', 'for the day {v}')),
    'at_time': ('string', _time, 'the time', ('at {v}', 'around {v}')),
    'window': ('object', _window, 'the time window', ('between {start} and {end}', 'sometime from {start} to {end}')),
    'person': ('string', lambda r: r.choice(PEOPLE), "the person's name", ('for {v}', 'under the name {v}')),
    'item_name': ('string', lambda r: r.choice(THINGS), 'the item', ('of the {v}', 'covering the {v}')),
    'quantity': ('integer', lambda r: r.randint(2, 40), 'the quantity', ('in a quantity of {v}', 'totalling {v} pieces')),
    'amount': ('number', lambda r: round(r.uniform(20, 900), 1), 'the amount in euros', ('for {v} euros', 'with a budget of {v} euros')),
    'minutes': ('integer', lambda r: r.choice((15, 20, 30, 45, 60, 90)), 'the length in minutes', ('lasting {v} minutes', 'for {v} minutes')),
    'stars': ('integer', lambda r: r.randint(1, 5), 'the star rating', ('rated {v} stars', 'with {v} stars')),
    'priority': ('string', lambda r: r.choice(PRIORITIES), 'the priority', ('at {v} priority', 'marked {v} urgency')),
    'category': ('string', lambda r: r.choice(CATEGORIES), 'the category', ('in the {v} category', 'filed under {v}')),
    'language': ('string', lambda r: r.choice(LANGS), 'the language', ('in {v}', 'using {v}')),
    'reference': ('string', lambda r: f'{r.choice("QXZKM")}{r.choice("QXZKM")}-{r.randint(1000, 9999)}', 'the reference code',
                  ('with reference {v}', 'using code {v}')),
    'labels': ('array', lambda r: sorted(r.sample(WORDS, 2)), 'the labels', ('tagged {v}', 'with the labels {v}')),
    'sport': ('string', lambda r: r.choice(SPORTS), 'the sport', ('for {v}', 'in {v}')),
    'notify': ('boolean', lambda r: True, 'whether to notify', ('and notify me by message', 'with a confirmation message')),
    'express': ('boolean', lambda r: True, 'whether to rush it', ('with express handling', 'as a rush job')),
    'note': ('string', lambda r: r.choice(NOTES), 'an optional note', ('with the note "{v}"', 'adding the note "{v}"')),
}
VERBS = {
    'reserve': ('reserve', 'a', 'Reserve'), 'cancel': ('cancel', 'my', 'Cancel'), 'change': ('change', 'my', 'Change'),
    'quote': ('get a price quote for', 'a', 'Get a price quote for'), 'check': ('check on', 'my', 'Check on'),
    'log': ('log', 'a', 'Log'), 'rate': ('rate', 'my', 'Rate'), 'confirm': ('confirm', 'my', 'Confirm'),
}
# noun phrase, slug, split, required parameters, optional parameters, verbs
NOUNS = (
    ('cabin stay', 'cabin_stay', 'train', ('city', 'guest_count', 'start_date'), ('notify', 'note'), ('reserve', 'cancel', 'quote')),
    ('shuttle ride', 'shuttle_ride', 'train', ('origin', 'destination', 'at_time'), ('person',), ('reserve', 'change', 'rate')),
    ('tutoring session', 'tutoring_session', 'train', ('category', 'on_date', 'minutes'), ('notify',), ('reserve', 'cancel', 'log')),
    ('bicycle repair', 'bicycle_repair', 'train', ('item_name', 'priority'), ('express', 'note'), ('log', 'check', 'quote')),
    ('invoice', 'invoice', 'train', ('reference', 'amount'), ('note',), ('confirm', 'check', 'change')),
    ('parcel pickup', 'parcel_pickup', 'train', ('city', 'on_date', 'window'), ('express', 'notify'), ('reserve', 'cancel', 'change')),
    ('garden visit', 'garden_visit', 'train', ('city', 'category', 'on_date'), ('note',), ('reserve', 'cancel', 'rate')),
    ('telescope slot', 'telescope_slot', 'train', ('on_date', 'at_time', 'minutes'), ('person',), ('reserve', 'cancel', 'confirm')),
    ('ferry crossing', 'ferry_crossing', 'train', ('origin', 'destination', 'on_date', 'guest_count'), ('express',), ('reserve', 'quote', 'check')),
    ('piano lesson', 'piano_lesson', 'train', ('person', 'on_date', 'minutes'), ('notify',), ('reserve', 'change', 'rate')),
    ('laundry order', 'laundry_order', 'train', ('item_name', 'quantity'), ('express', 'note'), ('log', 'check', 'cancel')),
    ('vet visit', 'vet_visit', 'train', ('person', 'on_date', 'at_time'), ('priority',), ('reserve', 'cancel', 'confirm')),
    ('workshop seat', 'workshop_seat', 'train', ('category', 'guest_count', 'on_date'), ('notify',), ('reserve', 'cancel', 'rate')),
    ('boat rental', 'boat_rental', 'train', ('city', 'start_date', 'end_date'), ('guest_count',), ('reserve', 'quote', 'change')),
    ('camp site', 'camp_site', 'train', ('city', 'start_date', 'guest_count'), ('note',), ('reserve', 'cancel', 'check')),
    ('study room', 'study_room', 'train', ('on_date', 'window'), ('person', 'notify'), ('reserve', 'cancel', 'change')),
    ('charging session', 'charging_session', 'train', ('city', 'at_time', 'minutes'), ('express',), ('reserve', 'log', 'cancel')),
    ('tool loan', 'tool_loan', 'train', ('item_name', 'start_date', 'end_date'), ('person',), ('reserve', 'confirm', 'check')),
    ('gym pass', 'gym_pass', 'train', ('person', 'start_date'), ('notify',), ('reserve', 'quote', 'cancel')),
    ('bakery order', 'bakery_order', 'train', ('item_name', 'quantity', 'on_date'), ('note', 'express'), ('log', 'cancel', 'change')),
    ('language class', 'language_class', 'train', ('language', 'on_date', 'minutes'), ('person',), ('reserve', 'cancel', 'rate')),
    ('sports court', 'sports_court', 'train', ('sport', 'on_date', 'at_time'), ('notify',), ('reserve', 'cancel', 'confirm')),
    ('kayak trip', 'kayak_trip', 'dev', ('city', 'on_date', 'guest_count'), ('note',), ('reserve', 'cancel', 'quote')),
    ('sauna slot', 'sauna_slot', 'dev', ('on_date', 'window'), ('person',), ('reserve', 'change', 'rate')),
    ('bike valet', 'bike_valet', 'dev', ('city', 'reference', 'at_time'), ('express',), ('log', 'check', 'confirm')),
    ('choir rehearsal', 'choir_rehearsal', 'dev', ('person', 'on_date', 'minutes'), ('notify',), ('reserve', 'cancel', 'rate')),
)
DECLINES = (
    ('What is the weather like in {city} right now?', ('city',)), ('What is the latest headline about {category}?', ('category',)),
    ('Is flight {reference} running on time?', ('reference',)), ('What is the current price of {company} shares?', ('company',)),
    ('Who won the {sport} match last night?', ('sport',)), ('How crowded is the central station in {city} at this moment?', ('city',)),
    ('What is the euro exchange rate today for {company}?', ('company',)), ('Are there any road closures near {city} today?', ('city',)),
    ('What was the final score of the {sport} final?', ('sport',)), ('How long is the queue at the {city} post office now?', ('city',)),
)
DECLINE_REPLIES = ('None of the available functions can look that up, so I cannot answer it reliably.',
                   'I do not have a function for that, so I cannot check it for you.',
                   'The functions available here do not cover that request, so I cannot help with it directly.',
                   'That needs live information that none of my functions provide.')


def _tool(noun, verb):
    phrase, slug, split, required, optional, _ = noun
    verb_phrase, article, verb_word = VERBS[verb]
    return {'name': f'{verb}_{slug}', 'description': f'{verb_word} {phrase}.', 'split': split, 'verb': verb,
            'noun': phrase, 'article': article, 'required': required, 'optional': optional}


def tools(split):
    return [_tool(noun, verb) for noun in NOUNS if noun[2] == split for verb in noun[5]]


def schema(tool):
    properties, required = {}, list(tool['required'])
    for key in tool['required'] + tool['optional']:
        kind, _, label, _ = PARAMS[key]
        properties[key] = {'type': kind, 'description': label[0].upper() + label[1:] + '.'}
        if kind == 'array':
            properties[key]['items'] = {'type': 'string'}
        if kind == 'object':
            properties[key].update(properties={'start': {'type': 'string'}, 'end': {'type': 'string'}},
                                   required=['start', 'end'])
    return {'type': 'function', 'function': {'name': tool['name'], 'description': tool['description'],
            'parameters': {'type': 'object', 'properties': properties, 'required': required}}}


def _clause(key, value, rng):
    template = rng.choice(PARAMS[key][3])
    if isinstance(value, dict):
        return template.format(**value)
    if isinstance(value, list):
        value = ' and '.join(value)
    return template.format(v=value)


def _request(tool, rng, optional_rate=0.4, omit=None):
    """Request text and expected arguments; ``omit`` leaves one required value out."""
    keys = [k for k in tool['required'] if k != omit] + [k for k in tool['optional'] if rng.random() < optional_rate]
    values = {k: PARAMS[k][1](rng) for k in tool['required'] + tool['optional']}
    clauses = [_clause(k, values[k], rng) for k in keys]
    verb_phrase = VERBS[tool['verb']][0]
    noun = f"{tool['article']} {tool['noun']}"
    frame = rng.choice(('Please {v} {n} {c}.', 'I need to {v} {n} {c}.', 'Can you {v} {n} {c}?', '{V} {n} {c}.'))
    text = frame.format(v=verb_phrase, V=verb_phrase[0].upper() + verb_phrase[1:], n=noun, c=' '.join(clauses)).replace(' .', '.')
    return text.replace(' ?', '?'), {k: values[k] for k in keys if k != omit}


def build(split, sizes=None, seed=None):
    sizes = sizes or ({'train': {'single': 650, 'choose': 650, 'parallel': 1000, 'plain': 450, 'missing': 250, 'decline': 500},
                       'dev': {'single': 40, 'choose': 40, 'parallel': 150, 'plain': 40, 'missing': 30, 'decline': 40}}[split])
    pool = tools(split)
    rng = random.Random(seed or f'{VERSION}:{split}')
    banned = {r['messages'][-2]['content'] for r in build('train')} if split == 'dev' else set()
    records, seen, attempts = [], set(), [0]

    def add(behaviour, user, shown, calls=None, reply=None, expected=None):
        system = rng.choice(SYSTEMS)
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': user}]
        if calls:
            messages.append({'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': f'call_{i}', 'type': 'function', 'function': {'name': n, 'arguments': a}} for i, (n, a) in enumerate(calls)]})
        else:
            messages.append({'role': 'assistant', 'content': reply})
        key = hashlib.sha256(json.dumps([split, behaviour, user, [t['function']['name'] for t in shown]]).encode()).hexdigest()
        attempts[0] += 1
        if attempts[0] > 400000:
            raise RuntimeError('too many duplicate examples; enlarge the pools')
        if key in seen or user in banned:
            return False
        seen.add(key)
        records.append({'id': f'{VERSION}:{split}:{key[:20]}', 'split': split, 'pool': 'general', 'behaviour': behaviour,
                        'tools': shown, 'messages': messages, 'assistant_loss_mask': [m['role'] == 'assistant' for m in messages],
                        'source': 'agentforge-synthetic-general-3', 'expected': expected})
        return True

    def others(targets, low, high):
        extra = [t for t in pool if t not in targets and t['name'] not in {x['name'] for x in targets}]
        shown = list(targets) + rng.sample(extra, min(rng.randint(low, high), len(extra)))
        rng.shuffle(shown)
        return [schema(t) for t in shown]

    def fill(name, make):
        made = 0
        while made < sizes[name]:
            made += bool(make())

    def single():
        tool = rng.choice(pool)
        text, args = _request(tool, rng)
        return add('single', text, [schema(tool)], calls=[(tool['name'], args)], expected={'calls': [[tool['name'], args]]})

    def choose():
        tool = rng.choice(pool)
        text, args = _request(tool, rng)
        return add('choose', text, others([tool], 1, 5), calls=[(tool['name'], args)], expected={'calls': [[tool['name'], args]]})

    def parallel():
        count = rng.choice((2, 2, 3, 3, 4))
        mode = rng.choice(('same', 'different', 'mixed'))
        if mode == 'same':
            tool = rng.choice(pool)
            picks = [tool] * count
        elif mode == 'different':
            picks = rng.sample(pool, count)
        else:
            first = rng.choice(pool)
            picks = [first, first] + rng.sample(pool, count - 2) if count > 2 else rng.sample(pool, 2)
        parts = [_request(t, rng, 0.2) for t in picks]
        if len({p[0] for p in parts}) < len(parts):
            return False
        joiners = ('', ' Also, ', ' And ', ' Then, ')
        text = parts[0][0] + ''.join(rng.choice(joiners[1:]) + (p[0] if p[0].startswith('I ') else p[0][0].lower() + p[0][1:])
                                     for p in parts[1:])
        calls = [(t['name'], p[1]) for t, p in zip(picks, parts)]
        unique = list({t['name']: t for t in picks}.values())
        return add('parallel', text, others(unique, 0, 3), calls=calls, expected={'calls': [[n, a] for n, a in calls]})

    def plain():
        question, reply = base._plain_questions(rng, (0, 1, 2, 3, 4, 5) if split == 'train' else (0, 1, 2, 3, 4, 5))
        return add('plain', question, others([], 1, 4), reply=reply, expected={'reply': reply})

    def missing():
        tool = rng.choice([t for t in pool if len(t['required']) >= 2])
        omitted = rng.choice(tool['required'])
        text, _ = _request(tool, rng, 0.0, omit=omitted)
        label = PARAMS[omitted][2]
        return add('missing', text, [schema(tool)], reply=f'I still need {label} to do that. Could you tell me {label}?',
                   expected={'ask_for': omitted})

    def decline():
        template, needs = rng.choice(DECLINES)
        values = {'city': rng.choice(CITIES), 'category': rng.choice(CATEGORIES), 'reference': PARAMS['reference'][1](rng),
                  'company': rng.choice(COMPANIES), 'sport': rng.choice(SPORTS)}
        reply = rng.choice(DECLINE_REPLIES)
        return add('decline', template.format(**values), others([], 1, 4), reply=reply, expected={'reply': reply, 'decline': True})

    for name, make in (('single', single), ('choose', choose), ('parallel', parallel), ('plain', plain),
                       ('missing', missing), ('decline', decline)):
        fill(name, make)
    return records


def render_call(name, arguments):
    return base.render_call(name, arguments)


def check(record):
    """Replay a record's own target against the expected calls, reply or question."""
    expected, last = record['expected'], record['messages'][-1]
    if 'ask_for' in expected:
        return 'tool_calls' not in last and last['content'].startswith('I still need ')
    return base.check(record)


def score(record, reply):
    """Did a model reply meet the record's expectation? Calls compare order-free; others need no call."""
    text = reply.replace('<|im_end|>', '').strip()
    expected = record['expected']
    try:
        calls = parse_calls(text)
    except ValueError:
        return False
    if 'calls' not in expected:
        return not calls and bool(text)
    schemas = {t['function']['name']: t['function']['parameters']['properties'] for t in record['tools']}
    try:
        got = [(c['name'], {k: (v if schemas[c['name']][k]['type'] == 'string' else json.loads(v))
                            for k, v in c['arguments'].items()}) for c in calls]
    except (KeyError, ValueError):
        return False
    want = [(n, a) for n, a in expected['calls']]
    key = lambda item: json.dumps(item, sort_keys=True)
    return sorted(map(key, got)) == sorted(map(key, want))

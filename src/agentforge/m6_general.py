"""Synthetic general function-calling examples for SFT v2.

Single calls, tool choice, parallel calls, requests no tool can serve and
requests missing a required value. Every target is computed from the request,
so correctness is checked by comparing parsed calls with the expected ones. No
benchmark question or function name is used; names are checked against BFCL.
"""
import hashlib
import json
import random

from .tool_calls import parse_calls

VERSION = 'm6-general-1'
SYSTEMS = (None, None, 'You are a helpful assistant.', 'Call a function when one fits the request; otherwise answer directly.',
           'You are an assistant with access to functions. Use them only when needed.')
CITIES = ('Lisbon', 'Osaka', 'Nairobi', 'Quito', 'Tallinn', 'Hanoi', 'Cusco', 'Bergen', 'Perth', 'Tbilisi', 'Valletta',
          'Medellin', 'Krakow', 'Bruges', 'Hobart', 'Seville', 'Accra', 'Split', 'Riga', 'Kyoto')
PEOPLE = ('Mara Quillan', 'Teo Brandt', 'Ines Okafor', 'Jonas Varga', 'Priya Nandakumar', 'Luca Ferreira', 'Sana Haddad',
          'Oskar Lindqvist', 'Amira Soto', 'Felix Moreau', 'Yuki Tanabe', 'Dara Whitlock')
THINGS = ('walnut desk', 'trail backpack', 'ceramic kettle', 'linen shirt', 'bike helmet', 'copper pan', 'desk lamp',
          'yoga mat', 'wool scarf', 'garden hose', 'camping stove', 'paper lantern')
WORDS = ('harvest', 'lantern', 'meadow', 'orbit', 'saffron', 'timber', 'velvet', 'ember', 'coral', 'summit')
UNITS = ('kilograms', 'miles', 'liters', 'celsius', 'meters')
LEVELS = ('low', 'medium', 'high')
CAPITALS = {'France': 'Paris', 'Peru': 'Lima', 'Kenya': 'Nairobi', 'Japan': 'Tokyo', 'Norway': 'Oslo', 'Chile': 'Santiago',
            'Egypt': 'Cairo', 'Poland': 'Warsaw', 'Canada': 'Ottawa', 'Greece': 'Athens', 'Vietnam': 'Hanoi', 'Portugal': 'Lisbon'}
DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
SYMBOLS = {'gold': 'Au', 'iron': 'Fe', 'sodium': 'Na', 'silver': 'Ag', 'oxygen': 'O', 'copper': 'Cu', 'helium': 'He'}


def _date(rng):
    return f'2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}'


POOLS = {
    'city': lambda r: r.choice(CITIES), 'person': lambda r: r.choice(PEOPLE), 'thing': lambda r: r.choice(THINGS),
    'word': lambda r: r.choice(WORDS), 'date': _date, 'qty': lambda r: r.randint(2, 40),
    'big': lambda r: r.randint(100, 9000), 'ratio': lambda r: round(r.uniform(0.5, 9.5), 1),
    'unit': lambda r: r.choice(UNITS), 'level': lambda r: r.choice(LEVELS), 'party': lambda r: r.randint(2, 12),
    'sport': lambda r: r.choice(('running', 'swimming', 'cycling', 'rowing', 'climbing', 'tennis', 'yoga')),
    'mins': lambda r: r.choice((15, 20, 25, 30, 45, 60, 90)), 'power': lambda r: r.choice((50, 100, 150, 250, 350)),
    'subject': lambda r: r.choice(('history', 'biology', 'chemistry', 'geometry', 'astronomy', 'poetry')),
    'room': lambda r: r.choice(('kitchen', 'study', 'bedroom', 'hallway', 'garage', 'attic')),
    'temp': lambda r: r.choice((17.5, 18.0, 19.5, 20.0, 21.5, 22.0)),
    'language': lambda r: r.choice(('Portuguese', 'Japanese', 'Swahili', 'Estonian', 'Vietnamese', 'Georgian')),
    'occasion': lambda r: r.choice(('birthday', 'graduation', 'retirement', 'housewarming', 'anniversary')),
    'mood': lambda r: r.choice(('calm', 'upbeat', 'focused', 'nostalgic', 'energetic')),
    'street': lambda r: r.choice(('Maple Row', 'Harbor Lane', 'Quarry Street', 'Elm Court', 'Willow Walk')),
    'tags': lambda r: sorted(r.sample(WORDS, 2)), 'time': lambda r: f'{r.randint(7, 20):02d}:{r.choice(("00", "15", "30", "45"))}',
}
# name, description, split, parameters (name, type, pool, label, required, clause), request phrasings
TOOLS = (
    ('hold_cabin', 'Hold a cabin at a lodge.', 'train', (('place', 'string', 'city', 'the lodge location', True, ''), ('guests', 'integer', 'party', 'the number of guests', True, ''), ('pets', 'boolean', 'flag', 'whether pets come along', False, ' and say that pets are coming')),
     ('Hold a cabin in {place} for {guests} guests', 'I need a lodge cabin near {place}, {guests} people in total')),
    ('plan_hike_route', 'Plan a hiking route.', 'train', (('region', 'string', 'city', 'the starting region', True, ''), ('distance_km', 'number', 'ratio', 'the target distance', True, ''), ('difficulty', 'string', 'level', 'the difficulty', False, ' with {difficulty} difficulty')),
     ('Plan a hike starting in {region} of about {distance_km} km', 'Suggest a {distance_km} km walking route around {region}')),
    ('order_garden_item', 'Order an item for the garden shop.', 'train', (('item', 'string', 'thing', 'the item name', True, ''), ('amount', 'integer', 'qty', 'how many', True, ''), ('gift_note', 'string', 'person', 'the gift recipient', False, ', as a gift for {gift_note}')),
     ('Order {amount} of the {item}', 'Please buy {amount} units of {item}')),
    ('convert_recipe_units', 'Convert a recipe quantity to another unit.', 'train', (('quantity', 'number', 'ratio', 'the quantity', True, ''), ('target_unit', 'string', 'unit', 'the target unit', True, '')),
     ('Convert {quantity} into {target_unit} for my recipe', 'My recipe says {quantity}; express it in {target_unit}')),
    ('log_workout', 'Record a workout session.', 'train', (('activity', 'string', 'sport', 'the activity name', True, ''), ('minutes', 'integer', 'mins', 'the duration in minutes', True, ''), ('when', 'string', 'date', 'the date', False, ' on {when}')),
     ('Log a {activity} session of {minutes} minutes', 'Record that I did {activity} for {minutes} minutes')),
    ('send_greeting_card', 'Send a greeting card.', 'train', (('recipient', 'string', 'person', 'the recipient', True, ''), ('occasion', 'string', 'occasion', 'the occasion', True, ''), ('deliver_on', 'string', 'date', 'the delivery date', False, ' to arrive on {deliver_on}')),
     ('Send {recipient} a {occasion} card', 'I would like a {occasion} card sent to {recipient}')),
    ('find_charging_stop', 'Find an electric vehicle charging stop.', 'train', (('near', 'string', 'city', 'the city', True, ''), ('min_power_kw', 'integer', 'power', 'the minimum power in kW', False, ' offering at least {min_power_kw} kW')),
     ('Find an EV charging stop in {near}', 'Where can I charge my car around {near}')),
    ('subscribe_digest', 'Subscribe an address to a newsletter digest.', 'train', (('topic', 'string', 'subject', 'the topic', True, ''), ('topics_extra', 'array', 'tags', 'extra topics', False, ' and also cover {topics_extra}')),
     ('Subscribe me to the {topic} digest', 'Sign me up for the weekly {topic} newsletter')),
    ('rate_trail', 'Submit a rating for a trail.', 'train', (('trail', 'string', 'word', 'the trail name', True, ''), ('stars', 'integer', 'party', 'the star rating', True, '')),
     ('Rate the {trail} trail {stars} stars', 'Give the {trail} trail a rating of {stars}')),
    ('book_ferry_seat', 'Book a ferry seat.', 'train', (('route', 'string', 'city', 'the destination', True, ''), ('seats', 'integer', 'party', 'the number of seats', True, ''), ('sailing_date', 'string', 'date', 'the sailing date', True, '')),
     ('Book {seats} ferry seats to {route} for {sailing_date}', 'I want {seats} seats on the {sailing_date} ferry heading to {route}')),
    ('translate_snippet', 'Translate a short text.', 'train', (('text', 'string', 'word', 'the text', True, ''), ('language', 'string', 'language', 'the target language', True, '')),
     ('Translate "{text}" into the language of {language}', 'How would I say "{text}" in {language}')),
    ('weigh_parcel_cost', 'Estimate parcel shipping cost.', 'train', (('weight_kg', 'number', 'ratio', 'the parcel weight', True, ''), ('destination', 'string', 'city', 'the destination', True, '')),
     ('Estimate shipping for a {weight_kg} kg parcel to {destination}', 'What would it cost to send {weight_kg} kg to {destination}')),
    ('reserve_court', 'Reserve a sports court.', 'train', (('sport', 'string', 'sport', 'the sport', True, ''), ('start', 'string', 'time', 'the start time', True, ''), ('day', 'string', 'date', 'the day', True, '')),
     ('Reserve a {sport} court at {start} on {day}', 'Put me down for {sport} on {day} at {start}')),
    ('tag_photo_album', 'Add tags to a photo album.', 'train', (('album', 'string', 'word', 'the album name', True, ''), ('labels', 'array', 'tags', 'the labels', True, '')),
     ('Tag the {album} album with {labels}', 'Add the labels {labels} to my {album} album')),
    ('start_study_timer', 'Start a study timer.', 'train', (('subject', 'string', 'subject', 'the subject', True, ''), ('minutes', 'integer', 'mins', 'the minutes', True, '')),
     ('Start a {minutes} minute study timer for {subject}', 'Time me for {minutes} minutes of {subject}')),
    ('adjust_thermostat', 'Set a thermostat target.', 'train', (('room', 'string', 'room', 'the room', True, ''), ('target', 'number', 'temp', 'the target temperature', True, '')),
     ('Set the {room} thermostat to {target}', 'Make the {room} warmer, target {target}')),
    ('request_leave', 'Request time off.', 'dev', (('employee', 'string', 'person', 'the employee', True, ''), ('from_date', 'string', 'date', 'the first day', True, ''), ('days', 'integer', 'party', 'the number of days', True, '')),
     ('Request {days} days of leave for {employee} starting {from_date}', 'File time off for {employee}: {days} days from {from_date}')),
    ('check_tide_window', 'Check a safe tide window.', 'dev', (('harbor', 'string', 'city', 'the harbor', True, ''), ('day', 'string', 'date', 'the day', True, '')),
     ('Check the tide window at {harbor} on {day}', 'When is it safe to launch from {harbor} on {day}')),
    ('compose_playlist', 'Create a playlist.', 'dev', (('mood', 'string', 'mood', 'the mood', True, ''), ('tracks', 'integer', 'qty', 'the number of tracks', True, '')),
     ('Create a {mood} playlist with {tracks} tracks', 'Make me {tracks} tracks for a {mood} mood')),
    ('schedule_pickup', 'Schedule a recycling pickup.', 'dev', (('street', 'string', 'street', 'the street', True, ''), ('slot', 'string', 'time', 'the time slot', True, ''), ('bulky', 'boolean', 'flag', 'whether items are bulky', False, ' and mention that the items are bulky')),
     ('Schedule a recycling pickup on {street} at {slot}', 'Arrange a pickup at {slot} for {street}')),
)

def _value(spec, rng):
    name, kind, pool, label, required, clause = spec
    if kind == 'boolean':
        return True
    return POOLS[pool](rng)


def _phrase(value, kind):
    if kind == 'array':
        return ' and '.join(value)
    return str(value)


def _schema(tool):
    name, description, _, params, _ = tool
    properties, required = {}, []
    for pname, kind, pool, label, req, _ in params:
        properties[pname] = {'type': kind, 'description': label[0].upper() + label[1:] + '.'}
        if kind == 'array':
            properties[pname]['items'] = {'type': 'string'}
        if req:
            required.append(pname)
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties, 'required': required}}}


def _request(tool, rng, include_optional):
    """Return the request text and the expected arguments for one use of a tool."""
    name, _, _, params, phrasings = tool
    values = {spec[0]: _value(spec, rng) for spec in params}
    args = {spec[0]: values[spec[0]] for spec in params if spec[4] or include_optional}
    shown = {spec[0]: _phrase(values[spec[0]], spec[1]) for spec in params}
    text = rng.choice(phrasings).format(**shown)
    for spec in params:
        if not spec[4] and include_optional:
            text += spec[5].format(**shown)
    ending = '?' if text.split()[0] in ('Where', 'What', 'When', 'How', 'Which') else '.'
    return text.rstrip('.?') + ending, args


def _missing_request(tool, rng):
    """A request that names the job but gives no values, plus the first value to ask for."""
    description = tool[1].rstrip('.')
    first = next(spec for spec in tool[3] if spec[4])
    lowered = description[0].lower() + description[1:]
    return rng.choice(('Please ' + lowered + '.', 'I want to ' + lowered + '.', 'Can you help me? I need to ' + lowered + '.')), first


def _plain_questions(rng, kinds=range(6)):
    """Everyday questions with computed answers. Wording avoids common benchmark phrasing."""
    kind = rng.choice(tuple(kinds))
    if kind == 0:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        return (rng.choice((f'Add {a} and {b} for me.', f'Tally up {a} and {b}, please.')), f'{a} + {b} = {a + b}.')
    if kind == 1:
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        return (rng.choice((f'Give me the product of {a} and {b}.', f'What do I get from {a} times {b}?')), f'{a} x {b} = {a * b}.')
    if kind == 2:
        day = rng.randrange(7)
        return (rng.choice((f'After {DAYS[day]}, which weekday is next?', f'Which weekday follows {DAYS[day]}?')),
                f'{DAYS[(day + 1) % 7]} comes after {DAYS[day]}.')
    if kind == 3:
        name = rng.choice(sorted(SYMBOLS))
        return (rng.choice((f'Give me the symbol used for the element {name}.', f'How is the element {name} abbreviated?')),
                f'{name.capitalize()} is abbreviated {SYMBOLS[name]}.')
    if kind == 4:
        word = rng.choice(WORDS)
        return (rng.choice((f'Count the letters in {word}.', f'Tell me the length of the word {word}.')),
                f'{word.capitalize()} has {len(word)} letters.')
    pct, base = rng.choice((10, 20, 25, 50)), rng.choice((40, 80, 120, 200, 360))
    return (rng.choice((f'Work out {pct}% of {base}.', f'Find {pct}% of {base} for me.')),
            f'{pct}% of {base} is {base * pct // 100}.')


def _tools_for(rng, pool, targets, extra):
    others = [t for t in pool if t not in targets]
    chosen = list(targets) + rng.sample(others, min(extra, len(others)))
    rng.shuffle(chosen)
    return chosen


def build(split, per_behaviour=None, seed=None):
    """Return examples; ``split`` picks which tools are used."""
    sizes = per_behaviour or ({'train': {'single': 280, 'choose': 240, 'parallel': 240, 'plain': 240, 'missing': 100},
                               'dev': {'single': 30, 'choose': 25, 'parallel': 25, 'plain': 25, 'missing': 15}}[split])
    pool = [t for t in TOOLS if t[2] == split]
    rng = random.Random(seed or f'{VERSION}:{split}')
    # Development requests never repeat a training request.
    banned = {r['messages'][-2]['content'] for r in build('train')} if split == 'dev' else set()
    records, seen, attempts = [], set(), [0]

    def add(behaviour, user, tools, calls=None, reply=None, expected=None):
        system = rng.choice(SYSTEMS)
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': user}]
        if calls:
            messages.append({'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': f'call_{i}', 'type': 'function', 'function': {'name': n, 'arguments': a}} for i, (n, a) in enumerate(calls)]})
        else:
            messages.append({'role': 'assistant', 'content': reply})
        key = hashlib.sha256(json.dumps([split, behaviour, user, [t['function']['name'] for t in tools]]).encode()).hexdigest()
        attempts[0] += 1
        if attempts[0] > 200000:
            raise RuntimeError('too many duplicate examples; enlarge the pools')
        if key in seen or user in banned:
            return False
        seen.add(key)
        records.append({'id': f'{VERSION}:{split}:{key[:20]}', 'split': split, 'pool': 'general', 'behaviour': behaviour,
                        'tools': tools, 'messages': messages, 'assistant_loss_mask': [m['role'] == 'assistant' for m in messages],
                        'source': 'agentforge-synthetic-general', 'expected': expected})
        return True

    made = 0
    while made < sizes['single']:
        tool = rng.choice(pool)
        text, args = _request(tool, rng, rng.random() < 0.5)
        made += bool(add('single', text, [_schema(tool)], calls=[(tool[0], args)], expected={'calls': [[tool[0], args]]}))
    made = 0
    while made < sizes['choose']:
        tool = rng.choice(pool)
        text, args = _request(tool, rng, rng.random() < 0.4)
        made += bool(add('choose', text, [_schema(t) for t in _tools_for(rng, pool, [tool], rng.randint(1, 4))],
            calls=[(tool[0], args)], expected={'calls': [[tool[0], args]]}))
    made = 0
    while made < sizes['parallel']:
        count = rng.choice((2, 2, 3))
        if rng.random() < 0.5:
            tool = rng.choice(pool)
            picks = [tool] * count
        else:
            picks = rng.sample(pool, count)
        parts = [_request(t, rng, False) for t in picks]
        text = ' '.join((['First, ', 'Then, ', 'Finally, '][i] if rng.random() < 0.3 else '') + p[0] for i, p in enumerate(parts))
        calls = [(t[0], p[1]) for t, p in zip(picks, parts)]
        unique = list(dict.fromkeys(picks))
        made += bool(add('parallel', text, [_schema(t) for t in _tools_for(rng, pool, unique, rng.randint(0, 2))],
            calls=calls, expected={'calls': [[n, a] for n, a in calls]}))
    made = 0
    while made < sizes['plain']:
        question, reply = _plain_questions(rng)
        made += bool(add('plain', question, [_schema(t) for t in rng.sample(pool, rng.randint(1, 3))], reply=reply, expected={'reply': reply}))
    made = 0
    while made < min(sizes['missing'], 3 * len(pool)):
        tool = rng.choice(pool)
        text, dropped = _missing_request(tool, rng)
        label = dropped[3]
        made += bool(add('missing', text, [_schema(tool)], reply=f'I need {label} to do that. Could you tell me {label}?',
            expected={'ask_for': dropped[0]}))
    return records


def render_value(value):
    """Render a value as the model's chat template does."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def render_call(name, arguments):
    body = ''.join(f'<parameter={k}>\n{render_value(v)}\n</parameter>\n' for k, v in arguments.items())
    return f'<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>'


def check(record):
    """Replay a record's own target: parsed calls must equal the expected ones."""
    last = record['messages'][-1]
    expected = record['expected']
    if 'calls' in expected:
        text = '\n\n'.join(render_call(c['function']['name'], c['function']['arguments']) for c in last['tool_calls'])
        parsed = parse_calls(text)
        for call in parsed:
            call['arguments'] = {k: _coerce(v, record, call['name'], k) for k, v in call['arguments'].items()}
        wanted = [{'name': n, 'arguments': a} for n, a in expected['calls']]
        return parsed == wanted
    if 'reply' in expected:
        return last['content'] == expected['reply'] and 'tool_calls' not in last
    return 'tool_calls' not in last and bool(expected['ask_for']) and last['content'].startswith('I need ')


def _coerce(value, record, tool, name):
    kind = next(t for t in record['tools'] if t['function']['name'] == tool)['function']['parameters']['properties'][name]['type']
    return value if kind == 'string' else json.loads(value)

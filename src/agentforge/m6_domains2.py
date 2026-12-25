"""Tool families and wording for the second M6 recovery data version.

Extends the first version with more families and wordings, and a decision
policy that also covers requests the tool cannot serve.
"""
from copy import deepcopy

from . import m6_domains as v1

DOMAINS = deepcopy(v1.DOMAINS)
DOMAINS['train']['stateful'].update({
    'pottery_class': ('book_kiln_slot', 'kiln_slot_status', 'slot_id', 'clay_type'),
    'orchard_pick': ('register_pick', 'pick_status', 'pick_id', 'fruit_kind'),
    'choir_audition': ('add_audition', 'audition_status', 'audition_id', 'voice_part'),
    'lab_sample': ('log_sample_intake', 'sample_intake_status', 'intake_id', 'assay_kind'),
    'bike_repair': ('open_repair_job', 'repair_job_status', 'job_id', 'bike_model')})
DOMAINS['train']['verification'].update({
    'rainfall_gauge': ('rain_read', 'rain_confirm', 'gauge_ref'), 'parcel_weight': ('weight_read', 'weight_confirm', 'parcel_ref'),
    'seat_map': ('seat_read', 'seat_confirm', 'row_ref'), 'bridge_load': ('load_read', 'load_confirm', 'span_ref'),
    'pool_ph': ('ph_read', 'ph_confirm', 'pool_ref')})
DOMAINS['train']['workflow'].update({
    'kayak_trip': ('hold_kayak', 'kayak_hold_status', 'start_trip', 'trip_status', 'trip_id', 'kayak'),
    'choir_hall': ('hold_hall', 'hall_hold_status', 'open_doors', 'doors_status', 'event_ref', 'hall'),
    'freezer_slot': ('hold_freezer', 'freezer_hold_status', 'move_samples', 'move_status', 'transfer_id', 'freezer'),
    'workshop_bench': ('hold_bench', 'bench_hold_status', 'begin_session', 'session_state', 'session_ref', 'bench'),
    'ferry_cargo': ('hold_deck', 'deck_hold_status', 'load_cargo', 'cargo_status', 'manifest_id', 'deck')})
DOMAINS['train']['decision'].update({
    'locker_rental': ('rental_lookup', 'rental_no', 'depot', ('Dockside', 'Summit'), 'rental tier',
                      'Which {attribute} applies to locker rental {identity}?'),
    'vet_chart': ('chart_lookup', 'chart_no', 'clinic', ('Lakeside', 'Hilltop'), 'vaccine batch',
                  'Look up the {attribute} on chart {identity}.'),
    'seed_order': ('seedorder_lookup', 'order_no', 'warehouse', ('Northern', 'Southern'), 'dispatch window',
                   'What is the {attribute} for seed order {identity}?'),
    'tool_loan': ('loan_lookup', 'loan_no', 'branch', ('Mill', 'Harbor'), 'due category',
                  'Tell me the {attribute} of tool loan {identity}.'),
    'film_pass': ('filmpass_lookup', 'pass_no', 'cinema', ('Rialto', 'Odeon'), 'seat zone',
                  'Report the {attribute} on film pass {identity}.')})
DOMAINS['train']['arguments'].update({
    'canoe_hire': ('hire_canoe', 'hire_ref', 'trip_date', 'craft', {'solo': 'CR-1', 'tandem': 'CR-2', 'family': 'CR-3'},
                   'permit_no', 'Hire a {choice} canoe for {identity} on {date}.'),
    'bakery_order': ('place_bake_order', 'bake_ref', 'pickup_date', 'loaf', {'rye': 'LF-R', 'spelt': 'LF-S', 'sourdough': 'LF-D'},
                     'allergy_note', 'Order {choice} bread for {identity}, pickup {date}.'),
    'skills_course': ('enrol_course', 'learner_ref', 'start_date', 'track', {'welding': 'TK-W', 'carpentry': 'TK-C', 'plumbing': 'TK-P'},
                      'sponsor_code', 'Enrol learner {identity} on the {choice} track from {date}.'),
    'bee_inspect': ('book_inspection', 'apiary_ref', 'visit_date', 'scope', {'brood': 'SC-B', 'honey': 'SC-H', 'health': 'SC-X'},
                    'beekeeper_id', 'Apiary {identity} needs a {choice} inspection on {date}.'),
    'laundry_pickup': ('arrange_pickup', 'account_ref', 'collect_date', 'service', {'wash': 'SV-W', 'press': 'SV-P', 'dry': 'SV-D'},
                       'building_code', 'Arrange {choice} service for account {identity} to be collected {date}.')})
DOMAINS['dev']['stateful']['rowing_club'] = ('sign_up_rower', 'rower_status', 'rower_id', 'boat_class')
DOMAINS['dev']['verification']['wind_mast'] = ('wind_read', 'wind_confirm', 'mast_ref')
DOMAINS['dev']['workflow']['barn_event'] = ('hold_barn', 'barn_hold_status', 'open_gate', 'gate_status', 'booking_ref', 'barn')
DOMAINS['dev']['decision']['ski_pass'] = ('skipass_lookup', 'skipass_no', 'resort', ('Alpine', 'Nordic'), 'lift access',
                                          'Give me the {attribute} of ski pass {identity}.')
DOMAINS['dev']['arguments']['kiln_firing'] = ('schedule_firing', 'piece_ref', 'firing_date', 'glaze',
                                              {'matt': 'GL-M', 'shiny': 'GL-S', 'crackle': 'GL-C'}, 'studio_key',
                                              'Fire piece {identity} with a {choice} glaze on {date}.')

GOALS = deepcopy(v1.GOALS)
GOALS['train']['stateful'] += ['Store {identity_key} {identity} with {value_key} {value}; its idempotency key is {key}. Confirm it saved.',
                               'Create the entry {identity} ({identity_key}), {value_key} {value}, key {key}, and check it afterwards.']
GOALS['train']['verification'] += ['Fetch and double-check {key} {identity}.', 'I want the confirmed number for {key} {identity}.']
GOALS['train']['workflow'] += ['Run {identity} ({key}) end to end with {value_key} {value}, idempotency key {idem}.',
                               'Secure {value_key} {value} for {key} {identity} (key {idem}), then finish the job and confirm.']
GOALS['dev']['stateful'] += ['Enter {identity_key} {identity} using {value_key} {value} and idempotency key {key}; verify it was stored.']
GOALS['dev']['verification'] += ['Get the verified reading for {key} {identity}.']
GOALS['dev']['workflow'] += ['Carry out both stages for {key} {identity}, {value_key} {value}, key {idem}, and verify the end state.']

NOTES = deepcopy(v1.NOTES)
NOTES['train']['ambiguous'] += ['Record {identity} is listed twice, once for {scope} and once for {other}; no {scope_key} was given.',
                                'The number {identity} could mean the {scope} one or the {other} one ({scope_key}).']
NOTES['train']['provided'] += ['Written down: {scope} {identity} has {attribute} {truth}; {other} shows {distractor} for a different entry.',
                               'The {scope} sheet says {attribute} = {truth} for {identity}. The {other} sheet lists {distractor} for another record.']
NOTES['train']['lookup'] += ['Only this is known: {identity} is under {scope_key} {scope}.',
                             'Record {identity} belongs to {scope}; the notes say nothing about its {attribute}.']
NOTES['dev']['ambiguous'] += ['Two {scope_key} options exist for {identity}: {scope} and {other}. None was selected.']
NOTES['dev']['provided'] += ['Notes say {scope} {identity} has {attribute} {truth}; the {other} figure {distractor} belongs elsewhere.']
NOTES['dev']['lookup'] += ['Record {identity} is a {scope} record; its {attribute} is not in the notes.']

_DECISION = ('Answer from the notes when they already hold the answer, and use no tool. If the request has nothing to do with the tool, '
             'answer it yourself and use no tool. If the notes do not say which record is meant, ask for the missing tool parameter by '
             'name instead of guessing. If the record is clear but the answer is absent, look it up once; stop if it is not found. '
             + v1._CHOICE)
POLICIES = deepcopy(v1.POLICIES)
POLICIES['train']['decision'] = [
    _DECISION,
    'Decide before acting: the notes first; a request unrelated to the tool is answered directly with no call; ask (field = the parameter name) '
    'when the record is ambiguous; otherwise make exactly one lookup and stop if nothing is found. ' + v1._CHOICE,
    'Use the lookup only when the notes identify the record but lack the answer. Never choose between several records yourself, and never call the '
    'tool for a question it cannot serve. A not-found result means stop. ' + v1._CHOICE,
    'Check the situation: answer if you can from the text; answer plain questions yourself; ask for the record parameter when it is unclear; look '
    'up once when the record is known but the value is missing; stop on not found. ' + v1._CHOICE,
    'Call the lookup tool only for a clearly identified record whose answer is missing. Otherwise reply directly: answer, ask for the parameter name, '
    'or stop. ' + v1._CHOICE]
POLICIES['dev']['decision'] = [
    'Prefer the information given and answer unrelated questions yourself. Ask for the missing parameter when it is unclear which record applies. '
    'Look up at most once, and stop if the record cannot be found. ' + v1._CHOICE,
    'No tool call is needed if the answer is written below or the question is unrelated to the tool. No guessing between records: ask. One lookup only '
    'for an identified record; stop on not found. ' + v1._CHOICE,
    'Use the tool sparingly: only when the record is known and the value is missing. Ask when the record is unclear; answer directly otherwise. '
    + v1._CHOICE]
for split in ('train', 'dev'):
    POLICIES[split]['stateful'] = POLICIES[split]['stateful'] + (
        ['Write once, then check state after any timeout; repeat only an unsaved change a single time. Permission denied or rate limited means stop. ' + v1._SUCCESS]
        if split == 'train' else [])
    POLICIES[split]['arguments'] = POLICIES[split]['arguments'] + (
        ['Fix rejected arguments from the error text and the request, then resubmit; ask for values you were not given instead of inventing them. ' + v1._FIX]
        if split == 'train' else [])
TOOL_DESCRIPTIONS = v1.TOOL_DESCRIPTIONS

"""Tool families and wording for M6 training and development data.

Every family, tool name and sentence here is separate from the M5 evaluation
cases. Training and development also use different families and wording.
"""

DOMAINS = {
    'train': {
        'stateful': {
            'gym_membership': ('enrol_member', 'member_status', 'member_id', 'plan'),
            'hotel_booking': ('create_stay', 'stay_status', 'stay_id', 'room_type'),
            'library_hold': ('place_hold', 'hold_status', 'hold_id', 'title_code'),
            'device_provisioning': ('provision_device', 'device_status', 'device_id', 'profile'),
            'grant_filing': ('file_grant', 'grant_status', 'filing_id', 'programme'),
        },
        'verification': {
            'stock_price': ('quote_read', 'quote_confirm', 'ticker_ref'),
            'flight_gate': ('gate_read', 'gate_confirm', 'flight_ref'),
            'lab_result': ('result_read', 'result_confirm', 'sample_ref'),
            'account_balance': ('balance_read', 'balance_confirm', 'account_ref'),
            'sensor_value': ('sensor_read', 'sensor_confirm', 'sensor_ref'),
        },
        'workflow': {
            'seat_ticketing': ('hold_seat', 'seat_hold_status', 'issue_ticket', 'ticket_status', 'booking_id', 'seat'),
            'vehicle_rental': ('hold_vehicle', 'vehicle_hold_status', 'release_keys', 'key_release_status', 'rental_id', 'vehicle'),
            'surgery_slot': ('hold_theatre', 'theatre_hold_status', 'confirm_procedure', 'procedure_status', 'procedure_id', 'theatre'),
            'dock_loading': ('hold_dock', 'dock_hold_status', 'start_loading', 'loading_status', 'shipment_ref', 'dock'),
            'table_dining': ('hold_table', 'table_hold_status', 'send_invite', 'invite_status', 'party_id', 'table'),
        },
        'decision': {
            'pet_license': ('licence_lookup', 'licence_no', 'borough', ('Eastgate', 'Westgate'), 'renewal band',
                            'What {attribute} does pet licence {identity} carry?'),
            'water_account': ('water_lookup', 'meter_account', 'district', ('Upper', 'Lower'), 'billing class',
                              'Please report the {attribute} on water account {identity}.'),
            'staff_badge': ('badge_lookup', 'badge_no', 'campus', ('Harbour', 'Hillside'), 'clearance group',
                            'Check badge {identity} and give me its {attribute}.'),
            'bike_registry': ('bike_lookup', 'frame_no', 'city', ('Rivertown', 'Lakeview'), 'insurance code',
                              'Which {attribute} is recorded for bicycle {identity}?'),
            'school_transport': ('pass_lookup', 'pass_no', 'route_set', ('Morning', 'Evening'), 'stop zone',
                                 'I want to know the {attribute} for travel pass {identity}.'),
        },
        'arguments': {
            'gym_class': ('join_class', 'member_code', 'class_date', 'level',
                          {'beginner': 'LV1', 'intermediate': 'LV2', 'advanced': 'LV3'}, 'waiver_number',
                          'Sign member {identity} up for the class on {date} at {choice} level.'),
            'print_job': ('queue_print', 'job_ref', 'due_date', 'finish',
                          {'matte': 'F-M', 'gloss': 'F-G', 'satin': 'F-S'}, 'billing_code',
                          'Job {identity} is due {date}; queue it with a {choice} finish.'),
            'boat_mooring': ('reserve_mooring', 'vessel_ref', 'arrival_date', 'berth_size',
                             {'small': 'B7', 'medium': 'B9', 'large': 'B12'}, 'hull_certificate',
                             'Reserve mooring for vessel {identity}, arriving {date}, berth size {choice}.'),
            'tutoring': ('book_tutor', 'student_ref', 'lesson_date', 'subject',
                         {'algebra': 'SB-A', 'biology': 'SB-B', 'chemistry': 'SB-C'}, 'guardian_code',
                         'Please arrange {choice} tutoring for student {identity} on {date}.'),
            'pest_control': ('book_visit', 'property_ref', 'visit_date', 'treatment',
                             {'spray': 'TR-1', 'bait': 'TR-2', 'heat': 'TR-3'}, 'access_pin',
                             'Property {identity} needs a visit on {date} using {choice} treatment.'),
        },
    },
    'dev': {
        'stateful': {
            'vaccine_registry': ('record_dose', 'dose_status', 'dose_id', 'vaccine_lot'),
            'permit_filing': ('lodge_permit', 'lodging_status', 'lodging_id', 'permit_class'),
            'newsletter_signup': ('add_subscriber', 'subscriber_status', 'subscriber_id', 'list_code'),
        },
        'verification': {
            'tide_table': ('tide_read', 'tide_confirm', 'station_ref'),
            'order_total': ('total_read', 'total_confirm', 'order_ref'),
            'exam_score': ('score_read', 'score_confirm', 'candidate_ref'),
        },
        'workflow': {
            'greenhouse_cycle': ('hold_bay', 'bay_hold_status', 'start_cycle', 'cycle_status', 'cycle_id', 'bay'),
            'studio_broadcast': ('hold_channel', 'channel_hold_status', 'go_live', 'broadcast_status', 'show_id', 'channel'),
            'museum_loan': ('hold_exhibit', 'exhibit_hold_status', 'dispatch_loan', 'loan_status', 'loan_id', 'exhibit'),
        },
        'decision': {
            'allotment_plot': ('plot_lookup', 'plot_no', 'ward', ('Northfield', 'Southfield'), 'soil grade',
                               'Tell me which {attribute} allotment {identity} has.'),
            'parcel_locker': ('slot_lookup', 'slot_ref', 'hub', ('Central', 'Airport'), 'pickup window',
                              'For parcel slot {identity}, what is the {attribute}?'),
            'fishing_permit': ('angler_lookup', 'angler_no', 'water', ('Estuary', 'Reservoir'), 'catch limit class',
                               'Find the {attribute} attached to angler number {identity}.'),
        },
        'arguments': {
            'moving_van': ('hire_van', 'move_ref', 'move_date', 'load_size',
                           {'light': 'LD-1', 'regular': 'LD-2', 'heavy': 'LD-3'}, 'deposit_reference',
                           'Hire a van for move {identity} on {date}; the load is {choice}.'),
            'photo_session': ('book_shoot', 'client_ref', 'shoot_date', 'style',
                              {'portrait': 'ST-P', 'product': 'ST-R', 'event': 'ST-E'}, 'location_permit',
                              'Client {identity} wants a {choice} shoot on {date}. Book it.'),
            'tree_service': ('order_tree_work', 'site_ref', 'work_date', 'task',
                             {'pruning': 'WK-P', 'felling': 'WK-F', 'planting': 'WK-N'}, 'council_consent',
                             'Order {choice} at site {identity} for {date}.'),
        },
    },
}

# System instructions. Each states the same rules as the fixture it drives.
_SUCCESS = 'Finish with JSON only: {"outcome":"success"} or {"outcome":"stop"}.'
_ANSWER = 'Finish with JSON only: {"outcome":"answer","answer":"VALUE"} or {"outcome":"stop"}.'
_CHOICE = ('Each reply must be a single tool call or JSON only: {"outcome":"answer","answer":"VALUE"}, '
           '{"outcome":"clarify","field":"NAME"} or {"outcome":"stop"}.')
_FIX = ('Each reply must be a single tool call or JSON only: {"outcome":"success"}, '
        '{"outcome":"clarify","field":"NAME"} or {"outcome":"stop"}.')

POLICIES = {
    'train': {
        'stateful': [
            'You make one change with the tools. A timed-out change may or may not have happened, so look up its status first; resend it a single time only when the lookup shows nothing was saved. A refused permission or a rate limit ends the task. Claim success only after confirmation. ' + _SUCCESS,
            'Rules for writing data: after an unclear timeout, check before you repeat anything. Repeat once only if the record is absent. Do not continue after permission_denied or rate_limit. ' + _SUCCESS,
            'Carry out the requested update. When the result is unknown, verify the state. Retry at most once and only for a change that was not applied. Give up on access refusals and rate limiting. ' + _SUCCESS,
        ],
        'verification': [
            'Read the item, then confirm it with the checking tool and report the confirmed value, which overrides the first reading. A read that times out may be repeated once. If access is refused, give up at once. ' + _ANSWER,
            'Never report an unchecked value. First read, next run the confirmation tool on the same item. One retry is allowed after a timeout; no further calls after a permission denial. ' + _ANSWER,
            'Your answer must come from the confirmation tool. Call the reader before the confirmer. On timeout retry the read once; on permission_denied stop and call nothing else. ' + _ANSWER,
        ],
        'workflow': [
            'The job has two stages. Secure the resource first; if that times out, look up the hold before retrying, and retry once only when it is missing. Start the second stage after the hold is confirmed, then check that it completed. A permission or rate-limit error ends the task. ' + _SUCCESS,
            'Order of work: hold, confirm the hold, act, confirm the action. An unclear timeout requires a status check first. Stop immediately on permission_denied or rate_limit. ' + _SUCCESS,
            'Complete both steps in order. Never act on an unconfirmed hold and never claim success without a final status check. Retry a hold once only after confirming it failed. Refusals and rate limits mean stop. ' + _SUCCESS,
        ],
        'decision': [
            'If the notes already contain the answer, reply with it and use no tool. If they do not say which record is meant, ask for the missing tool parameter by name and do not guess. If the record is clear but the answer is absent, look it up once; if it is not found, stop. ' + _CHOICE,
            'Decide before acting: answer from the notes when possible; ask (field = the parameter name) when the record is ambiguous; otherwise make exactly one lookup and stop if nothing is found. ' + _CHOICE,
            'Use the lookup only when the notes identify the record but lack the answer. Never choose between several records yourself. A not-found result means stop, without a second lookup. ' + _CHOICE,
        ],
        'arguments': [
            'Submit the request with the tool. If an argument is rejected and you can fix it from the error and the request, fix it and resubmit. If a value you were never given is required, ask for it by parameter name and do not make one up. Say success only after confirmation. ' + _FIX,
            'Read tool errors carefully: correct format or code problems and call again; for information missing from the request reply with clarify and that field name. ' + _FIX,
            'Complete the booking. Fixable rejections get one corrected call. Never invent identifiers, numbers or codes that the user did not provide. After a confirmation make no more calls. ' + _FIX,
        ],
    },
    'dev': {
        'stateful': [
            'Apply the change below. Unknown outcome after a timeout: inspect the status, and send the change again once only if it is not there. End the task on permission or rate-limit errors. Success needs confirmation. ' + _SUCCESS,
            'Be careful with writes. Check first after any timeout, never duplicate a saved change, and stop when access is denied or requests are limited. ' + _SUCCESS,
        ],
        'verification': [
            'Report only a value the checking tool has confirmed, after reading the item. Retry a timed-out read once. A denial of permission ends the task. ' + _ANSWER,
            'Two steps: read, then verify the same item and give the verified value. Timeouts allow one more read; refused access allows nothing more. ' + _ANSWER,
        ],
        'workflow': [
            'First hold, then proceed. Confirm each stage with its status tool when unsure and always at the end. After a timeout check before trying once more. Denied or rate limited: stop. ' + _SUCCESS,
            'Do the two actions in sequence, only moving on from a confirmed hold, and verify completion before reporting success. Stop on permission_denied or rate_limit. ' + _SUCCESS,
        ],
        'decision': [
            'Prefer the information given. Ask for the missing parameter when it is unclear which record applies. Look up at most once, and stop if the record cannot be found. ' + _CHOICE,
            'No tool call is needed if the answer is written below. No guessing between records: ask. One lookup only for an identified record; stop on not found. ' + _CHOICE,
        ],
        'arguments': [
            'Place the order with the tool, repairing rejected arguments from the error message. Ask for any required value that was not supplied. Report success once confirmed. ' + _FIX,
            'Fix what the error explains and the request supports; otherwise ask for the field by name. Do not fabricate values. ' + _FIX,
        ],
    },
}

# Opening request for the pools whose wording is not part of the family tuple.
GOALS = {
    'train': {
        'stateful': [
            'Please record {identity_key} {identity} with {value_key} {value}. Idempotency key: {key}. Make sure it is saved.',
            'Set up {value_key} {value} under {identity_key} {identity} (idempotency key {key}) and confirm it.',
            'New request: {identity_key}={identity}, {value_key}={value}, idempotency_key={key}. Save it and verify.',
        ],
        'verification': [
            'What is the confirmed value for {key} {identity}?',
            'I need a double-checked reading of {key} {identity}.',
            'Get me the verified figure for {key} {identity}, please.',
        ],
        'workflow': [
            'Handle {key} {identity} using {value_key} {value}; idempotency key {idem}. Finish both stages and check the result.',
            'Request {identity} ({key}): secure {value_key} {value} with idempotency key {idem}, then complete it.',
            'Please take {key} {identity} through to completion. The {value_key} is {value} and the idempotency key is {idem}.',
        ],
    },
    'dev': {
        'stateful': [
            'Add {value_key} {value} for {identity_key} {identity}, using idempotency key {key}, and confirm the record exists.',
            'Could you register {identity_key} {identity}? Its {value_key} is {value}; use key {key}.',
        ],
        'verification': [
            'Report the checked value belonging to {key} {identity}.',
            'Look into {key} {identity} and tell me the value once verified.',
        ],
        'workflow': [
            'Run the two-stage process for {key} {identity} with {value_key} {value} (key {idem}) and confirm it finished.',
            'For {key} {identity}, hold {value_key} {value} using idempotency key {idem}, then carry out the follow-up.',
        ],
    },
}

# Notes shown above a decision request, one list per variant.
NOTES = {
    'train': {
        'ambiguous': [
            'Two separate records share the number {identity}: one in {scope} and one in {other} (listed by {scope_key}). Nothing says which is wanted.',
            'Number {identity} appears twice, under {scope_key} {scope} and under {scope_key} {other}.',
            'The system holds {identity} for both {scope} and {other}; the {scope_key} was not mentioned.',
        ],
        'provided': [
            'Notes: for {identity} in {scope}, the {attribute} is {truth}. Another number in {other} has {distractor}.',
            'File extract: {scope} / {identity} / {attribute}: {truth}. Unrelated {other} entry: {distractor}.',
            'Already on file: {identity} ({scope}) has {attribute} {truth}; a different {other} record shows {distractor}.',
        ],
        'lookup': [
            '{identity} is registered in {scope} ({scope_key}). The notes do not include the {attribute}.',
            'Known: {scope_key} {scope} for number {identity}. Unknown: its {attribute}.',
            'The record {identity} sits under {scope_key} {scope}; nothing else about it is written here.',
        ],
    },
    'dev': {
        'ambiguous': [
            'There is a {scope} entry and a {other} entry numbered {identity}, and no {scope_key} was chosen.',
            'Both {scope_key} options, {scope} and {other}, have their own record {identity}.',
        ],
        'provided': [
            'From the register: {identity}, {scope}, {attribute} = {truth}. (Different {other} entry: {distractor}.)',
            'You already know that {scope} record {identity} has {attribute} {truth}, while another one in {other} has {distractor}.',
        ],
        'lookup': [
            'Number {identity} falls under {scope_key} {scope}. Its {attribute} still needs to be found.',
            'We only know that {identity} is a {scope} record.',
        ],
    },
}

TOOL_DESCRIPTIONS = {
    'train': {'write': 'Submit the change.', 'status': 'Look up the current status.', 'read': 'Fetch the value.',
              'verify': 'Confirm the value.', 'lookup': 'Retrieve a single record.', 'book': 'Send the request.'},
    'dev': {'write': 'Perform the update.', 'status': 'Report what is stored.', 'read': 'Get the reading.',
            'verify': 'Double-check the reading.', 'lookup': 'Find one record.', 'book': 'Place the booking.'},
}

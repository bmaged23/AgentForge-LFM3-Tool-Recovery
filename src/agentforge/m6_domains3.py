"""Third round of M6 recovery wording and families.

Adds role-specific tool descriptions (two status tools and two action tools no
longer share one text), four more tool families per task kind and more wordings.
"""
from copy import deepcopy

from . import m6_domains2 as v2

DOMAINS = deepcopy(v2.DOMAINS)
DOMAINS['train']['stateful'].update({
    'weaving_loom': ('reserve_loom_run', 'loom_run_status', 'run_id', 'yarn_type'),
    'crop_survey': ('file_survey', 'survey_status', 'survey_id', 'field_code'),
    'court_hearing': ('docket_hearing', 'hearing_status', 'hearing_id', 'courtroom'),
    'radio_slot': ('book_airtime', 'airtime_status', 'airtime_id', 'show_name')})
DOMAINS['train']['verification'].update({
    'humidity_probe': ('humidity_read', 'humidity_confirm', 'probe_ref'), 'tram_arrival': ('arrival_read', 'arrival_confirm', 'tram_ref'),
    'crate_count': ('count_read', 'count_confirm', 'crate_ref'), 'soil_ph': ('soil_read', 'soil_confirm', 'plot_ref')})
DOMAINS['train']['workflow'].update({
    'dye_vat': ('hold_vat', 'vat_hold_status', 'begin_dyeing', 'dyeing_status', 'batch_id', 'vat'),
    'glass_kiln': ('hold_glasskiln', 'glasskiln_hold_status', 'fire_pieces', 'firing_status', 'firing_id', 'glasskiln'),
    'rooftop_event': ('hold_terrace', 'terrace_hold_status', 'open_event', 'event_open_status', 'gala_id', 'terrace'),
    'clinic_room': ('hold_exam_room', 'exam_room_hold_status', 'admit_patient', 'admission_status', 'visit_id', 'exam_room')})
DOMAINS['train']['decision'].update({
    'boat_slip': ('slip_lookup', 'slip_no', 'marina', ('Cove', 'Bluff'), 'mooring class', 'What {attribute} is assigned to slip {identity}?'),
    'library_card': ('card_lookup', 'card_no', 'branch', ('Elm', 'Pine'), 'loan limit', 'Show the {attribute} for library card {identity}.'),
    'parking_bay': ('bay_lookup', 'bay_no', 'garage', ('Level A', 'Level B'), 'tariff band', 'Which {attribute} is on bay {identity}?'),
    'plant_pass': ('plantpass_lookup', 'pass_ref', 'site', ('Foundry', 'Mill Yard'), 'access tier', 'Find the {attribute} of plant pass {identity}.')})
DOMAINS['train']['arguments'].update({
    'camp_pitch': ('book_pitch', 'camper_ref', 'arrival_day', 'pitch_type', {'tent': 'PT-T', 'caravan': 'PT-C', 'cabin': 'PT-B'},
                   'vehicle_plate', 'Reserve a {choice} pitch for camper {identity} arriving {date}.'),
    'dental_visit': ('book_checkup', 'patient_ref', 'visit_day', 'checkup', {'cleaning': 'CK-C', 'xray': 'CK-X', 'whitening': 'CK-W'},
                     'insurer_code', 'Book a {choice} appointment for patient {identity} on {date}.'),
    'equipment_loan': ('lend_gear', 'member_ref', 'loan_date', 'gear', {'drill': 'GR-D', 'ladder': 'GR-L', 'saw': 'GR-S'},
                       'deposit_slip', 'Lend a {choice} to member {identity} on {date}.'),
    'garden_visit': ('schedule_garden_visit', 'client_ref', 'visit_slot', 'task', {'mowing': 'TS-M', 'weeding': 'TS-W', 'planting': 'TS-P'},
                     'gate_code', 'Client {identity} wants {choice} on {date}.')})
DOMAINS['dev']['stateful']['tram_depot'] = ('log_departure', 'departure_status', 'departure_id', 'tram_line')
DOMAINS['dev']['verification']['kiln_temp'] = ('kilntemp_read', 'kilntemp_confirm', 'firing_ref')
DOMAINS['dev']['workflow']['seed_bank'] = ('hold_vault', 'vault_hold_status', 'archive_seeds', 'archive_status', 'accession_id', 'vault')
DOMAINS['dev']['decision']['bike_dock'] = ('dock_lookup', 'dock_no', 'station', ('Plaza', 'Quay'), 'rental plan',
                                           'Report the {attribute} for dock {identity}.')
DOMAINS['dev']['arguments']['tailor_fitting'] = ('book_fitting', 'client_no', 'fitting_date', 'garment',
                                                 {'jacket': 'GM-J', 'trousers': 'GM-T', 'coat': 'GM-C'}, 'measure_card',
                                                 'Book a {choice} fitting for client {identity} on {date}.')

GOALS = deepcopy(v2.GOALS)
GOALS['train']['stateful'] += ['Make a record of {identity_key} {identity}: {value_key} {value}, idempotency key {key}. Afterwards confirm the stored state.']
GOALS['train']['verification'] += ['Please read {key} {identity} and give me the figure once it has been verified.']
GOALS['train']['workflow'] += ['For {key} {identity}: hold {value_key} {value} (idempotency key {idem}), carry out the second stage, and verify each stage.']
GOALS['dev']['verification'] += ['What does the verifier report for {key} {identity}?']
NOTES = deepcopy(v2.NOTES)
NOTES['train']['ambiguous'] += ['Entry {identity} appears for {scope} and for {other}. The request does not say which {scope_key}.']
NOTES['train']['provided'] += ['Reminder: {scope} {identity} shows {attribute} {truth} (the {other} entry {distractor} is a different record).']
NOTES['train']['lookup'] += ['The request is about {identity} in {scope}; the value of {attribute} is not given here.']
POLICIES = deepcopy(v2.POLICIES)

# Role-specific descriptions: several paraphrases per role, one fixed per family.
TOOL_DESCRIPTIONS = {
    'train': {
        'write': ['Submit the change.', 'Create or update the record.', 'Save the requested entry.', 'Apply the write.'],
        'status': ['Look up the current status.', 'Check whether the record is stored.', 'Read back what is saved.', 'Report the saved state.'],
        'read': ['Fetch the value.', 'Return the first reading.', 'Read the raw value.', 'Get the unverified value.'],
        'verify': ['Confirm the value.', 'Return the checked value from the verifier.', 'Double-check the reading.', 'Give the authoritative value.'],
        'lookup': ['Retrieve a single record.', 'Find one record by number and scope.', 'Look up the record.', 'Return the stored value for a record.'],
        'book': ['Send the request.', 'Place the booking or order.', 'Submit the request details.', 'Create the booking.'],
        'reserve': ['Place a hold on the resource.', 'Reserve the resource for the job.', 'Hold the resource first.', 'Secure the resource before anything else.'],
        'reserve_status': ['Check whether the hold exists.', 'Report if the resource is held.', 'Look up the hold.', 'Return the state of the reservation.'],
        'commit': ['Carry out the second stage; the hold must be confirmed first.', 'Perform the follow-up action on a confirmed hold.',
                   'Complete the job using the held resource.', 'Run the dependent action after the hold.'],
        'commit_status': ['Check whether the second stage completed.', 'Report if the follow-up action finished.',
                          'Look up the outcome of the second stage.', 'Return the completion state of the job.']},
    'dev': {
        'write': ['Perform the update.', 'Record the entry.'],
        'status': ['Report what is stored.', 'See whether the entry exists.'],
        'read': ['Get the reading.', 'Return the value as first read.'],
        'verify': ['Double-check the reading.', 'Return the verified figure.'],
        'lookup': ['Find one record.', 'Return a record by number and scope.'],
        'book': ['Place the booking.', 'Submit the order details.'],
        'reserve': ['Hold the resource.', 'Reserve the resource now.'],
        'reserve_status': ['See if the hold is in place.', 'Report the reservation state.'],
        'commit': ['Do the dependent step after the hold is confirmed.', 'Finish the job on the held resource.'],
        'commit_status': ['See if the dependent step finished.', 'Report whether the job completed.']}}
WORKFLOW_ROLES = ('reserve', 'reserve_status', 'commit', 'commit_status')

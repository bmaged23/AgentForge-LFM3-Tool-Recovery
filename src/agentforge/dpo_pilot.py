"""Stage a simulator-only DPO pilot from a provisional cross-stage manifest.

No public dataset rows are accepted.  This prepares data for compatibility
testing; it does not authorize training, promote source rights, or seal an
evaluation holdout.
"""
from copy import deepcopy
import hashlib
import json

from .simulator_dpo import build_simulator_dpo


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def stage_simulator_dpo_pilot(prototype, previews, cross_stage_manifest, split_proposal, assistant_review):
    """Return provisional train/dev records and a manifest; never export holdout text.

    Every preview is independently regenerated with fixture-oracle checks.  A
    complete cross-stage manifest and matching provisional unified assignments
    are required.  Isolation validation here is confined to simulator family,
    template and seed identities; broader source quality and semantics remain
    separate checks.
    """
    prototype, previews, cross_stage_manifest = list(prototype), list(previews), list(cross_stage_manifest)
    if not prototype:
        raise ValueError('empty simulator prototype')
    if (split_proposal.get('status') != 'provisional_unreviewed'
            or split_proposal.get('isolation_check', {}).get('status') != 'passed_provisional'):
        raise ValueError('missing passing provisional cross-stage isolation')
    if (type(split_proposal.get('cross_stage_semantic_flags')) is not int
            or split_proposal['cross_stage_semantic_flags'] != 0):
        raise ValueError('cross-stage semantic flags unresolved or unavailable')
    assignments = split_proposal.get('assignments')
    if not isinstance(assignments, dict):
        raise ValueError('missing cross-stage assignments')
    regenerated = build_simulator_dpo(prototype)
    expected = {r['candidate_id']:r for r in regenerated}
    provided = {r.get('candidate_id'):r for r in previews}
    if len(provided) != len(previews) or set(expected) != set(provided):
        raise ValueError('preview candidate IDs missing, extra or duplicated')
    preview_digest = hashlib.sha256(''.join(_canonical(row)+'\n' for row in previews).encode()).hexdigest()
    reviewed_ids = assistant_review.get('reviewed_simulator_ids') if isinstance(assistant_review,dict) else None
    if (not isinstance(assistant_review,dict) or assistant_review.get('method') != 'assistant_random_sample'
            or assistant_review.get('human_review_waived') is not True
            or assistant_review.get('population_sha256') != preview_digest
            or not isinstance(reviewed_ids,list) or not reviewed_ids
            or len(set(reviewed_ids)) != len(reviewed_ids) or not set(reviewed_ids).issubset(provided)
            or type(assistant_review.get('seed')) is not int):
        raise ValueError('missing or mismatched assistant sample review evidence')
    for candidate_id, record in provided.items():
        if _canonical(record) != _canonical(expected[candidate_id]):
            raise ValueError('preview differs from independently regenerated oracle result')
    manifest_by_id = {r.get('scenario_id'):r for r in cross_stage_manifest}
    scenario_ids = {r['scenario_id'] for r in prototype}
    if len(manifest_by_id) != len(cross_stage_manifest) or set(manifest_by_id) != scenario_ids:
        raise ValueError('cross-stage scenario IDs missing, extra or duplicated')
    staged = {'train':[], 'dev':[]}
    withheld = []
    labels = {kind:{} for kind in ('tool_family', 'template_id', 'seed')}
    for scenario_id in sorted(scenario_ids):
        row = manifest_by_id[scenario_id]
        dpo_id = 'simulator-dpo:'+scenario_id
        if (row.get('status') != 'quarantined_not_approved'
                or row.get('dpo_candidate_id') != dpo_id
                or row.get('sft_candidate_id') != 'sft-simulator:'+scenario_id
                or row.get('grpo_scenario_id') != scenario_id):
            raise ValueError('cross-stage identity or quarantine mismatch')
        split = row.get('proposed_split')
        if split not in {'train','dev','holdout'} or assignments.get('simulator:'+scenario_id) != split:
            raise ValueError('cross-stage split does not match unified proposal')
        candidate = provided[dpo_id]
        if candidate.get('source') != 'agentforge-simulator' or candidate.get('training_ready') is not False:
            raise ValueError('non-simulator or non-quarantined candidate')
        rewards = candidate.get('fixture_rewards')
        if (not isinstance(rewards,dict) or type(rewards.get('chosen')) is not int
                or type(rewards.get('rejected')) is not int
                or rewards['chosen'] != 1 or rewards['rejected'] != 0):
            raise ValueError('preference reward is not strict integer 1/0')
        for kind, values in labels.items():
            value = candidate.get(kind)
            if value is None or (value in values and values[value] != split):
                raise ValueError('simulator family, template or seed crosses split')
            values[value] = split
        if split == 'holdout':
            withheld.append(scenario_id)
            continue
        staged[split].append({'candidate_id':dpo_id, 'scenario_id':scenario_id,
            'source':'agentforge-simulator', 'split':split,
            'prompt':deepcopy(candidate['prompt']), 'chosen':deepcopy(candidate['chosen']),
            'rejected':deepcopy(candidate['rejected']), 'tools':deepcopy(candidate['tools']),
            'status':'limited_simulator_pilot_not_training_ready'})
    if not staged['train'] or not staged['dev']:
        raise ValueError('pilot needs nonempty train and dev splits')
    summary = {'status':'limited_simulator_pilot_not_training_ready', 'source':'agentforge-simulator',
        'train_count':len(staged['train']), 'dev_count':len(staged['dev']),
        'holdout_withheld_count':len(withheld),
        'withheld_scenario_ids_sha256':hashlib.sha256(_canonical(sorted(withheld)).encode()).hexdigest(),
        'split_jsonl_sha256':{split:hashlib.sha256(''.join(_canonical(row)+'\n' for row in rows).encode()).hexdigest()
                              for split,rows in staged.items()},
        'candidate_count':len(provided), 'fixture_checks':'passed_on_regeneration',
        'assistant_review':deepcopy(assistant_review), 'human_approval':False,
        'isolation_scope':'simulator family, template and seed; provisional cross-stage manifest',
        'remaining_gates':['trainer_tool_output_loss_mask_validation', 'trainer_compatibility',
            'family_and_semantic_review', 'fixture_diversity_and_model_quality_review'],
        'note':'Assistant random sample only; human review waived, not human approval. Scripted fixture data; no external ground truth. Full training and trainer loss-mask validation remain later gates.'}
    return staged, summary

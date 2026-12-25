"""Score a model on the frozen BFCL live guardrail set with the pinned official checker.

The caller must already have put the pinned BFCL source and its parser libraries
on ``sys.path``, registered a stand-in ``bfcl_eval.constants.model_config`` module
and extended the handler's category list.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import time


def score_model(frozen, cases, handler_class, registry, settings, out, seconds, log=print, clock=time.monotonic):
    """Generate and score ``cases``; return ``(summary, total)`` with a per-category table."""
    from bfcl_eval import _llm_response_generation as generator
    from bfcl_eval.eval_checker.eval_runner import evaluate_task
    from bfcl_eval.eval_checker.eval_runner_helper import load_file
    registry.MODEL_CONFIG_MAPPING['agentforge-lfm3'] = SimpleNamespace(
        model_name='agentforge-lfm3', model_handler=handler_class, is_fc_model=True, underscore_to_dot=False)
    out = Path(out)
    result_dir, score_dir = out / 'official_results', out / 'official_scores'
    result_dir.mkdir(parents=True)
    score_dir.mkdir()
    args = SimpleNamespace(temperature=settings['temperature'], num_threads=1, include_input_log=False,
                           exclude_state_log=False, result_dir=result_dir, run_ids=False)
    started, done = clock(), 0
    for offset in range(0, len(cases), 25):
        if clock() - started >= seconds:
            break
        batch = cases[offset:offset + 25]
        generator.generate_results(args, 'agentforge-lfm3', batch)
        done += len(batch)
    handler = handler_class('agentforge-lfm3', settings['temperature'], 'agentforge-lfm3', True)
    records = {category: [] for category in frozen['categories']}
    for category in frozen['categories']:
        files = list(result_dir.rglob(f'BFCL_v4_{category}_result.json'))
        if len(files) == 1:
            records[category] = load_file(files[0], sort_by_id=True)
    produced = [row for rows in records.values() for row in rows]
    errors = sum('traceback' in row for row in produced)
    summary = {'completed': len(produced), 'planned': len(cases), 'inference_errors': errors,
               'status': 'complete' if len(produced) == len(cases) and not errors else 'incomplete'}
    if summary['status'] != 'complete':
        return summary
    table, by_category = {}, {}
    for category in frozen['categories']:
        table = evaluate_task(category, result_dir, score_dir, records[category], 'agentforge-lfm3', handler, table,
                              allow_missing=True)
        scores = list(score_dir.rglob(f'BFCL_v4_{category}_score.json'))
        head = json.loads(scores[0].read_text().splitlines()[0])
        by_category[category] = {'correct': head['correct_count'], 'total': head['total_count']}
    summary['by_category'] = by_category
    summary['correct'] = sum(v['correct'] for v in by_category.values())
    return summary

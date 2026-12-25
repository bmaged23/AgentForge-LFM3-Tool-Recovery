"""Re-score a downloaded BFCL baseline with the pinned official checker.

Needs the pinned checkout and parser libraries under ``.cache``. It cannot
verify that the model generated the saved replies.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace

from freeze_m5_bfcl import ROOT, UPSTREAM, load_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='downloaded m5_bfcl directory')
    run = parser.parse_args().run
    frozen = load_verified()
    if subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'],
                               text=True).strip() != frozen['bfcl_revision']:
        raise ValueError('BFCL revision mismatch')
    summary = json.loads((run / 'summary.json').read_text())
    if summary['status'] != 'complete' or summary['protocol_sha256'] != frozen['integrity_binding']['protocol_sha256']:
        raise ValueError('run is incomplete or used a different protocol')
    base = UPSTREAM / 'berkeley-function-call-leaderboard'
    sys.path[:0] = [str(ROOT / '.cache/bfcl-deps'), str(base)]
    registry = types.ModuleType('bfcl_eval.constants.model_config')
    registry.MODEL_CONFIG_MAPPING = {'agentforge-lfm3': SimpleNamespace(underscore_to_dot=False)}
    sys.modules[registry.__name__] = registry
    from bfcl_eval.model_handler.base_handler import BaseHandler
    from bfcl_eval.eval_checker.eval_runner import evaluate_task
    from bfcl_eval.eval_checker.eval_runner_helper import load_file
    from agentforge.bfcl_official_handler import make_handler
    handler = make_handler(BaseHandler, None, None, None, {}, {'temperature': 0.1})(
        'agentforge-lfm3', 0.1, 'agentforge-lfm3', True)
    cap = frozen['protocol']['decoding']['max_new_tokens']
    seen, table, by_category, capped = set(), {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='agentforge-bfcl-audit-') as scratch:
        for category in frozen['categories']:
            files = list((run / 'official_results').rglob(f'BFCL_v4_{category}_result.json'))
            if len(files) != 1:
                raise ValueError('missing result file: ' + category)
            records = load_file(files[0], sort_by_id=True)
            for row in records:
                if row['id'] in seen or row.get('seed') != frozen['seeds'].get(row['id']) or 'traceback' in row:
                    raise ValueError('unexpected record: ' + row['id'])
                seen.add(row['id'])
            capped[category] = sum(row['output_token_count'] >= cap for row in records)
            table = evaluate_task(category, run / 'official_results', Path(scratch), records,
                                  'agentforge-lfm3', handler, table, allow_missing=True)
            score = next(Path(scratch).rglob(f'BFCL_v4_{category}_score.json'))
            head = json.loads(score.read_text().splitlines()[0])
            by_category[category] = {'correct': head['correct_count'], 'total': head['total_count']}
    if seen != set(frozen['case_ids']) or by_category != summary['by_category']:
        raise ValueError('coverage or scores differ from the run')
    print(json.dumps({'status': 'official_scoring_replayed', 'cases': len(seen), 'by_category': by_category,
                      'correct': sum(v['correct'] for v in by_category.values()),
                      'replies_at_token_cap': capped, 'limitations': frozen['limitations']}, indent=2))


if __name__ == '__main__':
    main()

"""CPU replay of the private M8 matched evaluation. Bundle is injected by packaging."""
import base64, io, json, os, subprocess, sys, tarfile, threading, time, traceback
from pathlib import Path

out = Path('/kaggle/working')
start = time.monotonic()
phase = 'verify'
stop = threading.Event()


def log(event, **values):
    row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run='m8-pairs',
               elapsed=round(time.monotonic()-start, 2), stage=phase, event=event, **values)
    line = json.dumps(row)
    print(line, flush=True)
    for name in ['progress.log', 'metrics.jsonl']:
        with (out / name).open('a') as f:
            print(line, file=f, flush=True)


def heartbeat():
    while not stop.wait(30):
        log('heartbeat')


threading.Thread(target=heartbeat,daemon=True).start()
try:
    log('start',python=sys.version,device='cpu',expected=132)
    arms={}
    for path in Path('/kaggle/input').rglob('m6d_probe/paired.json'):
        summary=json.loads(path.read_text())
        arm='grpo' if 'grpo' in summary['timeout_before'] else 'dpo'
        assert arm not in arms
        for gpu,name in [('gpu0','sft'),('gpu1',arm)]:
            data=list(map(json.loads,(path.parent/gpu/'results.jsonl').read_text().splitlines()))
            rows={r['id']:r for r in data}
            assert len(rows)==len(data)==132
            if name in arms: assert arms[name]==rows
            arms[name]=rows
            log('loaded',name=name,cases=len(rows),passed=sum(r['ok'] for r in data))
    s,d,g=[arms[k] for k in ('sft','dpo','grpo')]
    assert s.keys()==d.keys()==g.keys()
    assert all(s[k][f]==d[k][f]==g[k][f] for k in s for f in ('group','style','order','family','seed'))
    report={}
    for group in sorted({v['group'] for v in s.values()}):
        ids=[k for k in s if s[k]['group']==group]
        report[group]=dict(n=len(ids),passed=[sum(a[k]['ok'] for k in ids) for a in (s,d,g)],
            fixed=sum(g[k]['ok'] and not d[k]['ok'] for k in ids),
            lost=sum(d[k]['ok'] and not g[k]['ok'] for k in ids),
            duplicate=sum(g[k]['duplicate_commit'] for k in ids))
    (out/'transfer.json').write_text(json.dumps(report,indent=2))
    log('complete',artifacts='transfer.json',cases=132)
except Exception as exc:
    log('failed',error=type(exc).__name__,lines=[x.lineno for x in traceback.extract_tb(exc.__traceback__)])
    raise SystemExit(1)
finally:
    stop.set()

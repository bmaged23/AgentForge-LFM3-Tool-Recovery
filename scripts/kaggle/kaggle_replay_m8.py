"""CPU replay of the private M8 matched evaluation. Bundle is injected by packaging."""
import base64, io, json, os, subprocess, sys, tarfile, threading, time, traceback
from pathlib import Path

out = Path('/kaggle/working')
start = time.monotonic()
phase = 'unpack'
stop = threading.Event()


def log(event, **values):
    row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run='m8-replay',
               elapsed=round(time.monotonic()-start, 2), stage=phase, event=event, **values)
    line = json.dumps(row)
    print(line, flush=True)
    for name in ['progress.log', 'metrics.jsonl']:
        with (out / name).open('a') as f:
            print(line, file=f, flush=True)


def heartbeat():
    while not stop.wait(30):
        log('heartbeat')


def call(args):
    log('starting', program=args[0], task=args[1])
    p = subprocess.run(args, capture_output=True, text=True, timeout=600)
    log('exit', code=p.returncode)
    if p.returncode:
        log('failure', exception=p.stderr.splitlines()[-1].split(':')[0][:60] if p.stderr else 'unknown')
        raise RuntimeError('subprocess failed')
    return p.stdout


threading.Thread(target=heartbeat, daemon=True).start()
try:
    log('start')
    os.chdir('/tmp')
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall(filter='data')
    Path("data/final-selection-arguments-v2").chmod(0o700)
    Path("data/final-selection-arguments-v2/private-selection.jsonl").chmod(0o600)
    audit_dir = Path("/tmp/scripts/evaluation")
    if not audit_dir.is_dir():
        audit_dir = Path("/tmp/scripts")
    sys.path.insert(0, str(audit_dir))
    os.environ['PYTHONPATH'] = '/tmp/src'
    reports = {json.loads(p.read_text())['adapter']: p for p in Path('/kaggle/input').rglob('compare_report.json')}
    report = reports['3001d9db3925677126a6b1f765326c2d23dcafa87d0cba008620f467effdc096']
    sft = reports['d3f2248d791a739de3e37396225f74c12fe5e58dfc71b1d3f28c2fd148ed45ff'].parent
    source = report.parent
    previous = reports['31c273fad0934f73e594ff7ae171383cc0746c60cc7ef5fcced9d87abf109d92'].parent
    expected = json.loads(report.read_text())
    assert expected['status'] == 'completed' and expected['adapter'] == json.loads(
        Path('results/m8-dpo/export.json').read_text())['files']['adapter_model.safetensors']
    total = 0
    for phase in ('recovery','arguments_v2'):
        args = [sys.executable,str(audit_dir / 'audit_m5_baseline.py'),str(source/phase)]
        if phase == 'arguments_v2':
            args.append('--arguments-v2')
        result = json.loads(call(args))
        assert result['model_fingerprint'] == 'adapter:'+expected['adapter'][:16]
        total += sum(v['strict_passed'] for k,v in result['by_pool'].items() if phase!='recovery' or k!='arguments')
        (out/f'audit_{phase}.json').write_text(json.dumps(result, indent=2))
        log('verified', cases=result['trajectories'], matched_correct=total)
    assert total == expected['recovery']
    from m6_workflow_patterns import patterns
    (out / "patterns.json").write_text(json.dumps(patterns(source), indent=2))
    phase = 'official checker'
    call([sys.executable,'-m','pip','install','-q','--target','.cache/bfcl-deps','tree-sitter==0.21.3',
          'tree-sitter-java==0.21.0','tree-sitter-javascript==0.21.4'])
    frozen = json.loads(Path('configs/m5_bfcl_frozen.json').read_text())
    repo = '.cache/gorilla-pinned'
    call(['git','clone','--quiet','--filter=blob:none','https://github.com/ShishirPatil/gorilla.git',repo])
    call(['git','-C',repo,'checkout','--quiet','--detach',frozen['bfcl_revision']])
    phase = 'bfcl'
    raw = call([sys.executable,str(audit_dir / 'audit_m5_bfcl.py'),str(source/'bfcl')])
    result = json.JSONDecoder().raw_decode(raw[raw.rindex('{\n  "status":'):])[0]
    assert result['correct'] == expected['bfcl']
    (out/'audit_bfcl.json').write_text(json.dumps(result,indent=2))
    phase = 'paired comparison'
    sys.path.insert(0,'/tmp/src')
    from m8_decision_audit import audit
    (out/'decision.json').write_text(json.dumps(audit([sft,previous,source]),indent=2))
    def outcomes(folder):
        scores = {}
        for name in ('recovery','arguments_v2'):
            for line in (folder/name/'run/rows.jsonl').read_text().splitlines():
                row = json.loads(line)
                if name == 'recovery' and row['kind']=='arguments':
                    continue
                scores[(row['kind'],row['id'],row['seed'])] = bool(row['result']['success'])
        assert len(scores)==480
        failed = set()
        for cat in frozen['categories']:
            score, = (folder/'bfcl/official_scores').rglob(f'BFCL_v4_{cat}_score.json')
            lines = [json.loads(l) for l in score.read_text().splitlines() if l.strip()]
            assert len(lines)-1 == lines[0]['total_count']-lines[0]['correct_count']
            failed.update(x['id'] for x in lines[1:])
        assert failed.issubset(set(frozen['case_ids']))
        for key in frozen['case_ids']:
            scores[('bfcl',key,frozen['seeds'][key])] = key not in failed
        assert len(scores)==980
        return scores
    a,b = outcomes(previous),outcomes(source)
    assert a.keys()==b.keys()
    paired = {}
    for kind in sorted({k[0] for k in a}):
        keys = [k for k in a if k[0]==kind]
        paired[kind] = dict(total=len(keys),dpo=sum(a[k] for k in keys), grpo=sum(b[k] for k in keys),
                            fixed=sum(not a[k] and b[k] for k in keys),broken=sum(a[k] and not b[k] for k in keys))
    (out/'paired.json').write_text(json.dumps(paired,indent=2))
    log('complete', cases=result['cases'], correct=result['correct'], artifacts=str(out))
except Exception as exc:
    log('failed', error=type(exc).__name__, lines=[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
finally:
    stop.set()


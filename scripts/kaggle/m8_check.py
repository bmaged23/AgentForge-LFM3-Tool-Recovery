"""Kaggle M8 GRPO pilot. Bundle supplied by the private package script."""
import base64, hashlib, io, json, os, subprocess, sys, tarfile, threading, time, tomllib, traceback
from pathlib import Path

role = os.environ.get('AF_ROLE', 'supervisor')
root = Path('/kaggle/working/m8')
folder = root / role
folder.mkdir(parents=True, exist_ok=True)
code = Path('/tmp/m8code')
run_id = os.environ.get('AF_ID', time.strftime('m8-%Y%m%dT%H%M%SZ', time.gmtime()))
start = since = last = time.monotonic()
phase = 'setup'
stop = threading.Event()
lock = threading.Lock()


def log(event, **details):
    global last
    with lock:
        now = time.monotonic()
        row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run=run_id,
                   worker=role, phase=phase, elapsed_s=round(now-start,2),
                   stage_s=round(now-since,2), since_progress_s=round(now-last,2),
                   event=event, details=details)
        if event != 'heartbeat':
            last = now
        cuda = sys.modules.get('torch')
        if cuda and cuda.cuda.is_initialized() and role != 'supervisor':
            row['gpu_memory_mib'] = round(cuda.cuda.memory_allocated()/2**20)
        n = details.get('index',0)
        if n and details.get('total'):
            row.update(cases_per_min=round(60*n/(now-since),2),eta_s=round((details['total']-n)*(now-since)/n))
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        for file in (folder/'metrics.jsonl',root/'progress.log'):
            with file.open('a') as f:
                print(line,file=f,flush=True)


def stage(name):
    global phase, since
    log('stage end')
    phase, since = name, time.monotonic()
    log('stage start')


def heartbeat():
    while not stop.wait(30):
        log('heartbeat')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (folder/name).write_text(json.dumps(value,indent=2,allow_nan=False))



def check():
    stage('unpack')
    code.mkdir()
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall(code,filter='data')
    sys.path[:0] = [str(code/'scripts/training'),str(code/'scripts/evaluation'),str(code/'scripts'),str(code/'src')]
    from m8_rollout import self_test, records, wf
    from m8_dev import cases
    from collections import Counter
    from types import SimpleNamespace
    import train_grpo as engine
    import torch
    stage('simulator')
    self_test()
    pool = records()
    shared = Counter(json.dumps([wf.model_input(r['case']),r['order']],sort_keys=True) for r in pool)
    assert len(shared)==20 and set(shared.values())=={5}
    assert len(cases())==24
    log('fixtures passed', records=len(pool), unique_public_prompts=len(shared))
    stage('toy optimizer')
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(8,8)
        def get_input_embeddings(self):
            return self.table
        def forward(self,input_ids,use_cache=False):
            return SimpleNamespace(logits=self.table(input_ids))
    model = Tiny()
    cfg = tomllib.loads((code/'configs/m8_grpo.toml').read_text())
    def fake(value):
        return dict(reward=value,valid=True,turns=[([0,1],[2+value,4])])
    engine.rollout = lambda *a:fake(0)
    flat = engine.train(model,None,pool,folder,log,cfg)
    assert flat['optimizer_steps']==0 and flat['groups']==12
    before = model.table.weight.detach().clone()
    rewards = iter([0,1,1,0])
    engine.rollout = lambda *a:fake(next(rewards))
    mixed = engine.train(model,None,pool,folder,log,dict(cfg,max_steps=1))
    assert mixed['optimizer_steps']==1 and not torch.equal(before,model.table.weight)
    assert torch.equal(before[0],model.table.weight[0])
    save('check.json',dict(status='passed',fixture_records=100,flat_stop=flat['stop_reason'],mixed=mixed))
    log('complete',artifacts=str(folder))

threading.Thread(target=heartbeat,daemon=True).start()
try:
    check()
except Exception as error:
    log('failed',error=type(error).__name__,frames=[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(error.__traceback__)])
    raise
finally:
    stop.set()

"""Kaggle M7 pilot. Bundle supplied by the private package script."""
import base64, hashlib, io, json, os, subprocess, sys, tarfile, threading, time, tomllib, traceback
from pathlib import Path

role = os.environ.get('AF_ROLE', 'supervisor')
root = Path('/kaggle/working/m7')
folder = root / role
folder.mkdir(parents=True, exist_ok=True)
code = Path('/tmp/m7code')
run_id = os.environ.get('AF_ID', time.strftime('m7-%Y%m%dT%H%M%SZ', time.gmtime()))
start = since = last = time.monotonic()
phase = 'setup'
stop = threading.Event()
lock = threading.Lock()
rates = {}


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
        done = details.get("completed", details.get("index",0))
        if done and details.get("total"):
            key = (phase,event,details.get("split"))
            elapsed = now-rates.setdefault(key,now)
            if elapsed > 0 and done > rates.setdefault((key,0),done):
                speed = (done-rates[(key,0)])/elapsed
                row.update(units_s=round(speed,3), eta_s=round((details["total"]-done)/speed))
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


def execute():
    import torch, transformers, peft
    from agentforge.hf_backend import builtin_config, check_partial_rotation
    from m7_token_audit import encode_pair
    from train_dpo import train
    from m7_dev import evaluate
    cfg = tomllib.loads((code/'configs/m7_dpo.toml').read_text())
    base = tomllib.loads((code/'configs/m6_sft_v3.toml').read_text())['model']
    approval = json.loads((code/'results/m7-data/approval.json').read_text())
    if not approval['approved_by'] or approval['step'] != 600:
        raise ValueError('missing approval')
    stage('verify inputs')
    adapter, = Path('/kaggle/input').rglob('selected_adapter')
    for name in ['adapter_model.safetensors','adapter_config.json']:
        if sha(adapter/name) != approval['adapter'][name]:
            raise ValueError('adapter mismatch')
    log('verified reference', adapter=approval['adapter']['adapter_model.safetensors'],
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, peft=peft.__version__,
        transformers=transformers.__version__, config=cfg, base=base)
    kwargs = dict(revision=base['revision'], trust_remote_code=False)
    tok = transformers.AutoTokenizer.from_pretrained(base['id'], **kwargs)
    if role == 'policy':
        stage('validate preference tokens')
        splits = {}
        seen = set()
        for split, count in [('train',210),('dev',78)]:
            path = code/'data/m7'/f'{split}.jsonl'
            if sha(path) != approval[split]:
                raise ValueError('unapproved split')
            pairs = []
            for line in path.read_text().splitlines():
                row = json.loads(line)
                pair, prefix = encode_pair(row,tok,cfg['max_length'])
                if prefix in seen or row['split'] != split or row['fixture_rewards'] != {'chosen':1,'rejected':0}:
                    raise ValueError('bad preference')
                seen.add(prefix)
                pairs.append((pair['chosen'],pair['rejected']))
            if len(pairs) != count:
                raise ValueError('wrong size')
            splits[split] = pairs
            log('verified', split=split, count=count, digest=approval[split])
    stage('load FP16 model')
    config = builtin_config(transformers.AutoConfig.from_pretrained(base['id'],**kwargs))
    net = transformers.AutoModelForCausalLM.from_pretrained(base['id'], config=config, **kwargs,
              dtype=torch.float16, device_map={'':0})
    check_partial_rotation(net)
    model = peft.PeftModel.from_pretrained(net,str(adapter),is_trainable=role=='policy').eval()
    if role == 'policy':
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        if not params or any('.lora_' not in n for n,p in params):
            raise ValueError('trainable scope')
        for n,p in params:
            p.data = p.data.float()
        log('LoRA only', parameters=sum(p.numel() for n,p in params))
        model.config.use_cache = False
        stage('reference cache, smoke and DPO')
        summary = train(model,splits['train'],splits['dev'],folder,log,cfg)
        save('training.json',summary)
        stage('export and verify')
        model.eval()
        model.config.use_cache = True
        dest = folder/'final_adapter'
        model.save_pretrained(dest)
        ids = torch.tensor([splits['dev'][0][0]['input_ids']],device='cuda')
        def probe(m):
            with torch.inference_mode():
                return m(input_ids=ids,use_cache=False).logits[0,-1].float().cpu()
        before = probe(model)
        net = model.unload()
        model = peft.PeftModel.from_pretrained(net,str(dest)).eval()
        delta = (before-probe(model)).abs().max().item()
        if not delta <= 0.001:
            raise ValueError('reload mismatch')
        files = {f.name:sha(f) for f in dest.iterdir() if f.is_file()}
        if files['adapter_model.safetensors'] == approval['adapter']['adapter_model.safetensors']:
            raise ValueError('unchanged export')
        save('export.json',dict(files=files,reload_max_error=delta))
        log('reload verified', max_delta=delta)
    stage('matched workflow development')
    result = evaluate(model,tok,log)
    save('workflow.json',result)
    log('worker success', artifacts=str(folder))


def supervise():
    code.mkdir()
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))).extractall(code,filter='data')
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'],text=True).splitlines()
    log('devices', devices=devices)
    if len(devices)!=2 or not all('T4' in d for d in devices):
        raise RuntimeError('requires two T4s')
    stage('install')
    for args in [['install','-q','transformers==5.24.0','peft==0.21.2','accelerate==1.15.0'],
                 ['uninstall','-q','-y','torchao']]:
        p = subprocess.run([sys.executable,'-m','pip',*args],capture_output=True,timeout=900)
        log('dependencies', args=args, exit_code=p.returncode, warnings=p.stderr.lower().count(b'warning'))
        p.check_returncode()
    stage('parallel workers')
    procs = {}
    for gpu, name in enumerate(['policy','reference']):
        env = dict(os.environ,AF_ROLE=name,AF_ID=run_id,CUDA_VISIBLE_DEVICES=str(gpu),
                   PYTHONPATH=f'{code}/src:{code}/scripts/training:{code}/scripts/data:{code}/scripts/evaluation:{code}/scripts',TOKENIZERS_PARALLELISM='false',
                   HF_HUB_DISABLE_PROGRESS_BARS='1')
        procs[name] = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],env=env)
        log('worker started', gpu=gpu, name=name)
    exits = {name:p.wait() for name,p in procs.items()}
    report = dict(exits=exits,status='partial',parent_step=600)
    log('worker exits', exits=exits)
    if not any(exits.values()):
        for name in procs:
            report[name] = json.loads((root/name/'workflow.json').read_text())
        report['status'] = 'complete'
    (root/'report.json').write_text(json.dumps(report,indent=2))
    log('finished', status=report['status'], artifacts=str(root))


threading.Thread(target=heartbeat,daemon=True).start()
try:
    log('start')
    supervise() if role=='supervisor' else execute()
except Exception as exc:
    log('failure',error=type(exc).__name__,frames=[(Path(f.filename).name,f.lineno,f.name)
        for f in traceback.extract_tb(exc.__traceback__)], reason=str(exc)[:160] if isinstance(exc,(ValueError,RuntimeError,ImportError)) else '')
    raise SystemExit(1) from None
finally:
    stop.set()

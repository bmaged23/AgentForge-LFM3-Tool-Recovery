"""Kaggle M8 GRPO pilot. Bundle supplied by the private package script."""
import base64, hashlib, io, json, os, subprocess, sys, tarfile, threading, time, tomllib, traceback
from pathlib import Path

role = os.environ.get('AF_ROLE', 'supervisor')
root = Path('/kaggle/working/m8')
folder = root / role
folder.mkdir(parents=True, exist_ok=True)
code = Path('/tmp/m8code')
run_label = 'm8-dpo' if globals().get('DPO_PARENT', False) else 'm8'
run_id = os.environ.get('AF_ID', time.strftime(run_label+'-%Y%m%dT%H%M%SZ', time.gmtime()))
start = since = last = time.monotonic()
phase = 'setup'
last_event, last_unit = 'start', {}
stop = threading.Event()
lock = threading.Lock()


def log(event, **details):
    global last, last_event, last_unit
    with lock:
        now = time.monotonic()
        row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run=run_id,
                   worker=role, phase=phase, elapsed_s=round(now-start,2),
                   stage_s=round(now-since,2), since_progress_s=round(now-last,2),
                   event=event, details=details)
        if event == 'heartbeat':
            row.update(last_event=last_event, last_unit=last_unit)
        else:
            last = now
            last_event = event
            last_unit = {key: details[key] for key in ('step', 'group', 'completed', 'index')
                         if key in details}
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


def execute():
    import torch, transformers, peft
    from agentforge.hf_backend import builtin_config, check_partial_rotation
    from m8_rollout import records, self_test
    from train_grpo import train
    from m8_dev import evaluate
    cfg = tomllib.loads((code/'configs/m8_grpo.toml').read_text())
    base = tomllib.loads((code/'configs/m6_sft_v3.toml').read_text())['model']
    parent = json.loads((code/'results/m6-v3/v3_report.json').read_text())
    if parent['selected_step'] != 600 or not parent['selection_requirements_met']:
        raise ValueError('unexpected parent')
    stage('verify inputs')
    if run_label == 'm8-dpo':
        export = json.loads((code/'results/m7-pilot/export.json').read_text())
        comparison = json.loads((code/'results/m7-full/compare_report.json').read_text())
        if (comparison['status'] != 'completed' or comparison['method'] != 'DPO'
                or comparison['parent_step'] != parent['selected_step']
                or comparison['adapter'] != export['files']['adapter_model.safetensors']
                or not 0 <= export['reload_max_error'] <= 0.001):
            raise ValueError('unexpected M7 DPO export provenance')
        approval = {'adapter': export['files']}
        adapter, = Path('/kaggle/input').rglob('m7/policy/final_adapter')
    else:
        approval = {'adapter': parent['adapter']['files']}
        adapter, = Path('/kaggle/input').rglob('selected_adapter')
    for name in ['adapter_model.safetensors','adapter_config.json']:
        if sha(adapter/name) != approval['adapter'][name]:
            raise ValueError('adapter mismatch')
    log('verified reference', parent=run_label, adapter=approval['adapter']['adapter_model.safetensors'],
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, peft=peft.__version__,
        transformers=transformers.__version__, config=cfg, base=base)
    kwargs = dict(revision=base['revision'], trust_remote_code=False)
    tok = transformers.AutoTokenizer.from_pretrained(base['id'], **kwargs)
    stage('simulator checks')
    checks = self_test()
    pool = list(records())
    if len(pool) != 100:
        raise ValueError('invalid scenario pool')
    log('fixtures verified', n=len(pool), checks=checks)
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
        stage('online GRPO')
        summary = train(model,tok,pool,folder,log,cfg)
        save('training.json',summary)
        if not summary.get('optimizer_steps',0):
            log('no optimizer steps', stop_reason=summary['stop_reason'])
            return
        stage('export and verify')
        model.eval()
        model.config.use_cache = True
        dest = folder/'final_adapter'
        model.save_pretrained(dest)
        ids = tok('Confirm the final state.',return_tensors='pt').input_ids.to('cuda')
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
    log('stage end')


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
    if run_label == 'm8-dpo':
        export = json.loads((code/'results/m7-pilot/export.json').read_text())
        report.update(initialization='M7 DPO', parent_adapter=export['files']['adapter_model.safetensors'])
        training = root/'policy/training.json'
        if training.is_file():
            metrics = json.loads(training.read_text())
            report.update(optimizer_steps=metrics['optimizer_steps'],
                          informative_groups=metrics['groups']-metrics['flat_groups'])
    log('worker exits', exits=exits)
    if not any(exits.values()) and (root/'policy/workflow.json').is_file():
        for name in procs:
            report[name] = json.loads((root/name/'workflow.json').read_text())
        report['status'] = 'complete'
    (root/'report.json').write_text(json.dumps(report,indent=2))
    log('stage end')
    log('finished', status=report['status'], artifacts=str(root))


threading.Thread(target=heartbeat,daemon=True).start()
try:
    log('start')
    supervise() if role=='supervisor' else execute()
except Exception as exc:
    log('failure',error=type(exc).__name__,frames=[(Path(f.filename).name,f.lineno,f.name)
        for f in traceback.extract_tb(exc.__traceback__)], artifacts=str(root))
    raise SystemExit(1) from None
finally:
    stop.set()

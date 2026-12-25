"""Capture and compare runtime metadata for matched evaluations.

A metadata match is necessary but not sufficient for bitwise reproducibility;
model weights, adapter integrity and actual decoding behavior require checks.
"""
import importlib.metadata
import platform
import subprocess

FIELDS=('python','torch','transformers','tokenizers','peft','cuda_runtime','gpu_name','driver_version')


def capture_runtime():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    packages={}
    for name in ('torch','transformers','tokenizers','peft'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]='not-installed'
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader,nounits','-i','0'],text=True,timeout=10).strip()
    return {'python':platform.python_version(),**packages,'cuda_runtime':str(torch.version.cuda or 'unknown'),
            'gpu_name':torch.cuda.get_device_name(0),'driver_version':driver}


def verify_runtime_compatibility(baseline,trained):
    """Require the same explicit runtime fields for both evaluation arms."""
    for runtime in (baseline,trained):
        if not isinstance(runtime,dict):raise ValueError('runtime metadata missing')
        for field in FIELDS:
            if not isinstance(runtime.get(field),str) or not runtime[field].strip() or runtime[field] in ('unknown','not-installed'):
                raise ValueError('missing runtime field: '+field)
    differences=[field for field in FIELDS if baseline[field]!=trained[field]]
    if differences:raise ValueError('runtime mismatch: '+', '.join(differences))
    return True

"""Local training checkpoints: write aside, hash, verify, then retire old ones.

This covers the local step of the blueprint's rotation. It does not upload a
copy anywhere, so losing the disk or session loses the checkpoints.
"""
import json
import os
from pathlib import Path
import re
import shutil

from .checkpointing import ensure_headroom, sha256

NAME = re.compile(r'step-(\d{8})')
MANIFEST = 'manifest.json'


def verify(path, compatibility):
    """Return the manifest if every file matches and the run is compatible."""
    path = Path(path)
    manifest = json.loads((path / MANIFEST).read_text())
    if manifest.get('compatibility') != compatibility:
        raise ValueError('checkpoint belongs to a different config, data or model')
    found = {p.name for p in path.iterdir() if p.name != MANIFEST}
    if found != set(manifest['files']) or not found:
        raise ValueError('checkpoint files differ from the manifest')
    for name, digest in manifest['files'].items():
        if sha256(path / name) != digest:
            raise ValueError('checksum mismatch: ' + name)
    return manifest


def _steps(root):
    return sorted((int(m.group(1)), p) for p in Path(root).glob('step-*')
                  if (m := NAME.fullmatch(p.name)) and p.is_dir())


def save(root, step, compatibility, write, restore_check, keep=2, headroom_bytes=0):
    """Save one checkpoint; older ones are removed only after it passes checks.

    ``write(directory)`` creates the files and ``restore_check(directory)`` must
    load them and raise if they cannot resume training.
    """
    if keep < 2:
        raise ValueError('keep at least two checkpoints')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ensure_headroom(root, headroom_bytes)
    final = root / f'step-{step:08d}'
    if final.exists():
        raise FileExistsError(final)
    partial = root / (final.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    write(partial)
    files = {}
    for path in sorted(partial.iterdir()):
        with open(path, 'rb') as stream:
            os.fsync(stream.fileno())
        files[path.name] = sha256(path)
    (partial / MANIFEST).write_text(json.dumps(
        {'step': step, 'compatibility': compatibility, 'files': files}, indent=2) + '\n')
    verify(partial, compatibility)
    restore_check(partial)
    os.rename(partial, final)
    verify(final, compatibility)
    valid = []
    for _, path in _steps(root):
        try:
            verify(path, compatibility)
            valid.append(path)
        except (OSError, ValueError, KeyError):
            continue  # kept for inspection; never counted as a good copy
    for path in valid[:-keep]:
        shutil.rmtree(path)
    return final


def latest(root, compatibility, log=lambda message: None):
    """Return the newest checkpoint that verifies, or ``None`` if there is none.

    Fails if checkpoints exist but none is usable, so a damaged or mismatched
    run is never silently restarted from zero.
    """
    found = _steps(root) if Path(root).exists() else []
    for _, path in reversed(found):
        try:
            verify(path, compatibility)
            return path
        except (OSError, ValueError, KeyError) as error:
            log(f'skipping checkpoint {path.name}: {error}')
    if found:
        raise RuntimeError('checkpoints exist but none can be resumed')
    return None

"""M2 checkpoint primitives with conservative, opt-in checkpoint rotation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from typing import Callable

CHUNK = 1024 * 1024
MANIFEST = 'manifest.json'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and all(part not in ('', '.', '..') for part in p.parts) and '\\' not in name


def ensure_headroom(directory: Path, required_bytes: int, reserve_bytes: int = 512 * CHUNK) -> dict:
    """Check free space without removing files; reject before starting a copy."""
    if required_bytes < 0 or reserve_bytes < 0:
        raise ValueError('space requirements cannot be negative')
    free = shutil.disk_usage(directory).free
    result = {'free_bytes': free, 'required_bytes': required_bytes, 'reserve_bytes': reserve_bytes}
    if free < required_bytes + reserve_bytes:
        raise OSError('insufficient checkpoint disk headroom')
    return result


def package(source: Path, destination: Path, *, step: int, stage: str, metadata: dict, required: list[str], disk_manager=None) -> dict:
    """Build a self-describing archive; the caller owns checkpoint serialization."""
    source, destination = Path(source), Path(destination)
    if step < 0 or not stage or not isinstance(metadata, dict) or not required:
        raise ValueError('stage, nonnegative step, metadata and required paths are mandatory')
    if not source.is_dir() or source.is_symlink():
        raise ValueError('source must be a regular directory')
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError('archive must be outside source')
    files = {}
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('symlinks are not permitted')
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError('only regular files are permitted')
        name = path.relative_to(source).as_posix()
        if not _safe(name) or name == MANIFEST:
            raise ValueError('invalid or reserved file name')
        files[name] = {'size': path.stat().st_size, 'sha256': sha256(path)}
    if not files or any(not _safe(x) or x not in files for x in required):
        raise ValueError('required checkpoint files are missing')
    manifest = {'format': 1, 'stage': stage, 'step': step, 'metadata': metadata,
                'required': required, 'files': files}
    destination.parent.mkdir(parents=True, exist_ok=True)
    required_space = sum(entry['size'] for entry in files.values()) + CHUNK
    ensure_headroom(destination.parent, required_space)
    if disk_manager is not None:
        if not destination.resolve().is_relative_to((disk_manager.root / 'checkpoint').resolve()):
            raise ValueError('archive must be in the managed checkpoint area')
        disk_manager.require_space('checkpoint', required_space)
    with destination.open('xb') as raw:
        with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name in files:
                archive.write(source / name, name)
            archive.writestr(MANIFEST, json.dumps(manifest, sort_keys=True, separators=(',', ':')))
        raw.flush()
        os.fsync(raw.fileno())
    verify(destination)
    return manifest


def verify(archive_path: Path) -> dict:
    """Check every file and reject duplicate, unexpected, and unsafe members."""
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(not _safe(n) for n in names) or names.count(MANIFEST) != 1:
            raise ValueError('unsafe or duplicate archive members')
        manifest = json.loads(archive.read(MANIFEST))
        if manifest.get('format') != 1 or not isinstance(manifest.get('files'), dict):
            raise ValueError('unsupported manifest')
        files = manifest['files']
        if set(names) != set(files) | {MANIFEST} or not files:
            raise ValueError('archive contents differ from manifest')
        if any(name not in files for name in manifest.get('required', [])):
            raise ValueError('required file missing')
        for name, expected in files.items():
            digest, size = hashlib.sha256(), 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(CHUNK), b''):
                    digest.update(block)
                    size += len(block)
            if size != expected['size'] or digest.hexdigest() != expected['sha256']:
                raise ValueError(f'checksum or size mismatch: {name}')
        return manifest


def extract_verified(archive: Path, target: Path) -> dict:
    manifest = verify(archive)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name in manifest['files']:
            path = target.joinpath(*PurePosixPath(name).parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    return manifest


class GoogleDrive:
    """Drive v3 REST backend. Token is supplied at runtime, never persisted here.

    This first version uses one immutable Drive file per checkpoint and commit;
    rotation is opt-in and moves verified old generations to Drive Trash.
    """
    def __init__(self, folder_id: str, token: str):
        if not folder_id or not token:
            raise ValueError('Drive folder ID and OAuth access token are required')
        self.folder_id, self.token = folder_id, token

    def _request(self, url: str, *, method='GET', data=None, headers=None):
        hdr = {'Authorization': 'Bearer ' + self.token}
        hdr.update(headers or {})
        return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdr, method=method), timeout=120)

    def upload(self, path: Path, name: str, properties: dict) -> str:
        """Resumable upload in 8 MiB chunks; incomplete uploads are never committed."""
        path = Path(path)
        metadata = json.dumps({'name': name, 'parents': [self.folder_id], 'appProperties': properties}).encode()
        url = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id'
        with self._request(url, method='POST', data=metadata, headers={
                'Content-Type': 'application/json; charset=UTF-8',
                'X-Upload-Content-Type': 'application/octet-stream',
                'X-Upload-Content-Length': str(path.stat().st_size)}) as response:
            session = response.headers['Location']
        total = path.stat().st_size
        if not total:
            raise ValueError('empty upload')
        with path.open('rb') as stream:
            offset = 0
            while offset < total:
                block = stream.read(8 * CHUNK)
                end = offset + len(block) - 1
                try:
                    with self._request(session, method='PUT', data=block, headers={
                        'Content-Length': str(len(block)), 'Content-Type': 'application/octet-stream',
                        'Content-Range': f'bytes {offset}-{end}/{total}'}) as response:
                        payload = response.read()
                        if end != total - 1:
                            raise RuntimeError('unexpected early upload completion')
                        return json.loads(payload)['id']
                except urllib.error.HTTPError as exc:
                    if exc.code != 308:
                        raise
                    acknowledged = exc.headers.get('Range', '')
                    if acknowledged != f'bytes=0-{end}':
                        raise RuntimeError('upload acknowledgement mismatch') from exc
                offset = end + 1
        raise RuntimeError('Drive did not complete upload')

    @classmethod
    def app_folder(cls, token: str, name: str = 'AgentForge-Kaggle-Checkpoints'):
        """Find or create one app-accessible private folder in My Drive."""
        if not token or not name or any(ch in name for ch in "'\\"):
            raise ValueError('invalid token or folder name')
        probe = cls('root', token)
        query = (f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' "
                 "and 'root' in parents and trashed = false")
        params = urllib.parse.urlencode({'q': query, 'fields': 'nextPageToken,files(id,name)', 'pageSize': 100})
        with probe._request('https://www.googleapis.com/drive/v3/files?' + params) as response:
            listing = json.load(response)
        files = listing.get('files', [])
        if listing.get('nextPageToken') or len(files) > 1:
            raise RuntimeError('multiple matching checkpoint folders; select one explicitly')
        if files:
            return cls(files[0]['id'], token)
        body = json.dumps({'name': name, 'mimeType': 'application/vnd.google-apps.folder',
                           'parents': ['root']}).encode()
        with probe._request('https://www.googleapis.com/drive/v3/files?fields=id', method='POST',
                            data=body, headers={'Content-Type': 'application/json'}) as response:
            return cls(json.load(response)['id'], token)

    def list_commits(self) -> list[str]:
        """List immutable commit IDs in this folder, following all pages."""
        if not all(c.isalnum() or c in '-_' for c in self.folder_id):
            raise ValueError('invalid Drive folder ID')
        query = (f"'{self.folder_id}' in parents and trashed = false and "
                 "appProperties has { key='agentforge' and value='commit' }")
        ids, page = [], None
        while True:
            params = {'q': query, 'fields': 'nextPageToken,files(id)', 'pageSize': '1000'}
            if page:
                params['pageToken'] = page
            url = 'https://www.googleapis.com/drive/v3/files?' + urllib.parse.urlencode(params)
            with self._request(url) as response:
                result = json.load(response)
            ids.extend(item['id'] for item in result.get('files', []))
            page = result.get('nextPageToken')
            if not page:
                return ids

    def metadata(self, file_id: str) -> dict:
        quoted = urllib.parse.quote(file_id, safe='')
        with self._request(f'https://www.googleapis.com/drive/v3/files/{quoted}?fields=id,name,parents,appProperties,trashed') as response:
            return json.load(response)

    def trash(self, file_id: str) -> None:
        quoted = urllib.parse.quote(file_id, safe='')
        with self._request(f'https://www.googleapis.com/drive/v3/files/{quoted}', method='PATCH',
                           data=b'{"trashed":true}', headers={'Content-Type': 'application/json'}) as response:
            json.load(response)

    def download(self, file_id: str, destination: Path) -> None:
        quoted = urllib.parse.quote(file_id, safe='')
        with self._request(f'https://www.googleapis.com/drive/v3/files/{quoted}?alt=media') as response, Path(destination).open('xb') as out:
            shutil.copyfileobj(response, out, CHUNK)
            out.flush()
            os.fsync(out.fileno())


def backup(store, archive: Path, restore_check: Callable[[Path, dict], None]) -> dict:
    """Upload, independently download and restore-test, then write immutable commit.

    A failed upload, download, integrity test or restore test never produces a
    commit and cannot remove or replace a previous good generation.
    """
    archive = Path(archive)
    manifest = verify(archive)
    digest = sha256(archive)
    # Verify loadability before sending any new generation to remote storage.
    with tempfile.TemporaryDirectory(prefix='agentforge-local-check-') as temp:
        root = Path(temp)
        ensure_headroom(root, sum(item['size'] for item in manifest['files'].values()))
        local_manifest = extract_verified(archive, root / 'restore')
        restore_check(root / 'restore', local_manifest)
    generation = f"step-{manifest['step']:012d}-{uuid.uuid4().hex}"
    file_id = store.upload(archive, generation + '.zip', {'agentforge': 'checkpoint', 'generation': generation})
    with tempfile.TemporaryDirectory(prefix='agentforge-restore-') as temp:
        root = Path(temp)
        ensure_headroom(root, archive.stat().st_size + sum(item['size'] for item in manifest['files'].values()))
        downloaded = root / 'download.zip'
        store.download(file_id, downloaded)
        if sha256(downloaded) != digest:
            raise ValueError('remote archive checksum mismatch')
        read_manifest = extract_verified(downloaded, root / 'restore')
        if read_manifest != manifest:
            raise ValueError('remote manifest mismatch')
        restore_check(root / 'restore', read_manifest)
        commit = {'format': 1, 'generation': generation, 'file_id': file_id,
                  'sha256': digest, 'step': manifest['step'], 'stage': manifest['stage'],
                  'committed_at': time.time()}
        commit_path = root / 'commit.json'
        commit_path.write_text(json.dumps(commit, sort_keys=True), encoding='utf-8')
        commit_id = store.upload(commit_path, generation + '.commit.json',
                                 {'agentforge': 'commit', 'generation': generation})
        check = root / 'commit-readback.json'
        store.download(commit_id, check)
        if json.loads(check.read_text(encoding='utf-8')) != commit:
            raise ValueError('remote commit read-back mismatch')
        return dict(commit, commit_id=commit_id)


def restore(store, commit: dict, destination: Path, restore_check: Callable[[Path, dict], None]) -> dict:
    """Restore an explicitly selected commit; never trust its archive without hashing."""
    if commit.get('format') != 1 or not commit.get('file_id') or not commit.get('sha256'):
        raise ValueError('invalid commit')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix='agentforge-recovery-', dir=destination.parent) as temp:
        root = Path(temp)
        archive = root / 'download.zip'
        store.download(commit['file_id'], archive)
        if sha256(archive) != commit['sha256']:
            raise ValueError('checkpoint archive checksum mismatch')
        extracted = root / 'checkpoint'
        manifest = extract_verified(archive, extracted)
        if manifest['step'] != commit['step'] or manifest['stage'] != commit['stage']:
            raise ValueError('checkpoint and commit metadata differ')
        restore_check(extracted, manifest)
        os.rename(extracted, destination)
        return manifest


def recover_latest(store, destination: Path, *, stage: str, compatible: Callable[[dict], bool],
                   restore_check: Callable[[Path, dict], None]) -> dict:
    """Find the highest restorable compatible committed generation.

    Compatibility is checked on the verified checkpoint manifest, not just on
    the mutable Drive listing or an untrusted commit. Failed candidates are kept.
    """
    candidates = []
    with tempfile.TemporaryDirectory(prefix='agentforge-list-') as temp:
        for index, file_id in enumerate(store.list_commits()):
            try:
                path = Path(temp) / str(index)
                store.download(file_id, path)
                if path.stat().st_size > 65536:
                    continue
                record = json.loads(path.read_text(encoding='utf-8'))
                if (record.get('format') == 1 and record.get('stage') == stage
                        and type(record.get('step')) is int and record['step'] >= 0
                        and isinstance(record.get('file_id'), str)
                        and isinstance(record.get('sha256'), str)):
                    candidates.append(record)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        candidates.sort(key=lambda x: (x['step'], x.get('committed_at', 0)), reverse=True)
        for record in candidates:
            def check(path, manifest):
                if not compatible(manifest):
                    raise ValueError('incompatible checkpoint')
                restore_check(path, manifest)
            try:
                return restore(store, record, destination, check)
            except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
                continue
    raise RuntimeError('no compatible, verified checkpoint could be restored')


def rotate(store, *, stage: str, compatible: Callable[[dict], bool],
           restore_check: Callable[[Path, dict], None], keep: int = 2,
           dry_run: bool = True) -> dict:
    """Safely plan/trash old generations. Requires an externally enforced single writer.

    Every listed commit must be readable and structurally valid; retained
    generations must independently download, verify and restore. Metadata must
    identify each candidate as an AgentForge checkpoint in this exact folder.
    No uncommitted files, other stages or protected artifacts are deleted.
    """
    if keep < 2 or not stage:
        raise ValueError('rotation requires a stage and at least two retained generations')
    records = []
    with tempfile.TemporaryDirectory(prefix='agentforge-rotation-') as temp:
        root = Path(temp)
        for i, commit_id in enumerate(store.list_commits()):
            path = root / f'commit-{i}.json'
            store.download(commit_id, path)
            if path.stat().st_size > 65536:
                raise ValueError('oversized commit')
            record = json.loads(path.read_text(encoding='utf-8'))
            if (record.get('format') != 1 or not isinstance(record.get('stage'), str)
                    or type(record.get('step')) is not int or record['step'] < 0
                    or not isinstance(record.get('generation'), str)
                    or not isinstance(record.get('file_id'), str)
                    or not isinstance(record.get('sha256'), str)
                    or not isinstance(record.get('committed_at'), (int, float))):
                raise ValueError('invalid commit; rotation aborted')
            if record['stage'] == stage:
                records.append((record, commit_id))
        records.sort(key=lambda item: (item[0]['step'], item[0]['committed_at']), reverse=True)
        if len({r['generation'] for r, _ in records}) != len(records) or len({r['file_id'] for r, _ in records}) != len(records):
            raise ValueError('duplicate generation or archive; rotation aborted')
        if len(records) <= keep:
            return {'dry_run': dry_run, 'retained': len(records), 'candidates': []}
        for index, (record, _) in enumerate(records[:keep]):
            def check(path, manifest):
                if not compatible(manifest):
                    raise ValueError('incompatible retained checkpoint')
                restore_check(path, manifest)
            restore(store, record, root / f'verified-{index}', check)
        candidates = []
        for record, commit_id in records[keep:]:
            generation = record['generation']
            for file_id, kind, suffix in ((commit_id, 'commit', '.commit.json'),
                                           (record['file_id'], 'checkpoint', '.zip')):
                meta = store.metadata(file_id)
                if (meta.get('id') != file_id or store.folder_id not in meta.get('parents', [])
                        or meta.get('trashed') or meta.get('name') != generation + suffix
                        or meta.get('appProperties', {}).get('agentforge') != kind
                        or meta.get('appProperties', {}).get('generation') != generation):
                    raise ValueError('candidate metadata mismatch; rotation aborted')
            candidates.append({'generation': generation, 'step': record['step'],
                               'commit_id': commit_id, 'file_id': record['file_id']})
        if not dry_run:
            for candidate in candidates:
                # Trash the commit first: a crash leaves an orphan, never a
                # discoverable commit pointing at an already trashed archive.
                store.trash(candidate['commit_id'])
                store.trash(candidate['file_id'])
        return {'dry_run': dry_run, 'retained': keep, 'candidates': candidates}

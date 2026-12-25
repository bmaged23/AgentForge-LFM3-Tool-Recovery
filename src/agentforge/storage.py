"""Conservative disk budgets and cleanup for explicitly registered scratch files."""
from __future__ import annotations
from pathlib import Path
import shutil
import time


class DiskManager:
    """Never infer garbage from names: cleanup requires explicit file registration."""
    def __init__(self, root: Path, *, budgets: dict[str, int], protected: list[Path] = ()):
        self.root = Path(root).resolve(strict=True)
        self.budgets = dict(budgets)
        if not self.root.is_dir() or any(not isinstance(v, int) or v < 0 for v in budgets.values()):
            raise ValueError('invalid storage root or budget')
        if any(not n or not n.replace('_', '').isalnum() for n in budgets):
            raise ValueError('invalid budget area')
        self.protected = [Path(p).resolve() for p in protected]

    def _path(self, path: Path) -> Path:
        path = Path(path)
        if path.is_symlink():
            raise ValueError('symlink not allowed')
        if not path.is_absolute():
            path = self.root / path
        for parent in (path, *path.parents):
            if parent == self.root:
                break
            if parent.is_symlink():
                raise ValueError('symlinked path not allowed')
        resolved = path.resolve(strict=True)
        if resolved == self.root or not resolved.is_relative_to(self.root):
            raise ValueError('path outside managed root')
        if any(resolved == p or resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in self.protected):
            raise ValueError('protected path')
        return resolved

    def usage(self, area: str) -> int:
        if area not in self.budgets:
            raise ValueError('unknown budget area')
        directory = self.root / area
        if not directory.exists():
            return 0
        if directory.is_symlink():
            raise ValueError('symlinked area')
        total = 0
        for path in directory.rglob('*'):
            if path.is_symlink():
                raise ValueError('symlink in managed area')
            if path.is_file():
                total += path.stat().st_size
        return total

    def require_space(self, area: str, expected: int, *, reserve: int = 512 * 1024 * 1024) -> dict:
        if expected < 0 or reserve < 0:
            raise ValueError('negative space requirement')
        used = self.usage(area)
        free = shutil.disk_usage(self.root).free
        if used + expected > self.budgets[area] or free < expected + reserve:
            raise OSError('insufficient disk budget or free-space reserve; checkpoint paused')
        return {'area': area, 'used': used, 'expected': expected, 'free': free, 'reserve': reserve}

    def cleanup(self, candidates: list[Path], *, dry_run: bool = True, older_than_seconds: int = 86400) -> list[str]:
        """Only explicitly supplied stale scratch files; caller must exclude active work."""
        if older_than_seconds < 0:
            raise ValueError('negative grace period')
        planned = []
        scratch = self.root / 'scratch'
        for item in candidates:
            p = self._path(item)
            if not p.is_relative_to(scratch) or not p.is_file() or p.stat().st_nlink != 1:
                raise ValueError('only unlinked regular scratch files can be cleaned')
            if time.time() - p.stat().st_mtime < older_than_seconds:
                raise ValueError('candidate is not stale')
            planned.append(p)
        if len(set(planned)) != len(planned):
            raise ValueError('duplicate candidate')
        if not dry_run:
            for p in planned:
                self._path(p).unlink()
        return [str(p) for p in planned]

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


class SafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class FileSnapshot:
    path: str
    sha256: str
    size: int
    mtime_ns: int


def snapshot(path: str | Path) -> FileSnapshot:
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return FileSnapshot(str(resolved), digest.hexdigest(), stat.st_size, stat.st_mtime_ns)


def assert_unchanged(before: FileSnapshot) -> None:
    after = snapshot(before.path)
    if (before.sha256, before.size, before.mtime_ns) != (after.sha256, after.size, after.mtime_ns):
        raise SafetyError(f"source asset changed during operation: {before.path}")


class OutputRoot:
    def __init__(self, root: str | Path, protected: list[str | Path] | None = None) -> None:
        self.root = Path(root).resolve()
        self.protected = {Path(path).resolve() for path in (protected or [])}
        if self.root in self.protected:
            raise SafetyError("output root cannot equal a protected source asset")
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative: str | Path) -> Path:
        candidate = (self.root / relative).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise SafetyError(f"output escapes designated root: {candidate}") from exc
        if candidate in self.protected:
            raise SafetyError(f"refusing to overwrite protected source: {candidate}")
        return candidate

    def assert_contains(self, path: str | Path) -> Path:
        candidate = Path(path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise SafetyError(f"path is outside designated output root: {candidate}") from exc
        if candidate in self.protected:
            raise SafetyError(f"protected source cannot be an output: {candidate}")
        return candidate

    def atomic_write_bytes(self, relative: str | Path, data: bytes) -> Path:
        destination = self.resolve(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return destination

    def atomic_write_json(self, relative: str | Path, value: Any) -> Path:
        payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return self.atomic_write_bytes(relative, payload)

    def atomic_write_json_compact(self, relative: str | Path, value: Any) -> Path:
        payload = (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        return self.atomic_write_bytes(relative, payload)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def initialize_source_guard(source_path: str | Path, output_dir: str | Path) -> FileSnapshot:
    before = snapshot(source_path)
    output = OutputRoot(output_dir, [before.path])
    output.atomic_write_json(
        "metadata/source_guard.json",
        {
            "path": before.path,
            "sha256": before.sha256,
            "size": before.size,
            "mtime_ns": before.mtime_ns,
        },
    )
    assert_unchanged(before)
    return before

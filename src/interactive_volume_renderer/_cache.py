"""Content-addressed cache for expensive, reusable bake intermediates."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import uuid


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactCache:
    """Store validated, immutable artifact sets under content-derived keys."""

    def __init__(self, root: str | os.PathLike[str] = ".ivr-cache"):
        self.root = Path(root).absolute()

    @staticmethod
    def fingerprint_file(path: str | os.PathLike[str]) -> str:
        return _sha256_file(Path(path))

    @staticmethod
    def fingerprint_arrays(arrays, metadata=None) -> str:
        digest = hashlib.sha256()
        digest.update(json.dumps(metadata or {}, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode("utf-8"))
        for name, array in arrays:
            view = memoryview(array).cast("B")
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
            for offset in range(0, len(view), 1024 * 1024):
                digest.update(view[offset:offset + 1024 * 1024])
        return digest.hexdigest()

    @staticmethod
    def make_key(namespace: str, source_fingerprints, options) -> str:
        payload = {
            "namespace": namespace,
            "sources": list(source_fingerprints),
            "options": options,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("utf-8")).hexdigest()

    @contextmanager
    def lock(self, key: str):
        """Serialize writers for one key across processes on Windows and POSIX."""
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / f".{key}.lock"
        stream = lock_path.open("a+b")
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()

    def valid_entry(self, key: str, required_files) -> Path | None:
        """Return an entry path only when its complete file manifest validates."""
        entry = self.root / key
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest["files"]
            if manifest.get("schema_version") != 1 or not isinstance(files, dict):
                return None
            if not set(required_files).issubset(files):
                return None
            for relative, expected in files.items():
                relpath = PurePosixPath(relative)
                if relpath.is_absolute() or ".." in relpath.parts or not relpath.parts:
                    return None
                source = entry.joinpath(*relpath.parts)
                if not source.is_file() or source.stat().st_size != expected["size"]:
                    return None
                if _sha256_file(source) != expected["sha256"]:
                    return None
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
        return entry

    def restore(self, key: str, destination: str | os.PathLike[str], required_files) -> bool:
        """Copy a complete, checksum-valid entry into a caller's staging dir."""
        entry = self.valid_entry(key, required_files)
        if entry is None:
            return False
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        for relative in files:
            relpath = PurePosixPath(relative)
            target = destination.joinpath(*relpath.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry.joinpath(*relpath.parts), target)
        return True

    def publish(self, key: str, source: str | os.PathLike[str], files) -> None:
        """Atomically publish a complete artifact set and its checksum manifest."""
        source = Path(source)
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=self.root))
        try:
            manifest_files = {}
            for relative in files:
                relpath = PurePosixPath(relative)
                if relpath.is_absolute() or ".." in relpath.parts or not relpath.parts:
                    raise ValueError(f"invalid cache artifact path: {relative}")
                source_file = source.joinpath(*relpath.parts)
                if not source_file.is_file():
                    raise FileNotFoundError(f"cache artifact is missing: {source_file}")
                target = temporary.joinpath(*relpath.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, target)
                manifest_files[str(relpath)] = {
                    "size": target.stat().st_size,
                    "sha256": _sha256_file(target),
                }
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(json.dumps({"schema_version": 1, "files": manifest_files},
                                                sort_keys=True, indent=2) + "\n", encoding="utf-8")
            destination = self.root / key
            backup = self.root / f".{key}.old.{uuid.uuid4().hex}"
            if destination.exists():
                os.replace(destination, backup)
            try:
                os.replace(temporary, destination)
            except BaseException:
                if backup.exists() and not destination.exists():
                    os.replace(backup, destination)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

"""Optional local copies of uploaded datasets (off by default).

Files are stored as ``<sha256>.<csv|xlsx>`` in one directory, with a small
``index.json`` holding the display name, file type, and worksheet names. The uploaded
file name is never used as a path. Every load re-checks the SHA-256, so a file that
was changed on disk is never treated as the original dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

_KINDS = ("csv", "xlsx")


class DatasetStore:
    def __init__(self, directory: str | Path):
        # The folder is created on the first save, so nothing appears on disk unless the
        # user actually saves a dataset.
        self.directory = Path(directory)
        self.index_path = self.directory / "index.json"

    # -- index ------------------------------------------------------------------

    def _read_index(self) -> dict:
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write_index(self, index: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _path(self, digest: str, kind: str) -> Path:
        if kind not in _KINDS or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid dataset identifier.")
        return self.directory / f"{digest}.{kind}"

    # -- public API ---------------------------------------------------------------

    def save(self, data: bytes, name: str, kind: str, sheets: list[str] | None = None) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(digest, kind)
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        index = self._read_index()
        index[digest] = {"id": digest, "name": str(name)[:200], "kind": kind,
                         "sheets": list(sheets or []), "size": len(data), "saved_at": time.time()}
        self._write_index(index)
        return digest

    def list(self) -> list[dict]:
        index = self._read_index()
        entries = [e for e in index.values() if self._path(e["id"], e["kind"]).exists()]
        return sorted(entries, key=lambda e: e["saved_at"], reverse=True)

    def contains(self, digest: str) -> bool:
        return digest in self._read_index()

    def load(self, digest: str) -> bytes:
        entry = self._read_index().get(digest)
        if entry is None:
            raise KeyError("This dataset is not saved on this computer.")
        data = self._path(digest, entry["kind"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("The saved file was changed on disk and no longer matches.")
        return data

    def delete(self, digest: str) -> None:
        index = self._read_index()
        entry = index.pop(digest, None)
        if entry:
            self._path(digest, entry["kind"]).unlink(missing_ok=True)
            self._write_index(index)

    def clear(self) -> None:
        for entry in self._read_index().values():
            self._path(entry["id"], entry["kind"]).unlink(missing_ok=True)
        self._write_index({})

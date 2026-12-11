"""On-disk cache of parsed judge responses. No settings import."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


class JudgeCache:
    """sha256-keyed JSON records under <dir>/<key[:2]>/<key>.json. None dir disables it."""

    def __init__(self, directory: Path | None):
        self.directory = Path(directory) if directory is not None else None

    @staticmethod
    def key(model: str, prompt_version: str, system: str, prompt: str, schema: dict) -> str:
        blob = json.dumps(
            {
                "model": model,
                "prompt_version": prompt_version,
                "system": system,
                "prompt": prompt,
                "schema": schema,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if self.directory is None:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("judge cache: unreadable record %s: %s", path, exc)
            return None
        if not isinstance(rec, dict):
            log.warning("judge cache: record %s is not an object", path)
            return None
        return rec

    def put(self, key: str, record: dict) -> None:
        if self.directory is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

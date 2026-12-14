"""Coordinator-owned restart points for a single numeric array and step count."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _schema(state):
    if (
        not isinstance(state, np.ndarray)
        or state.dtype.kind not in "biufc"
        or state.dtype.metadata is not None
        or state.size == 0
    ):
        raise ValueError("expected a nonempty numeric array")
    return {"dtype": state.dtype.str, "shape": list(state.shape)}


@dataclass(frozen=True)
class Checkpoint:
    """A single writer may atomically replace one local snapshot.

    Bind key to the exact problem and recipe. A digest detects accidental
    corruption, not hostile edits. Store files in a trusted directory on a
    filesystem supporting atomic replacement. The caller synchronizes all
    writers of the array and decides when it is safe to replay a step.
    """

    path: Path
    key: str

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("provide a nonempty checkpoint key")

    def _header(self, step, state):
        if type(step) is not int or step < 0:
            raise ValueError("expected a nonnegative integer step")
        meta = {
            "format": "loopty.array.v1",
            "key": self.key,
            "step": step,
            **_schema(state),
        }
        header = json.dumps(meta, sort_keys=True).encode("ascii") + b"\n"
        if len(header) > 4096:
            raise ValueError("checkpoint header too large")
        return header

    def save(self, step: int, state: np.ndarray) -> None:
        """Publish completed state after writing and syncing a sibling file."""
        header = self._header(step, state)
        payload = memoryview(np.ascontiguousarray(state)).cast("B")
        digest = sha256(header)
        digest.update(payload)
        temp = NamedTemporaryFile(dir=self.path.parent, delete=False)
        pending = Path(temp.name)
        try:
            with temp:
                temp.write(header)
                temp.write(digest.digest())
                temp.write(payload)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(pending, self.path)
        finally:
            pending.unlink(missing_ok=True)

    def restore(self, *, like: np.ndarray) -> tuple[int, np.ndarray]:
        """Load the stored step and a fresh array matching the caller's schema."""
        _schema(like)
        with self.path.open("rb") as f:
            header = f.readline(4097)
            if len(header) > 4096 or not header.endswith(b"\n"):
                raise ValueError("invalid checkpoint header")
            meta = json.loads(header)
            if (
                not isinstance(meta, dict)
                or self._header(meta.get("step"), like) != header
            ):
                raise ValueError("checkpoint key or array schema differs")
            digest = sha256(header)
            expected = f.read(digest.digest_size)
            # Only allocate using local dimensions. A file cannot set the size.
            result = np.empty(like.shape, dtype=like.dtype)
            payload = memoryview(result).cast("B")
            if f.readinto(payload) != result.nbytes or f.read(1):
                raise ValueError("checkpoint payload length differs")
            digest.update(payload)
            if digest.digest() != expected:
                raise ValueError("checkpoint checksum differs")
            return meta["step"], result

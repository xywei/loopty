"""The verdict itself: its content, its digest, and its file."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "CHECKED",
    "SCHEMA",
    "SUFFIX",
    "TIERS",
    "Verdict",
    "VerdictError",
    "read",
]

SCHEMA = "loopty-verdict/1"
SUFFIX = ".verdict.json"

#: The evidence for a fact, weakest first. The words are those of the ledger.
#: ``heuristic`` is an answer of an oracle that may be wrong, such as sympy.
TIERS = (
    "refuted",
    "undecided",
    "tested",
    "runtime-checked",
    "decided (heuristic)",
    "decided",
    "proved",
    "certified",
)

#: Who checks a condition when the code runs, weakest first.
NOBODY = "nobody"
THROUGH_LOOPTY = "calls through loopty"
ONCE = "first call with each array"
EVERY_CALL = "every call"
CHECKED = (NOBODY, THROUGH_LOOPTY, ONCE, EVERY_CALL)

#: What each list of a kernel holds: the fields every entry has.
_KERNEL_LISTS: Mapping[str, tuple[str, ...]] = {
    "assumes": ("id", "text", "condition", "checked_by"),
    "not_proved": ("id", "text", "outcome", "why"),
    "facts": ("id", "text", "tier", "by", "under"),
    "templates": ("name",),
    "calls": ("name", "kind"),
}


class VerdictError(ValueError):
    """A verdict that cannot be made, read or trusted to be whole."""


def canonical(content: Any) -> str:
    """``content`` as the one text that the digest is taken of."""
    return json.dumps(
        content, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


@dataclass(frozen=True)
class Verdict:
    """What one compiled result assumes, trusts and has checked.

    ``content`` is the part that :attr:`digest` covers. It has no time, no folder
    and no line number, so that the same build gives the same digest. ``places``
    says where each fact is in the source, and ``outputs`` holds the SHA-256 of
    the files written with it. Neither changes the digest.
    """

    content: Mapping[str, Any]
    places: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return str(self.content["name"])

    @property
    def target(self) -> str:
        return str(self.content["target"])

    @property
    def kernels(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.content["kernels"])

    @property
    def digest(self) -> str:
        """The SHA-256 of :attr:`content`."""
        return hashlib.sha256(canonical(self.content).encode()).hexdigest()

    def to_json(self) -> str:
        """The text of the file: keys sorted, one entry a line."""
        whole = {
            "schema": SCHEMA,
            "digest": self.digest,
            "verdict": self.content,
            "places": self.places,
            "outputs": self.outputs,
        }
        return json.dumps(whole, sort_keys=True, indent=2, ensure_ascii=True) + "\n"

    def save(self, folder: str | Path, *, name: str | None = None) -> Path:
        """Write ``NAME.verdict.json`` in ``folder`` and return its path."""
        from loopty.backends._atomic_io import atomic_write_text

        path = Path(folder) / f"{name or self.name}{SUFFIX}"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, self.to_json())
        return path

    def __str__(self) -> str:
        from loopty.backends.verdict.text import shown

        return shown(self)


def read(path: str | Path) -> Verdict:
    """The verdict in the file ``path``, refused where its digest does not fit."""
    path = Path(path)
    try:
        whole = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VerdictError(f"{path} cannot be read as a verdict: {exc}") from exc
    if not isinstance(whole, dict) or "schema" not in whole:
        raise VerdictError(f"{path} is not a verdict file")
    if whole["schema"] != SCHEMA:
        raise VerdictError(
            f"{path} has the format {whole['schema']!r}, and this loopty reads "
            f"{SCHEMA!r}. Build it again to get a new verdict"
        )
    found = Verdict(
        content=whole.get("verdict"),  # type: ignore[arg-type]
        places=whole.get("places") or {},
        outputs=whole.get("outputs") or {},
    )
    wrong = _malformed(found.content)
    if not (isinstance(found.places, dict) and isinstance(found.outputs, dict)):
        wrong = wrong or "'places' and 'outputs' are not both lists of names"
    if wrong:
        raise VerdictError(f"{path} is not a whole verdict: {wrong}")
    if found.digest != whole.get("digest"):
        raise VerdictError(
            f"{path} was changed after it was written: its digest does not fit its "
            "content. Build again instead of editing it"
        )
    return found


def _malformed(content: Any) -> str:
    """What is missing in ``content``, or an empty text."""
    if not isinstance(content, dict):
        return "it has no content"
    for key, kind in (("name", str), ("target", str), ("kernels", list),
                      ("tools", list), ("lean_axioms", list)):
        if not isinstance(content.get(key), kind):
            return f"{key!r} is missing"
    for kernel in content["kernels"]:
        if not isinstance(kernel, dict) or not isinstance(kernel.get("name"), str):
            return "a kernel has no name"
        if not isinstance(kernel.get("steps"), list):
            return f"'steps' of {kernel['name']} is missing"
        for key, fields in _KERNEL_LISTS.items():
            entries = kernel.get(key)
            if not isinstance(entries, list):
                return f"{key!r} of {kernel['name']} is missing"
            for entry in entries:
                if not isinstance(entry, dict) or not set(fields) <= set(entry):
                    return f"an entry in {key!r} of {kernel['name']} is not whole"
                if "tier" in fields and entry["tier"] not in TIERS:
                    return f"{entry['tier']!r} is no kind of evidence"
                if "checked_by" in fields and entry["checked_by"] not in CHECKED:
                    return f"{entry['checked_by']!r} checks no condition"
    for tool in content["tools"]:
        if not isinstance(tool, dict) or not {"role", "name"} <= set(tool):
            return "an entry in 'tools' is not whole"
        if not isinstance(tool.get("flags", []), list):
            return "the flags of a tool are not a list"
    return ""

"""A verdict as text for a person, with what it assumes first."""

from __future__ import annotations

import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from loopty.backends.verdict.record import (
    EVERY_CALL,
    NOBODY,
    ONCE,
    THROUGH_LOOPTY,
    TIERS,
    Verdict,
)

__all__ = ["shown"]


def _item(text: str, *more: str, indent: int = 4) -> list[str]:
    """One entry, with what is said of it below it."""
    out = []
    for each, first in ((text, indent), *((each, indent + 4) for each in more)):
        out += textwrap.wrap(
            each, 88, initial_indent=" " * first, subsequent_indent=" " * (first + 2),
            break_on_hyphens=False, break_long_words=False,
        )
    return out


_CHECKED: Mapping[str, str] = {
    NOBODY: "nobody checks it",
    THROUGH_LOOPTY: "checked by calls that go through loopty, and by no others",
    ONCE: "checked at the first call with each array",
    EVERY_CALL: "checked at every call",
}


def _kernel(kernel: Mapping[str, Any], places: Mapping[str, str]) -> Iterable[str]:
    name = kernel["name"]
    yield name
    if kernel["steps"]:
        yield from _item("after " + ", ".join(kernel["steps"]), indent=2)
    yield "  Takes as given"
    for each in kernel["assumes"]:
        yield from _item(each["text"], _CHECKED[each["checked_by"]])
    if not kernel["assumes"]:
        yield "    nothing"
    yield "  Not proved"
    for each in kernel["not_proved"]:
        more = [f"{each['outcome']}: {each['why']}" if each["why"] else each["outcome"]]
        if "accepted" in each:
            more.append(f"accepted: {each['accepted']}")
        if "checked_by" in each:
            more.append(_CHECKED[each["checked_by"]])
        if not each.get("needed"):
            more.append("the result does not rest on it")
        if at := places.get(f"{name}/{each['id']}"):
            more.append(f"at {at}")
        yield from _item(each["text"], *more)
    if not kernel["not_proved"]:
        yield "    nothing" if kernel["facts"] else "    nobody looked at this code"
    trusted = [f"template {each['name']}" for each in kernel["templates"]]
    trusted += [
        f"{each['kind']} {each['name']}"
        + (f" from {each['library']}" if each.get("library") else "")
        for each in kernel["calls"]
    ]
    yield "  Trusted as it is"
    for text in trusted:
        yield from _item(text)
    if not trusted:
        yield "    nothing"
    open_facts = {each["id"] for each in kernel["not_proved"]}
    told = [each for each in kernel["facts"] if each["id"] not in open_facts]
    counts = Counter((each["tier"], each["by"]) for each in told)
    if not counts:
        return
    yield "  Decided or proved"
    for (tier, by), count in sorted(
        counts.items(), key=lambda each: (-TIERS.index(each[0][0]), each[0][1])
    ):
        yield f"    {count} {tier}" + (f" by {by}" if by else "")


def shown(verdict: Verdict) -> str:
    """The text that ``loopty verdict NAME`` prints."""
    out = [f"{verdict.name}, for {verdict.target}", f"digest {verdict.digest}", ""]
    for kernel in verdict.kernels:
        out += [*_kernel(kernel, verdict.places), ""]
    out.append("Tools that are trusted")
    for tool in verdict.content["tools"]:
        version = f" {tool.get('version') or 'of unknown version'}"
        flags = " ".join(tool.get("flags", ()))
        out += _item(
            f"{tool['name']}{version}: {tool['role']}",
            *([f"flags: {flags}"] if flags else []), indent=2,
        )
    if axioms := verdict.content["lean_axioms"]:
        out += _item("Lean axioms: " + ", ".join(axioms), indent=2)
    return "\n".join(out)

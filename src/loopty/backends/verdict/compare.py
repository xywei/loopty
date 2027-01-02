"""Whether a new verdict is as strong as one that was committed."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from loopty.backends.verdict.record import CHECKED, TIERS, Verdict

__all__ = ["Change", "VerdictWeaker", "compare", "require_no_weaker"]


@dataclass(frozen=True)
class Change:
    """One difference between two verdicts."""

    #: ``True`` where the new verdict is weaker for it.
    weaker: bool
    #: The kernel it is in, or ``""`` for the whole build.
    kernel: str
    text: str

    def __str__(self) -> str:
        where = f"{self.kernel}: " if self.kernel else ""
        return f"{'weaker' if self.weaker else 'note  '}  {where}{self.text}"


class VerdictWeaker(Exception):  # noqa: N818 - it names what is so
    """A build that assumes or trusts more, or has proved less, than before."""


#: Flags that say where to look, what to warn about, or which machine to write for.
#: A change of any of them is told and does not fail. All others can change what a
#: program computes as far as loopty knows, so a new one does.
_HARMLESS = re.compile(
    r"-(?:O[0-3sz]|g\d?|W(?![lap],).*|march=.*|mtune=.*|mcpu=.*|[IL].*|lm|"
    r"m(?:avx|sse|amx|fma|f16c|simd128|sign-ext|bulk-memory).*|pipe|pthread|"
    r"shared|f(?:PIC|pic|PIE|pie|openmp(?:-simd)?|visibility=.*|diagnostics.*|lto.*)|"
    r"f(?:no-)?(?:tree-vectorize|tree-slp-vectorize|split-loops|unroll-loops))\Z"
)
#: Flags that keep C to what loopty proved about it. Losing one fails, and so adding
#: one never does.
_KEEPS_MEANING = frozenset({
    "-fwrapv", "-fno-strict-overflow", "-fno-fast-math", "-ffp-contract=off",
    "-fno-strict-aliasing", "-fno-math-errno", "-fsigned-zeros",
    "-fno-associative-math", "-fno-finite-math-only",
})


def compare(
    old: Verdict, new: Verdict, *, same_tools: bool = False
) -> tuple[Change, ...]:
    """Every difference from ``old`` to ``new``, those that make it weaker first.

    The new verdict is weaker where it assumes more, checks an assumption less
    often, leaves more unproved, trusts one more template, library, tool or axiom,
    or lost a fact or some of its evidence. A change of a compiler or a version is
    only told, unless ``same_tools`` says that they have to be the same.
    """
    out: list[Change] = []
    if old.target != new.target:
        said = f"it is for {new.target}, and was for {old.target}"
        out.append(Change(True, "", said))
    before = {kernel["name"]: kernel for kernel in old.kernels}
    after = {kernel["name"]: kernel for kernel in new.kernels}
    for name in sorted({*before, *after}):
        if name not in after:
            out.append(Change(True, name, "the kernel is gone"))
        else:
            out += _kernel(name, before.get(name), after[name])
    out += _tools(old.content["tools"], new.content["tools"], same_tools)
    for axiom in _added(old.content["lean_axioms"], new.content["lean_axioms"]):
        out.append(Change(True, "", f"a proof rests on one more axiom, {axiom}"))
    return tuple(sorted(out, key=lambda each: not each.weaker))


def require_no_weaker(
    old: Verdict, new: Verdict, *, same_tools: bool = False
) -> tuple[Change, ...]:
    """Raise :class:`VerdictWeaker` where ``new`` is weaker, and else the notes."""
    changes = compare(old, new, same_tools=same_tools)
    weaker = [str(each) for each in changes if each.weaker]
    if weaker:
        head = f"the verdict of {new.name} is weaker:"
        raise VerdictWeaker("\n".join([head, *weaker]))
    return changes


def _added(old: Iterable[Any], new: Iterable[Any]) -> list[Any]:
    return sorted(set(new) - set(old))


def _lower(order: tuple[str, ...], old: str, new: str) -> bool:
    return order.index(new) < order.index(old)


#: A kernel that was not there before: all it assumes or trusts is new.
_NOTHING: Mapping[str, Any] = {
    "steps": [], "kernel_sha256": None, "schedule_sha256": None,
    "assumes": [], "not_proved": [], "facts": [], "templates": [], "calls": [],
}


def _kernel(
    name: str, old: Mapping[str, Any] | None, new: Mapping[str, Any]
) -> Iterable[Change]:
    def say(weaker: bool, text: str) -> Change:
        return Change(weaker, name, text)

    if old is None:
        yield say(False, "the kernel is new")
        old = _NOTHING
    elif old.get("kernel_sha256") != new.get("kernel_sha256"):
        yield say(False, "the kernel is another one")
    elif None in (old.get("kernel_sha256"), new.get("kernel_sha256")):
        yield say(False, "nobody can tell whether it is the same code as before")
    elif old.get("schedule_sha256") != new.get("schedule_sha256"):
        yield say(False, "the schedule is another one")
    yield from _assumed(say, old, new)
    yield from _unproved(say, old, new)
    yield from _facts(say, old, new)
    for template in _added(_names(old["templates"]), _names(new["templates"])):
        yield say(True, f"it trusts one more template, {template}")
    was = {call["name"]: call for call in old["calls"]}
    for call in new["calls"]:
        before = was.get(call["name"])
        if before is None:
            yield say(True, f"it trusts one more {call['kind']}, {call['name']}")
        elif before != call:
            yield say(True, f"{call['name']} is another {call['kind']} than before")


_Say = Callable[[bool, str], Change]


def _names(entries: Iterable[Mapping[str, Any]]) -> list[str]:
    return [str(each["name"]) for each in entries]


def _assumed(
    say: _Say, old: Mapping[str, Any], new: Mapping[str, Any]
) -> Iterable[Change]:
    was = {each["id"]: each for each in old["assumes"]}
    now = {each["id"] for each in new["assumes"]}
    for each in new["assumes"]:
        before = was.get(each["id"])
        if before is None:
            # Every kernel takes its arrays as they are declared.
            plain = each["id"] in ("arguments", "overlap") and old is _NOTHING
            yield say(not plain, f"it assumes one more condition: {each['text']}")
            continue
        if before["condition"] != each["condition"]:
            yield say(
                True,
                f"it assumes {each['condition']!r}, and assumed "
                f"{before['condition']!r}",
            )
        if before["checked_by"] != each["checked_by"]:
            yield say(
                _lower(CHECKED, before["checked_by"], each["checked_by"]),
                f"{each['condition']!r} is checked by {each['checked_by']}, and was "
                f"by {before['checked_by']}",
            )
    for gone in sorted(set(was) - now):
        yield say(False, f"it no longer assumes {was[gone]['condition']!r}")


def _unproved(
    say: _Say, old: Mapping[str, Any], new: Mapping[str, Any]
) -> Iterable[Change]:
    was = {each["id"]: each for each in old["not_proved"]}
    for each in new["not_proved"]:
        before = was.get(each["id"])
        if before is None:
            yield say(True, f"this is not proved: {each['text']}")
            continue
        if before["text"] != each["text"]:
            yield say(
                True,
                f"this is not proved: {each['text']}. Before, it was: "
                f"{before['text']}",
            )
        if "accepted" in each and "accepted" not in before:
            yield say(True, f"it is now accepted without a proof that {each['text']}")
        if each.get("needed") and not before.get("needed"):
            yield say(True, f"the result now needs this unproved: {each['text']}")
        who, whom = before.get("checked_by"), each.get("checked_by")
        if who != whom:
            yield say(
                who is not None
                and (whom is None or _lower(CHECKED, str(who), str(whom))),
                f"{each['text']!r} is checked by {whom or 'nobody'}, and was by "
                f"{who or 'nobody'}",
            )


#: Facts of a step and not of the kernel. Another schedule has others.
_OF_STEPS = ("cast:", "step:")


def _facts(
    say: _Say, old: Mapping[str, Any], new: Mapping[str, Any]
) -> Iterable[Change]:
    now = {each["id"]: each for each in new["facts"]}
    was = {each["id"] for each in old["facts"]}
    for each in new["facts"]:
        if each["id"] not in was and each["tier"] == "decided (heuristic)":
            yield say(
                True, f"only {each['by']}, which may be wrong, decides that "
                f"{each['text']}",
            )
    same_steps = old["steps"] == new["steps"]
    for before in old["facts"]:
        each = now.get(before["id"])
        if each is None:
            # A step that is no longer taken has nothing left to prove.
            freed = before["id"].startswith(_OF_STEPS) and not same_steps
            lost = before["tier"] not in ("undecided", "refuted")
            yield say(lost and not freed, f"this fact is gone: {before['text']}")
            continue
        if before["text"] != each["text"]:
            yield say(
                True,
                f"the fact {each['id']} says {each['text']!r}, and said "
                f"{before['text']!r}",
            )
        if before["tier"] != each["tier"]:
            yield say(
                _lower(TIERS, before["tier"], each["tier"]),
                f"{each['tier']}, and was {before['tier']}: {each['text']}",
            )
        elif before["by"] != each["by"]:
            yield say(
                False,
                f"{each['by'] or 'nobody'} says so, and {before['by'] or 'nobody'} "
                f"did: {each['text']}",
            )
        for more in _added(before["under"], each["under"]):
            yield say(True, f"{each['text']!r} now rests on {more}")


def _tools(
    old: Iterable[Mapping[str, Any]],
    new: Iterable[Mapping[str, Any]],
    same_tools: bool,
) -> Iterable[Change]:
    was = {(tool["role"], tool["name"]): tool for tool in old}
    roles: dict[str, Mapping[str, Any]] = {tool["role"]: tool for tool in old}
    for tool in new:
        role, name = tool["role"], tool["name"]
        before = was.get((role, name)) or roles.get(role)
        if before is None:
            yield Change(True, "", f"it trusts one more tool, {name}, which {role}")
            continue
        if before["name"] != name:
            yield Change(same_tools, "", f"{name} {role}, and {before['name']} did")
        elif before.get("version") != tool.get("version"):
            yield Change(
                same_tools, "",
                f"{name} is {tool.get('version')}, and was {before.get('version')}",
            )
        had, has = set(before.get("flags", ())), set(tool.get("flags", ()))
        for flag in sorted(has - had):
            fine = bool(_HARMLESS.match(flag)) or flag in _KEEPS_MEANING
            yield Change(same_tools or not fine, "", f"{name} is given {flag}")
        for flag in sorted(had - has):
            yield Change(
                same_tools or flag in _KEEPS_MEANING, "",
                f"{name} is no longer given {flag}",
            )
        # The last of two flags that disagree is the one that counts.
        if _that_matter(before, had & has) != _that_matter(tool, had & has):
            yield Change(True, "", f"{name} is given its flags in another order")


def _that_matter(tool: Mapping[str, Any], among: set[str]) -> list[str]:
    """The flags of ``among`` that can change a result, in the order given."""
    return [
        flag for flag in tool.get("flags", ())
        if flag in among and not _HARMLESS.match(flag)
    ]

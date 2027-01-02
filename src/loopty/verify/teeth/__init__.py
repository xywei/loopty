"""Whether the claims of a kernel can fail: break the kernel, and see what notices.

A postcondition that holds says little if it would also hold of a wrong kernel.
:func:`check_teeth` makes small changes to the kernels and schedules of a file, such as
a bound off by one or a term dropped, and runs the checks again under each. The claims
and the tests are left alone. A claim that rejects no change has no teeth. A change that
nothing rejects is a blind spot, or a change that leaves the meaning as it was.

``loopty check --teeth FILE`` prints the report. It is evidence about the claims and not
about the kernels: nothing here makes a fact hold more firmly.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.verify.teeth._changes import Change, changes_to, choose, outline

__all__ = ["Change", "ClaimTeeth", "TeethReport", "check_teeth"]

#: How many changes are tried when nobody says.
BUDGET = 24
#: How many changes a claim has to let pass before it is called toothless, where there
#: are others it is about that gave no answer.
ENOUGH = 3
#: How long the checks may take under one change, in seconds.
SECONDS = 30.0
#: How long a child may take to start and check the file as it is, in seconds.
_START_SECONDS = 600.0


@dataclass(frozen=True)
class ClaimTeeth:
    """What one postcondition, or one reference test, did under the changes."""

    name: str
    rejected: tuple[Change, ...] = ()
    passed: tuple[Change, ...] = ()
    undecided: tuple[Change, ...] = ()
    #: Why it was not judged, or the empty string.
    not_judged: str = ""
    #: Whether changes it is about were left out by the budget, or could not be checked.
    more: bool = False

    @property
    def tried(self) -> int:
        """The number of changes it was checked under."""
        return len(self.rejected) + len(self.passed) + len(self.undecided)

    @property
    def verdict(self) -> str:
        """``teeth``, ``NO TEETH``, ``unclear`` or ``not judged``."""
        if self.not_judged:
            return "not judged"
        if self.rejected:
            return "teeth"
        few = (self.more or self.undecided) and len(self.passed) < ENOUGH
        return "NO TEETH" if self.passed and not few else "unclear"


@dataclass(frozen=True)
class TeethReport:
    """What the checks of a file did under each change to its kernels."""

    path: str
    seed: int
    #: How many changes there are, and the ones that were tried.
    possible: int
    tried: tuple[Change, ...]
    claims: tuple[ClaimTeeth, ...]
    #: Changes refused by what Loopty checks unasked: bounds, order, writes, steps.
    own_checks: tuple[Change, ...]
    #: Changes nothing rejected, though the kernel computes something else.
    blind_spots: tuple[tuple[Change, str], ...]
    #: Changes nothing rejected, and for which no input tried shows a difference.
    survived: tuple[tuple[Change, str], ...]
    #: Changed schedules that were accepted, and so keep what the kernel computes.
    accepted: tuple[Change, ...] = ()
    #: Changes under which nothing could be checked, each with the reason.
    not_tried: tuple[tuple[Change, str], ...] = ()

    @property
    def toothless(self) -> tuple[ClaimTeeth, ...]:
        """The claims and tests that rejected no change."""
        return tuple(claim for claim in self.claims if claim.verdict == "NO TEETH")

    def to_dict(self) -> dict[str, Any]:
        """The report as plain data, for ``--json``."""

        def plain(change: Change, why: str | None = None) -> dict[str, Any]:
            return {
                "owner": change.owner,
                "line": change.line,
                "what": change.what,
                "before": change.before,
                "after": change.after,
                **({} if why is None else {"why": why}),
            }

        return {
            "file": self.path,
            "seed": self.seed,
            "possible": self.possible,
            "tried": len(self.tried),
            "claims": [
                {
                    "name": claim.name,
                    "verdict": claim.verdict,
                    "why": claim.not_judged,
                    "rejected": [plain(change) for change in claim.rejected],
                    "passed": [plain(change) for change in claim.passed],
                    "undecided": [plain(change) for change in claim.undecided],
                }
                for claim in self.claims
            ],
            "own_checks": [plain(change) for change in self.own_checks],
            "blind_spots": [plain(*entry) for entry in self.blind_spots],
            "survived": [plain(*entry) for entry in self.survived],
            "accepted": [plain(change) for change in self.accepted],
            "not_tried": [plain(*entry) for entry in self.not_tried],
        }

    def __str__(self) -> str:
        name = Path(self.path).name
        if not self.possible:
            return f"{name}: no kernel to change"
        out = [f"{name}: {len(self.tried)} of {self.possible} small changes tried"]
        if len(self.tried) < self.possible:
            out[0] += f" (--budget {self.possible} tries all)"
        some_left = len(self.tried) < self.possible
        rows = [
            (claim.verdict, claim.name, _tally(claim, some_left))
            for claim in self.claims
        ]
        counted = len(self.tried) - len(self.accepted) - len(self.not_tried)
        rows.append(
            ("", "Loopty's own checks", f"rejected {len(self.own_checks)} of {counted}")
        )
        width = max(len(row[1]) for row in rows)
        out += ["", *(f"  {row[0]:<10}  {row[1]:<{width}}  {row[2]}" for row in rows)]
        if self.toothless:
            out += ["", "A claim with no teeth also holds of a wrong kernel:"]
            for claim in self.toothless:
                out.append(claim.passed[0].told(f"{claim.name} still passes"))
        for title, entries in (
            (
                "Blind spots ({}). The kernel computes something else, and nothing "
                "here rejects:",
                self.blind_spots,
            ),
            ("Survived, may be equivalent ({}). Nothing here rejects:", self.survived),
            (
                "Not counted ({}). The changed file could not be checked:",
                self.not_tried,
            ),
        ):
            if entries:
                out += ["", title.format(len(entries))]
                out += [change.told(why) for change, why in entries]
        if self.accepted:
            out += [
                "",
                f"Not counted ({len(self.accepted)}). Loopty accepts the changed "
                "schedule, which computes the same:",
                *(change.told() for change in self.accepted),
            ]
        return "\n".join(out)


def _tally(claim: ClaimTeeth, some_left: bool) -> str:
    if claim.not_judged:
        return claim.not_judged
    text = f"rejected {len(claim.rejected)} of {claim.tried}"
    if claim.undecided:
        text += f", no verdict on {len(claim.undecided)}"
    if claim.verdict == "unclear" and some_left:
        text += "; a larger --budget tries more"
    return text


def check_teeth(
    path: str | Path,
    *,
    budget: int = BUDGET,
    seed: int = 0,
    seconds: float = SECONDS,
) -> TeethReport:
    """Change the kernels and schedules of a file, and report what notices.

    At most ``budget`` changes are tried, chosen by ``seed``, each for at most
    ``seconds``. What may notice is each kernel's postcondition, each function of the
    file named ``test_*`` that takes no argument, and what Loopty checks unasked. Lean
    is not asked: a change is rejected by a counterexample or by isl.
    """
    path = Path(path).resolve()
    if budget < 1:
        raise ValueError(f"budget is a number of changes, at least 1, not {budget}")
    source = path.read_text(encoding="utf-8")
    file = outline(ast.parse(source))
    tests = [name for name in file.functions if name.startswith("test_")]
    every = [
        change for change in changes_to(source) if not change.owner.startswith("test_")
    ]
    tried = choose(every, budget, seed)
    leads = {name: file.reaches(name) for name in (*file.kernels, *file.values, *tests)}
    spec = {
        "file": str(path),
        "source": source,
        "seconds": seconds,
        "kernels": list(file.kernels),
        "tests": tests,
        "path": [
            os.fsdecode(entry) for entry in sys.path if isinstance(entry, str | bytes)
        ],
        "tasks": [
            {
                "source": change.source,
                "schedule": change.schedule,
                "kernels": [
                    name
                    for name in file.kernels
                    if change.schedule or change.owner in leads[name]
                ],
                # a step of a schedule changes no value, so no test can see it
                "tests": []
                if change.schedule
                else [name for name in tests if change.owner in leads[name]],
            }
            for change in tried
        ],
    }
    before, answers = _run(spec, seconds)
    if "import" in before:
        raise RuntimeError(
            f"{path.name} could not be checked as it is: {before['import']}"
        )
    answered = {
        change
        for change, said in zip(tried, answers, strict=True)
        if not _unchecked(said, before)
    }
    left_out = {change.owner for change in set(every) - answered if not change.schedule}
    more = {name for name in file.kernels if left_out & leads[name]} | {
        name for name in tests if left_out & leads[name]
    }
    return _report(path, seed, every, tried, before, answers, more, leads)


# {{{ what the answers say


def _report(
    path: Path,
    seed: int,
    every: list[Change],
    tried: list[Change],
    before: dict[str, Any],
    answers: list[dict[str, Any]],
    more: set[str],
    leads: dict[str, set[str]],
) -> TeethReport:
    excused: dict[str, str] = {}
    lists: dict[str, dict[str, list[Change]]] = {}
    posts = {f"{name}'s postcondition": name for name in before["posts"]}
    for title, name in posts.items():
        outcome = _post_outcome(before["posts"][name])
        if outcome == "rejected":
            excused[title] = "it fails before anything is changed"
        elif outcome == "undecided":
            excused[title] = "nothing here decides it without Lean"
    for name, why in before["tests"].items():
        if why:
            excused[name] = {
                "takes arguments": "it takes arguments",
                "skipped": "it is skipped",
            }.get(why, "it fails before anything is changed")
    for name, why in before["unread"].items():
        excused[name] = f"Loopty cannot read the kernel: {why}"
    for title in (*before["unread"], *posts, *before["tests"]):
        lists[title] = {"rejected": [], "passed": [], "undecided": []}

    own, blind, survived, accepted, not_tried = [], [], [], [], []
    for change, said in zip(tried, answers, strict=True):
        if "error" in said:
            not_tried.append((change, said["error"]))
            continue
        if why := _newly_unread(said, before):
            not_tried.append((change, f"Loopty cannot read the kernel: {why}"))
            continue
        refuted = said.get("refused") or any(
            status == "refuted" and before["facts"].get(key, [""])[0] != "refuted"
            for key, (status, _statement) in said["facts"].items()
        )
        rejected = False
        compared = said.get("compared", {})
        outcomes = {
            title: (_post_outcome(rows), compared.get(name))
            for title, name in posts.items()
            if (rows := said["posts"].get(name))
        } | {
            name: (
                "undecided" if why == "skipped" else ("rejected" if why else "passed"),
                # only kernels the test runs can be wrong for it
                _worst({k: v for k, v in compared.items() if k in leads[name]}),
            )
            for name, why in said["tests"].items()
        }
        for title, (outcome, seen) in outcomes.items():
            # a step of a schedule changes no value, so no claim has to see it, and a
            # kernel Loopty refuses is to the credit of Loopty's own checks: a test
            # that only runs the kernel fails there too, on an index past the end
            if title in excused or change.schedule or refuted:
                continue
            if outcome == "passed":
                outcome = _held_against(seen)
            if outcome == "rejected":
                rejected = True
            if outcome:
                lists[title][outcome].append(change)
        if refuted:
            own.append(change)
        elif not rejected:
            _sort_out(change, said, before, blind, survived, accepted, not_tried)
    return TeethReport(
        path=str(path),
        seed=seed,
        possible=len(every),
        tried=tuple(tried),
        claims=tuple(
            ClaimTeeth(title, not_judged=excused[title])
            if title in excused
            else _judged(title, kept, more=posts.get(title, title) in more)
            for title, kept in lists.items()
        ),
        own_checks=tuple(own),
        blind_spots=tuple(blind),
        survived=tuple(survived),
        accepted=tuple(accepted),
        not_tried=tuple(not_tried),
    )


def _newly_unread(said: dict[str, Any], before: dict[str, Any]) -> str:
    """Why Loopty cannot read a kernel that it could read before the change."""
    for name, why in said["unread"].items():
        if name not in before["unread"]:
            return why
    return ""


def _unchecked(said: dict[str, Any], before: dict[str, Any]) -> bool:
    return "error" in said or bool(_newly_unread(said, before))


def _sort_out(
    change: Change,
    said: dict[str, Any],
    before: dict[str, Any],
    blind: list,
    survived: list,
    accepted: list,
    not_tried: list,
) -> None:
    """Put a change that nothing rejected where it belongs."""
    if "import" in said:
        not_tried.append((change, said["import"]))
    elif said["unread"]:
        why = next(iter(said["unread"].values()))
        not_tried.append((change, f"Loopty cannot read the kernel: {why}"))
    elif change.schedule:
        open_now = [
            statement
            for key, (status, statement) in said["facts"].items()
            if status == "assumed" and key not in before["facts"]
        ]
        if open_now:
            survived.append((change, f"not decided: {open_now[0]}"))
        else:
            accepted.append(change)
    else:
        nothing = {"differs": None, "why": "nothing to compare"}
        seen = _worst(said["compared"]) or nothing
        (blind if seen["differs"] else survived).append((change, seen["why"]))


def _worst(compared: dict[str, Any]) -> dict[str, Any] | None:
    """Of several compared kernels, one that differs, or else one not compared."""
    order = {True: 0, None: 1, False: 2}
    return min(compared.values(), key=lambda seen: order[seen["differs"]], default=None)


def _held_against(seen: dict[str, Any] | None) -> str:
    """How a change that a claim let pass counts: only a wrong kernel is its fault."""
    if seen is None or seen["differs"] is None:
        return "undecided"
    return "passed" if seen["differs"] else ""


def _post_outcome(rows: dict[str, list[str]]) -> str:
    """What the rows of one postcondition say together."""
    statuses = {status for status, _why in rows.values()}
    if "refuted" in statuses:
        return "rejected"
    return "passed" if statuses - {"assumed"} else "undecided"


def _judged(name: str, lists: dict[str, list[Change]], *, more: bool) -> ClaimTeeth:
    kept = {outcome: tuple(changes) for outcome, changes in lists.items()}
    nothing = "no change tried gives a wrong kernel it is about"
    why = "" if any(kept.values()) else nothing
    return ClaimTeeth(name, **kept, not_judged=why, more=more)


# }}}


# {{{ the child process


def _run(
    spec: dict[str, Any], seconds: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """What the file says as it is, and under each change.

    The child is started again past a change that never ends or that crashes it.
    """
    answers: list[dict[str, Any]] = []
    before: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="loopty-teeth-") as scratch:
        spec_path = Path(scratch) / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        # a changed kernel leaves nothing in the caches of the user
        caches = {
            name: str(Path(scratch) / name.lower())
            for name in (
                "LOOPTY_CACHE_DIR",
                "LOOPTY_BUILD_CACHE",
                "LOOPTY_TUNE_CACHE_DIR",
            )
        }
        while not before or len(answers) < len(spec["tasks"]):
            before = _follow(spec_path, caches, answers, len(spec["tasks"]), seconds)
    return before, answers


def _follow(
    spec_path: Path,
    caches: dict[str, str],
    answers: list[dict[str, Any]],
    tasks: int,
    seconds: float,
) -> dict[str, Any]:
    """Add what one child says to ``answers``, up to a task it does not answer."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "loopty.verify.teeth._worker",
            str(spec_path),
            str(len(answers)),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, **caches},
        start_new_session=os.name != "nt",
    )
    lines: queue.Queue[str | None] = queue.Queue()
    complaints: list[str] = []

    def read() -> None:
        for line in child.stdout:
            lines.put(line)
        lines.put(None)

    def read_complaints() -> None:
        for line in child.stderr:
            complaints.append(line)
            del complaints[:-20]

    readers = [
        threading.Thread(target=it, daemon=True) for it in (read, read_complaints)
    ]
    for reader in readers:
        reader.start()
    before: dict[str, Any] = {}
    try:
        while not before or len(answers) < tasks:
            limit = seconds if before else _START_SECONDS
            try:
                line = lines.get(timeout=limit)
            except queue.Empty:
                if not before:
                    raise RuntimeError(
                        f"the file could not be checked in {limit:g} seconds"
                    ) from None
                answers.append({"error": f"it was stopped after {limit:g} seconds"})
                break
            if line is None:
                child.wait()
                readers[1].join(timeout=5)
                last = complaints[-1].strip() if complaints else "no message"
                if not before:
                    raise RuntimeError(f"the process that checks it ended: {last}")
                ended = f"its process ended with {child.returncode}: {last}"
                answers.append({"error": ended})
                break
            if before:
                answers.append(json.loads(line))
            else:
                before = json.loads(line)
    finally:
        _end(child)
    return before


def _end(child: subprocess.Popen) -> None:
    """Stop the child, and on a system with process groups whatever it started."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if os.name == "nt":
            child.kill()
        else:
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


# }}}

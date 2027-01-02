"""The ``loopty`` command.

Verbs:
- ``loopty run FILE``: imports the file, lowers its kernels through loopy, runs
  them on the requested target, and compares against the native numpy run.
- ``loopty check FILE``: alias of ``lanky check FILE``.
- ``loopty migrate FILE``: lifts a legacy Loopy/OpenCL/CUDA/Python/Julia kernel
  into verified Loopty.
- ``loopty roofline FILE``: offline 3-layer hardware-pipe roofline analysis.
- ``loopty calibrate``: portable hardware microbench calibration probes.
- ``loopty doctor``: tries the compilers and OpenCL devices here for known faults.
- ``loopty skill [--zen]``: prints the bundled ``idiomatic-loopty`` agent skill
  (or The Zen of Loopty).
- ``loopty install-skill``: installs the bundled skill for coding agents.

``RunVerb`` is registered under ``lanky.verbs`` so ``lanky run`` and
``loopty run`` stay one implementation.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

from loopty import __version__

__all__ = [
    "RunVerb",
    "build_parser",
    "cache",
    "calibrate",
    "check",
    "collect",
    "doctor",
    "example_inputs",
    "install_skill",
    "main",
    "migrate",
    "roofline",
    "select_inputs",
    "skill",
    "version_line",
]

REPO_URL = "https://github.com/xywei/loopty"
EXAMPLE_FUNCTION = "example_inputs"
DUPLICATE_CLAIMS = "duplicate_claims"
REFUSED_CLAIMS = "refused_claims"
_EXPLAINING = ("counterexample", "witness", "reason")


def collect(module: Any, new_objects: list) -> tuple[list, list]:
    """The schedules and kernels of a checked module, in a stable order."""
    import inspect
    import types

    from loopty.ir.term import Term
    from loopty.schedule import Schedule

    schedules: list = []
    kernels: list = []
    seen: set[int] = set()
    missing = object()

    def consider(obj: Any) -> None:
        if id(obj) in seen or isinstance(obj, type | types.ModuleType):
            return
        if isinstance(obj, Schedule):
            seen.add(id(obj))
            schedules.append(obj)
        elif isinstance(obj, Term) or (
            hasattr(obj, "trace")
            and inspect.getattr_static(obj, "term", missing) is not missing
        ):
            seen.add(id(obj))
            kernels.append(obj)

    for obj in new_objects:
        consider(obj)
    for name in getattr(module, "__dict__", {}):
        if not name.startswith("_"):
            consider(getattr(module, name))
    return schedules, kernels


def example_inputs(module: Any, name: str) -> dict[str, Any] | None:
    """The inputs a module offers for one object, or ``None``."""
    factory = getattr(module, EXAMPLE_FUNCTION, None)
    if factory is None:
        return None
    inputs = factory()
    if not isinstance(inputs, dict):
        raise TypeError(f"{EXAMPLE_FUNCTION}() must return a dictionary")
    return select_inputs(inputs, name)


def select_inputs(inputs: dict[str, Any], name: str) -> dict[str, Any] | None:
    """The part of what ``example_inputs()`` returned that is for ``name``."""
    chosen = inputs.get(name)
    if isinstance(chosen, dict):
        return dict(chosen)
    if any(isinstance(value, dict) for value in inputs.values()):
        return None
    return dict(inputs)


def _name_of(obj: Any) -> str:
    name = getattr(obj, "__name__", None)
    if isinstance(name, str):
        return name
    return getattr(getattr(obj, "term", obj), "name", repr(obj))


def _function_parameter(kernel: Any) -> str | None:
    try:
        if not hasattr(kernel, "arg_types"):
            return None
        from loopty.ir.calls import takes_a_function

        return takes_a_function(kernel)
    except Exception:  # noqa: BLE001
        return None


def _retargeted(schedules: list, target: str) -> tuple[list, int]:
    """Rebuild every schedule for ``target``, keeping the ones that survive."""
    from loopty.backends.protocol import get_backend
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    backend = get_backend(target)
    out: list = []
    failures = 0
    for schedule in schedules:
        if schedule.target == target:
            out.append(schedule)
            continue
        try:
            if backend.caps.requires_queue:
                avail, reason = backend.is_available()
                if not avail:
                    raise ImportError(reason)
            out.append(schedule.retarget(target))
        except (
            UnbuildableSchedule,
            IllegalCast,
            TypeError,
            ValueError,
            ImportError,
        ) as exc:
            print(
                f"cannot retarget {_name_of(schedule)} {schedule!r} to {target}: "
                f"{type(exc).__name__}: {exc}"
            )
            failures += 1
    return out, failures


def _kernel_of(schedule: Any) -> Any:
    """The kernel, program or term a schedule is of, through any schedule of it."""
    from loopty.schedule import Schedule

    source = schedule.source
    while isinstance(source, Schedule):
        source = source.source
    return source


def _native(schedule: Any) -> Any:
    source = _kernel_of(schedule)
    return source if callable(source) else None


def _claim_record(fact: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "statement": fact.statement,
        "status": fact.status.value,
        "decided_by": fact.decided_by,
    }
    for key in _EXPLAINING:
        val = fact.provenance.get(key)
        if val is not None and val != {} and val != "":
            record[key] = val
    return record


def _tried(schedule: Any, fact: Any) -> Any:
    facts = getattr(_kernel_of(schedule), "facts", None)
    if not callable(facts):
        return fact
    try:
        return next((own for own in facts() if own.id == fact.id), fact)
    except Exception:  # noqa: BLE001
        return fact


class _Claims:
    """The ledger of one ``loopty run``, tracking which kernel owns each fact id."""

    def __init__(self, ledger: Any) -> None:
        self.ledger = ledger
        self._kernels: dict[str, list[int]] = {}
        self._runs: dict[str, int] = {}
        self.refused: dict[str, list[Any]] = {}
        self.by_name: set[str] = set()

    def add(self, fact: Any, schedule: Any) -> None:
        if not self._another(fact, schedule) and fact.id not in self.ledger:
            self.ledger.add(fact)

    def add_run(self, fact: Any, schedule: Any) -> Any:
        if self._another(fact, schedule):
            return fact
        count = self._runs[fact.id] = self._runs.get(fact.id, 0) + 1
        if count > 1:
            fact = dataclasses.replace(fact, id=f"{fact.id}#{count}")
        self.ledger.add(fact)
        return fact

    def _another(self, fact: Any, schedule: Any) -> bool:
        from loopty.schedule import definition_of

        kid = id(_kernel_of(schedule))
        kernels = self._kernels.get(fact.id)
        if kernels is None:
            self._kernels[fact.id] = [kid]
            if definition_of(schedule, schedule.term)["line"] is None:
                self.by_name.add(fact.id)
            return False
        if kernels[0] == kid:
            return False
        if kid not in kernels:
            kernels.append(kid)
            kept = self.ledger[fact.id]
            self.ledger.add(
                kept.with_status(
                    kept.status,
                    **{
                        DUPLICATE_CLAIMS: [
                            *kept.provenance.get(DUPLICATE_CLAIMS, ()),
                            fact.statement,
                        ],
                        REFUSED_CLAIMS: [
                            *kept.provenance.get(REFUSED_CLAIMS, ()),
                            _claim_record(fact),
                        ],
                    },
                )
            )
            self.refused.setdefault(fact.id, []).append(fact)
        return True


def _report_duplicates(claims: _Claims) -> bool:
    """Print the ``DUPLICATE`` block for duplicate fact ids; return if any exist."""
    from lanky.cli import refutation_lines
    from lanky.ledger import Status

    duplicated = [f for f in claims.ledger if f.provenance.get(DUPLICATE_CLAIMS)]
    by_owner: dict[str, list[Any]] = {}
    for fact in duplicated:
        by_owner.setdefault(fact.owner, []).append(fact)
    for owner, facts in by_owner.items():
        first = facts[0]
        print()
        if len(facts) == 1:
            count = len(first.provenance[DUPLICATE_CLAIMS]) + 1
            print(
                f"DUPLICATE {owner} at {first.where}: "
                f"{count} claims have the id {first.id}"
            )
            indent = "  "
        else:
            print(
                f"DUPLICATE {owner} at {first.where}: "
                f"several claims have each of the {len(facts)} ids below"
            )
            indent = "    "
        for fact in facts:
            if len(facts) > 1:
                print(f"  {fact.id}")
            print(f"{indent}in the table: {fact.statement}")
            for claim in claims.refused[fact.id]:
                if claim.status is not Status.REFUTED:
                    print(f"{indent}not in the table: {claim.statement}")
                else:
                    print(f"{indent}not in the table, refuted: {claim.statement}")
                    for line in refutation_lines(claim):
                        print(f"{indent}  {line}")
        if any(f.id not in claims.by_name for f in facts):
            print(
                "  each kernel needs an id of its own: a definition of its own, "
                "or a __qualname__ of its own before it is decorated"
            )
        if any(f.id in claims.by_name for f in facts):
            print(
                "  each kernel needs an id of its own: one with no definition to "
                "name, such as a term, is named by its name, and needs a name of "
                "its own"
            )
    return bool(duplicated)


class RunVerb:
    """The ``run`` subcommand, registered with lanky under ``lanky.verbs``."""

    name = "run"
    help = "lower a file's kernels through loopy and run them"

    def add_arguments(self, parser: argparse.ArgumentParser, /) -> None:
        parser.add_argument("file", help="the Python file to run")
        parser.add_argument(
            "--target",
            default=None,
            choices=("c", "opencl"),
            help=(
                "the loopy target to compile for; retargets every schedule in "
                "the file, re-checking its casts (default: each schedule's own "
                "target, and 'c' for an unscheduled kernel)"
            ),
        )
        parser.add_argument(
            "--emit-code",
            action="store_true",
            help="print the generated code before running",
        )
        parser.add_argument(
            "--json", dest="json_out", metavar="OUT", help="write the ledger as JSON"
        )
        parser.add_argument(
            "--show-lean",
            nargs="?",
            const="",
            default=None,
            metavar="TEXT",
            help=(
                "print the Lean of every row that has some, or of the rows whose "
                "owner, id or statement contains TEXT"
            ),
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            help=(
                "also print the figures each run measured, and name each cast "
                "Lean was not asked about, and why"
            ),
        )

        parser.add_argument(
            "--only",
            default=None,
            metavar="PREFIX",
            help="run only the kernels and schedules whose name starts with PREFIX",
        )

    def run(self, args: Any, /) -> int:
        from lanky.check import import_path
        from lanky.cli import refutation_lines, report_raised
        from lanky.ledger import Ledger, Status
        from lanky.plugins import registry

        from loopty.backends.executor import LoopyExecutor, differences, emit_code
        from loopty.backends.protocol import get_backend
        from loopty.ir.trace import TraceError
        from loopty.schedule import Schedule, definition_of
        from loopty.verify.obligations import prove
        from loopty.verify.oracle import IslOracle
        from loopty.verify.rewriting import KIND as REWRITE
        from loopty.verify.typing import layout_facts

        target = getattr(args, "target", None)
        before = len(registry.objects)
        module = import_path(args.file)
        schedules, kernels = collect(module, registry.objects[before:])
        left_out: list[str] = []
        if (only := getattr(args, "only", None)) is not None:
            names = list(dict.fromkeys(map(_name_of, [*schedules, *kernels])))
            left_out = [name for name in names if not (only and name.startswith(only))]
            if len(left_out) == len(names):
                print(
                    f"loopty run: {args.file} has no kernel whose name starts with "
                    f"{only!r}; it has {', '.join(names) or 'no kernels at all'}"
                )
                return 2
            schedules = [s for s in schedules if _name_of(s) not in left_out]
            kernels = [k for k in kernels if _name_of(k) not in left_out]

        scheduled = {id(_kernel_of(s)) for s in schedules}
        unscheduled = 0
        for kernel in kernels:
            if id(kernel) in scheduled:
                continue
            if (fn_param := _function_parameter(kernel)) is not None:
                print(
                    f"{_name_of(kernel)}: takes the function {fn_param}, "
                    "so it is compiled where a kernel calls it, inlined"
                )
                continue
            try:
                eff_target = target or "c"
                backend = get_backend(eff_target)
                if backend.caps.requires_queue:
                    avail, reason = backend.is_available()
                    if not avail:
                        raise ImportError(reason)
                schedules.append(Schedule(kernel, target=eff_target))
            except (TypeError, ValueError, ImportError, TraceError) as exc:
                print(
                    f"cannot schedule {_name_of(kernel)} for {target or 'c'}: "
                    f"{type(exc).__name__}: {exc}"
                )
                unscheduled += 1

        schedules, refused = (
            _retargeted(schedules, target) if target is not None else (schedules, 0)
        )
        failures = unscheduled + refused
        executor, oracle, ledger = LoopyExecutor(target=target), IslOracle(), Ledger()
        claims = _Claims(ledger)
        verbose = getattr(args, "verbose", False)

        for schedule in schedules:
            name = _name_of(schedule)
            print(f"{name}: {schedule!r}")
            facts = schedule.facts()
            for fact in facts:
                claims.add(fact, schedule)
            resting = {fid for f in facts for fid in f.rests_on}
            for fact in layout_facts(
                schedule.term, **definition_of(schedule, schedule.term)
            ):
                if fact.id in resting:
                    fact = (
                        (oracle.establish(fact) or fact)
                        if oracle.can_establish(fact)
                        else _tried(schedule, fact)
                    )
                    claims.add(fact, schedule)
            ok, reason = schedule.buildable
            if not ok:
                print(f"  not buildable for the {schedule.target} target: {reason}")
                continue
            sched_backend = get_backend(schedule.target)
            if sched_backend.caps.requires_queue:
                avail, avail_reason = sched_backend.is_available()
                if not avail:
                    if args.emit_code:
                        try:
                            print(emit_code(schedule))
                        except Exception as exc:  # noqa: BLE001
                            print(f"  {type(exc).__name__}: {exc}")
                            failures += 1
                            continue
                    print(
                        f"  not run here: {avail_reason}; "
                        "its facts are checked all the same"
                    )
                    continue
            try:
                if args.emit_code:
                    print(emit_code(schedule))
                inputs = schedule.examples or example_inputs(module, name)
                if inputs is None:
                    print(f"  no example inputs for {name}; add {EXAMPLE_FUNCTION}()")
                    continue
                if (native := _native(schedule)) is None:
                    executor.run(schedule, **inputs)
                    print(f"  ran {name} on the {schedule.target} target")
                    continue
                fact = executor.differential(native, schedule, inputs)
            except Exception as exc:  # noqa: BLE001
                print(f"  {type(exc).__name__}: {exc}")
                failures += 1
                continue
            fact = claims.add_run(fact, schedule)
            for line in differences(fact, verbose=verbose):
                print(f"  {line}")

        for fact in list(ledger):
            if (fact.decided_by == "isl" or fact.kind == REWRITE) and callable(
                getattr(fact.term, "lean_obligation", None)
            ):
                ledger.add(prove(fact))

        if len(ledger):
            print()
            print(_rendered(ledger))
        report_proved, report_unproved, report_lean = _lean_reports()
        if report_proved is not None:
            report_proved(ledger)
            if (report_missing := _missing_report()) is not None:
                report_missing(ledger)
            report_unproved(ledger, verbose=verbose)
        report_raised(ledger)
        if (
            show_lean := getattr(args, "show_lean", None)
        ) is not None and report_lean is not None:
            report_lean(ledger, show_lean)
        if args.json_out:
            Path(args.json_out).write_text(ledger.to_json(), encoding="utf-8")
        duplicated = _report_duplicates(claims)
        refuted = ledger.by_status(Status.REFUTED)
        if refuted:
            print()
        for fact in refuted:
            print(f"REFUTED {fact.owner} at {fact.where}: {fact.statement}")
            for line in refutation_lines(fact):
                print(f"  {line}")
        if left_out:
            print()
            print(f"--only left out: {', '.join(left_out)}")
        return 1 if refuted or failures or duplicated else 0

    __call__ = run


def _lean_reports() -> tuple[Any, Any, Any]:
    try:
        from lanky.cli import report_lean, report_proved, report_unproved

        return report_proved, report_unproved, report_lean
    except ImportError:
        return None, None, None


def _missing_report() -> Any:
    try:
        from lanky.cli import report_missing

        return report_missing
    except ImportError:
        return None


def _rendered(ledger: Any) -> str:
    try:
        from lanky.cli import terminal_columns

        return ledger.render(columns=terminal_columns())
    except ImportError:
        return ledger.render()


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for the ``loopty`` command."""
    parser = argparse.ArgumentParser(
        prog="loopty",
        description=(
            "loopy, with types: a typed polyhedral layer over loopy.\n\n"
            "Coding agents & developers: run `loopty skill` (or read "
            "`loopty.skill_path()`) for the idiomatic Loopty playbook, or "
            "`loopty install-skill --global` to install it for your agent."
        ),
        epilog=REPO_URL,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version, and the loopy it runs on, and exit",
    )
    verbs = parser.add_subparsers(dest="verb")

    run_verb = RunVerb()
    run_verb.add_arguments(verbs.add_parser(run_verb.name, help=run_verb.help))

    check_p = verbs.add_parser(
        "check", help="check a file's obligations (an alias of 'lanky check')"
    )
    check_p.add_argument("file", help="the Python file to check")
    check_p.add_argument(
        "--table",
        action="store_true",
        help="print a table of all facts and who decided them",
    )
    check_p.add_argument("--json", dest="json_out", help="write the ledger as JSON")
    check_p.add_argument(
        "--verbose", action="store_true", help="say why an oracle was skipped"
    )
    check_p.add_argument(
        "--only",
        default=None,
        metavar="PREFIX",
        help="check only the kernels and claims whose name starts with PREFIX, and "
        "what they use (as lanky check does)",
    )
    check_p.add_argument(
        "--report",
        choices=("json",),
        default=None,
        help="print what checking each kernel and claim cost, as JSON and nothing "
        "else (as lanky check does)",
    )
    for flag, help_s in (
        (
            "--show-lean",
            "print the Lean of every row that has some (as lanky check does)",
        ),
        (
            "--proofs",
            "print the proof lanky found of each proved claim, "
            "in Python (as lanky check does)",
        ),
        (
            "--steps",
            "print the outline of each proof, as written or as "
            "lanky found it (as lanky check does)",
        ),
    ):
        check_p.add_argument(
            flag, nargs="?", const="", default=None, metavar="TEXT", help=help_s
        )

    mig_p = verbs.add_parser(
        "migrate",
        help=(
            "lift a legacy Loopy, OpenCL/CUDA, NumPy/SciPy/JAX/Numba/Cython, "
            "or Julia kernel into verified Loopty"
        ),
    )
    mig_p.add_argument(
        "file", help="path to a .cl, .cu, .py, .pyx, or .jl legacy source file"
    )
    mig_p.add_argument(
        "--kind",
        choices=(
            "auto",
            "opencl",
            "cuda",
            "loopy",
            "numpy",
            "scipy",
            "jax",
            "numba",
            "cython",
            "julia",
        ),
        default="auto",
        help="legacy source kind (default: auto-detected from file extension/content)",
    )
    mig_p.add_argument(
        "--kernel-name",
        default=None,
        help="specific kernel name to lift when the file defines multiple kernels",
    )
    mig_p.add_argument(
        "--verify",
        action="store_true",
        help="run the zero-trust verification oracle and emit a MigrationCertificate",
    )
    mig_p.add_argument(
        "--output",
        default=None,
        help="write the generated Loopty Python module to this path",
    )
    mig_p.add_argument(
        "--report",
        default=None,
        help="write the Markdown MigrationCertificate to this path (implies --verify)",
    )
    mig_p.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="write the JSON MigrationCertificate to this path (implies --verify)",
    )

    roof_p = verbs.add_parser(
        "roofline",
        help=(
            "run offline 3-layer hardware-pipe roofline analysis on a "
            "Loopty kernel file"
        ),
    )
    roof_p.add_argument(
        "file", help="the Python file containing Loopty kernels or schedules"
    )
    roof_p.add_argument(
        "--kernel",
        default=None,
        metavar="NAME",
        help="analyze only the named kernel or schedule",
    )
    roof_p.add_argument(
        "--profile",
        default=None,
        metavar="NAME_OR_JSON",
        help=(
            "hardware profile preset name (e.g. hopper_gpu, generic_gpu, cpu, "
            "avx512_cpu, wasm_relaxed_simd, wasm_simd128) or path to a saved "
            "CalibratedDevice JSON profile (default: inferred)"
        ),
    )
    roof_p.add_argument(
        "--shapes",
        default=None,
        metavar="K=V,...",
        help="comma-separated symbolic dimension bindings, e.g. M=1024,N=1024,K=1024",
    )
    roof_p.add_argument(
        "--suggest",
        action="store_true",
        help="also discover and report polyhedral/hardware optimization opportunities",
    )
    roof_p.add_argument(
        "--json",
        dest="json_out",
        default=None,
        metavar="OUT",
        help="write the roofline analysis (and suggestions if --suggest) as JSON",
    )

    cal_p = verbs.add_parser(
        "calibrate",
        help=(
            "run portable hardware microbench probes to measure rooflines, "
            "cache hierarchy, latency, and topology"
        ),
    )
    cal_p.add_argument(
        "--target",
        default="c",
        choices=("c", "opencl", "cuda", "wasm", "wasm_relaxed_simd"),
        help="target backend to calibrate (default: c)",
    )
    cal_p.add_argument(
        "--suite",
        default="full",
        choices=("standard", "full"),
        help=(
            "probe suite: 'standard' (< 1 s core roofline) or 'full' "
            "(~2-3 s multi-precision, cache sweep, latency, H2D/D2H, "
            "topology; default: full)"
        ),
    )
    cal_p.add_argument(
        "--save",
        default=None,
        metavar="PATH",
        help="write the neutral portable CalibratedDevice JSON profile to PATH",
    )
    cal_p.add_argument(
        "--json",
        action="store_true",
        help="print the neutral CalibratedDevice JSON profile to stdout",
    )
    cal_p.add_argument(
        "--force",
        action="store_true",
        help="bypass cached device profile and re-measure live",
    )
    cal_p.add_argument(
        "--no-cache",
        action="store_true",
        help="do not read or write the local profile cache",
    )

    doctor_p = verbs.add_parser(
        "doctor",
        help="do the compilers and OpenCL devices here give right numbers?",
        description=(
            "Tries small programs with known answers on each C compiler, WebAssembly "
            "toolchain and OpenCL device here. The exit code is 1 if one gives wrong "
            "numbers and loopty cannot avoid it, or a random kernel comes out wrong."
        ),
    )
    doctor_p.add_argument("--json", action="store_true", help="print JSON")
    doctor_p.add_argument(
        "--minutes",
        type=float,
        default=0.0,
        help="also compare random kernels on all of them for this long",
    )

    skill_p = verbs.add_parser(
        "skill",
        help="print bundled Loopty skills (idiomatic-loopty / loopty-contributor)",
    )
    skill_p.add_argument(
        "--zen",
        action="store_true",
        help="print The Zen of Loopty (zen.md) instead of SKILL.md",
    )
    skill_p.add_argument(
        "--contributor",
        action="store_true",
        help="print the loopty-contributor skill instead of idiomatic-loopty",
    )
    skill_p.add_argument(
        "--checklist",
        action="store_true",
        help="print the loopty-contributor checklist & PR/issue templates",
    )

    inst_p = verbs.add_parser(
        "install-skill",
        help="install bundled Loopty skills for coding agents",
    )
    scope_group = inst_p.add_mutually_exclusive_group()
    scope_group.add_argument(
        "--global",
        dest="global_install",
        action="store_true",
        help=(
            "install globally into user agent skill directories "
            "(~/.gemini/config/skills, ~/.agents/skills, ~/.claude/skills)"
        ),
    )
    scope_group.add_argument(
        "--project",
        dest="project_install",
        action="store_true",
        help=(
            "install into the current project (default: "
            "./.agents/skills/idiomatic-loopty/)"
        ),
    )
    inst_p.add_argument(
        "--agent",
        default="all",
        choices=("all", "agy", "claude", "codex", "opencode"),
        help="target coding agent directory layout (default: all)",
    )
    inst_p.add_argument(
        "--skill",
        default="all",
        choices=("all", "idiomatic-loopty", "loopty-contributor"),
        help="bundled skill to install (default: all)",
    )
    inst_p.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing skill files if their contents differ",
    )

    cache_p = verbs.add_parser(
        "cache",
        help="inspect or clear Loopty's persistent on-disk cache",
    )
    cache_sub = cache_p.add_subparsers(dest="cache_action")
    cache_stats_p = cache_sub.add_parser(
        "stats", help="show persistent disk cache location, sizes, and entry counts"
    )
    cache_stats_p.add_argument(
        "--json", action="store_true", help="print stats as JSON"
    )
    cache_clear_p = cache_sub.add_parser(
        "clear", help="remove cached binaries, emitted code, ISL verdicts, and builds"
    )
    cache_clear_p.add_argument(
        "--tier",
        action="append",
        choices=(
            "builds", "native_libs", "emitted_code", "isl_verdicts",
            "checked_kernels", "compiler_checks",
        ),
        default=None,
        help="specific tier(s) to clear (repeatable; default: all tiers)",
    )
    cache_clear_p.add_argument(
        "--json", action="store_true", help="print clear summary as JSON"
    )
    from loopty.backends.aot.wheel import _register_cli_subparser

    _register_cli_subparser(verbs)
    return parser


def _annotation_uses_scratch(node: Any) -> bool:
    """Return whether an AST parameter annotation references ``Scratch[...]``."""
    import ast

    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            val = sub.value
            if (isinstance(val, ast.Name) and val.id == "Scratch") or (
                isinstance(val, ast.Attribute) and val.attr == "Scratch"
            ):
                return True
    return False


def _is_non_empty_glue(node: Any) -> bool:
    """Return whether an ``entry_glue=`` keyword value is non-empty."""
    import ast

    if isinstance(node, ast.Constant):
        if node.value is None:
            return False
        if isinstance(node.value, str):
            return bool(node.value.strip())
        return bool(node.value)
    if isinstance(node, ast.JoinedStr):
        return any(
            not isinstance(part, ast.Constant)
            or (isinstance(part.value, str) and bool(part.value.strip()))
            for part in node.values
        )
    return True


def _idiom_hints(path: Path) -> list[str]:
    """Scan a Python source file for classic anti-patterns from ``docs/zen.md``."""
    import ast

    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []

    findings: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            params = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                params.append(node.args.vararg)
            if node.args.kwarg is not None:
                params.append(node.args.kwarg)
            for arg in params:
                if _annotation_uses_scratch(arg.annotation):
                    lineno = getattr(arg, "lineno", node.lineno)
                    findings.append(
                        (
                            lineno,
                            f"[idiom] {path.name}:{lineno}: parameter {arg.arg!r} "
                            "uses retired Scratch[...]; declare kernel-local "
                            "arrays in the body (`name: Arr[...]`) instead "
                            "(see `loopty skill` / docs/zen.md).",
                        )
                    )
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "entry_glue" and _is_non_empty_glue(kw.value):
                    lineno = getattr(kw, "lineno", node.lineno)
                    findings.append(
                        (
                            lineno,
                            f"[idiom] {path.name}:{lineno}: non-empty entry_glue= "
                            "detected; compose stages in @kernel and compile via "
                            "Schedule.compile / Schedule.build_aot instead of "
                            "hand-written C glue (see `loopty skill` / docs/zen.md).",
                        )
                    )
    findings.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in findings]


def check(args: Any) -> int:
    """Run ``lanky check`` on the file, so that one ledger covers both halves."""
    from lanky.cli import CheckVerb

    only, report = getattr(args, "only", None), getattr(args, "report", None)
    for flag, value in (("--only", only), ("--report", report)):
        if value is not None and not _lanky_takes(flag):
            print(
                f"loopty check: {flag} needs a newer Lanky than the one installed; "
                "upgrade it with: pip install --upgrade lanky"
            )
            return 2
    code = CheckVerb().run(
        argparse.Namespace(
            file=args.file,
            table=getattr(args, "table", False),
            json=getattr(args, "json_out", None),
            verbose=getattr(args, "verbose", False),
            show_lean=getattr(args, "show_lean", None),
            proofs=getattr(args, "proofs", None),
            steps=getattr(args, "steps", None),
            only=only,
            report=report,
        )
    )
    for hint in _idiom_hints(Path(args.file)):
        # the report is the only thing on standard output
        print(hint, file=sys.stderr if report is not None else None)
    return code


def _lanky_takes(flag: str) -> bool:
    """Whether the ``lanky check`` installed here has ``flag``."""
    from lanky.cli import CheckVerb

    parser = argparse.ArgumentParser(add_help=False)
    CheckVerb().add_arguments(parser)
    return flag in parser._option_string_actions


def version_line() -> str:
    """What ``loopty --version`` prints: loopty's version and the loopy it runs on."""
    try:
        from loopty.verify.named import describe
    except ImportError as exc:
        return f"loopty {__version__}\n{exc}"
    return f"loopty {__version__} on {describe()}"


def _load_loopy_from_py(path: Path, kernel_name: str | None) -> Any:
    """Import a Python file and locate a Loopy ``TranslationUnit`` or ``LoopKernel``."""
    import importlib.util

    import loopy as lp

    spec = importlib.util.spec_from_file_location("_loopty_migrate_src", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Python file {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    loopy_types = lp.TranslationUnit | lp.LoopKernel
    candidates = [
        v
        for k, v in vars(module).items()
        if not k.startswith("_") and isinstance(v, loopy_types)
    ]
    if not candidates:
        for fn_name in ("make_kernel", "build_kernel", "kernel"):
            if callable(fn := getattr(module, fn_name, None)) and isinstance(
                prod := fn(), loopy_types
            ):
                candidates.append(prod)
                break
    if not candidates:
        raise ValueError(f"no loopy.TranslationUnit or LoopKernel found in {path}")
    if kernel_name is not None:
        for cand in candidates:
            entry = getattr(cand, "default_entrypoint", cand)
            if entry.name == kernel_name or (
                isinstance(cand, lp.TranslationUnit)
                and kernel_name in cand.callables_table
            ):
                return cand
    return candidates[0]


_EXT_MIGRATE_KIND = {
    ".cl": "opencl",
    ".ocl": "opencl",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".pyx": "cython",
    ".pxd": "cython",
    ".jl": "julia",
}


def _detect_migrate_kind(path: Path) -> str:
    """Auto-detect legacy source kind from extension and file contents."""
    ext = path.suffix.lower()
    if ext in _EXT_MIGRATE_KIND:
        return _EXT_MIGRATE_KIND[ext]
    raw = path.read_text(encoding="utf-8")
    if ext == ".py":
        for kind, markers in (
            ("loopy", ("import loopy", "from loopy", "lp.make_kernel")),
            ("numba", ("import numba", "from numba", "@njit", "@cuda.jit")),
            ("jax", ("import jax", "from jax", "jnp.")),
            ("scipy", ("import scipy", "from scipy")),
        ):
            if any(m in raw for m in markers):
                return kind
        return "numpy"
    for kind, markers in (
        ("cuda", ("__global__",)),
        ("opencl", ("__kernel", "kernel void")),
        ("cython", ("cdef ", "cpdef ", "cimport ")),
    ):
        if any(m in raw for m in markers):
            return kind
    return "loopy"


def migrate(args: Any) -> int:
    """Run ``loopty migrate`` on a legacy kernel source file."""
    from loopty.migrate import (
        from_cuda,
        from_cython,
        from_jax,
        from_julia,
        from_loopy,
        from_numba,
        from_numpy,
        from_opencl,
        from_scipy,
        verify_migration,
    )

    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}")
        return 1
    kind = getattr(args, "kind", "auto")
    kname = getattr(args, "kernel_name", None)
    if kind == "auto":
        kind = _detect_migrate_kind(path)
    lifters = {
        "opencl": from_opencl,
        "cuda": from_cuda,
        "numpy": from_numpy,
        "scipy": from_scipy,
        "jax": from_jax,
        "numba": from_numba,
        "cython": from_cython,
        "julia": from_julia,
    }
    try:
        if kind == "loopy":
            legacy: Any = _load_loopy_from_py(path, kname)
            draft = from_loopy(legacy, kernel_name=kname)
        elif kind in lifters:
            legacy = path.read_text(encoding="utf-8")
            draft = lifters[kind](legacy, kernel_name=kname)
        else:
            print(f"error: unsupported kind {kind!r}")
            return 1
    except Exception as exc:  # noqa: BLE001
        print(f"error lifting {path}: {type(exc).__name__}: {exc}")
        return 1

    do_verify = bool(
        getattr(args, "verify", False)
        or getattr(args, "report", None)
        or getattr(args, "json_out", None)
    )
    if out_p := getattr(args, "output", None):
        Path(out_p).write_text(draft.full_source, encoding="utf-8")
    elif not do_verify:
        print(draft.full_source)
    if not do_verify:
        return 0

    cert = verify_migration(legacy, draft, source_kind=kind, kernel_name=kname)
    md = cert.to_markdown()
    if report_p := getattr(args, "report", None):
        Path(report_p).write_text(md, encoding="utf-8")
    else:
        print(md)
    if json_p := getattr(args, "json_out", None):
        Path(json_p).write_text(cert.to_json(), encoding="utf-8")
    return 0 if cert.passed else 1


def _parse_shapes_arg(raw: str | None) -> dict[str, int] | None:
    """Parse ``--shapes K=V,...`` into a dict of positive integer bindings."""
    if raw is None or not raw.strip():
        return None
    out: dict[str, int] = {}
    for item in raw.split(","):
        if not (part := item.strip()):
            continue
        if "=" not in part:
            raise ValueError(
                f"invalid --shapes entry {part!r}; expected K=V (e.g. M=1024,N=1024)"
            )
        key, val_s = (s.strip() for s in part.split("=", 1))
        if not key:
            raise ValueError(f"empty dimension name in --shapes entry {part!r}")
        try:
            val = int(val_s)
        except ValueError as exc:
            raise ValueError(
                f"invalid integer value for {key!r} in --shapes: {val_s!r}"
            ) from exc
        if val <= 0:
            raise ValueError(f"shape binding for {key!r} must be positive; got {val}")
        out[key] = val
    return out or None


def _specialize_for_roofline(obj: Any, shapes: dict[str, int] | None) -> Any:
    """Bind defaulted ``DType`` / ``Const`` parameters on a generic target."""
    if not hasattr(obj, "specialize"):
        return obj
    src = _kernel_of(obj) if hasattr(obj, "source") else obj
    if not getattr(src, "is_generic", False):
        return obj
    origin = getattr(src, "_origin", None) or src
    bindings: dict[str, Any] = {}
    bound_types = getattr(src, "_type_bindings", {}) or {}
    for dt in getattr(origin, "type_params", ()):
        if dt not in bound_types and getattr(dt, "default", None) is not None:
            bindings[dt.name] = dt.default
    bound_consts = getattr(src, "_const_values", {}) or {}
    for cname, (_spec, default) in (getattr(origin, "const_params", {}) or {}).items():
        if cname not in bound_consts:
            if shapes and cname in shapes:
                bindings[cname] = shapes[cname]
            elif default is not None:
                bindings[cname] = default
    return obj.specialize(**bindings) if bindings else obj


def roofline(args: Any) -> int:
    """Run offline 3-layer roofline analysis (and optional suggestions) on a file."""
    import json

    from lanky.check import import_path
    from lanky.plugins import registry

    from loopty.perf.autotune import _json_safe
    from loopty.perf.roofline import (
        analyze_roofline,
        resolve_hardware_profile,
        suggest_optimizations,
    )

    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}")
        return 1
    try:
        shapes = _parse_shapes_arg(getattr(args, "shapes", None))
    except ValueError as exc:
        print(f"error: {exc}")
        return 1

    profile_arg = getattr(args, "profile", None)
    resolved_profile: Any = profile_arg
    profile_label: str | None = profile_arg
    if profile_arg is not None:
        p_path = Path(profile_arg)
        if (
            p_path.is_file()
            or p_path.suffix.lower() == ".json"
            or "/" in profile_arg
            or "\\" in profile_arg
        ):
            if not p_path.is_file():
                print(f"error: calibrated profile file not found: {profile_arg}")
                return 1
            try:
                from loopty.perf.profiler import CalibratedDevice

                resolved_profile = CalibratedDevice.load(p_path).to_hardware_profile()
                profile_label = resolved_profile.name
            except Exception as exc:  # noqa: BLE001
                print(
                    f"error loading calibrated profile {p_path.name}: "
                    f"{type(exc).__name__}: {exc}"
                )
                return 1
        else:
            try:
                resolve_hardware_profile(profile_arg)
            except (ValueError, TypeError) as exc:
                print(f"error: {exc}")
                return 1

    before = len(registry.objects)
    try:
        module = import_path(args.file)
    except Exception as exc:  # noqa: BLE001
        print(f"error importing {path.name}: {type(exc).__name__}: {exc}")
        return 1

    schedules, kernels = collect(module, registry.objects[before:])
    var_names: dict[int, list[str]] = {}
    for k, v in getattr(module, "__dict__", {}).items():
        if not k.startswith("_"):
            var_names.setdefault(id(v), []).append(k)
    scheduled = {id(_kernel_of(s)) for s in schedules}
    targets = [
        (_name_of(obj), obj, {_name_of(obj), *var_names.get(id(obj), ())})
        for obj in [
            *schedules,
            *(
                k
                for k in kernels
                if id(k) not in scheduled and _function_parameter(k) is None
            ),
        ]
    ]
    if not targets:
        print(f"error: no Loopty kernels or schedules found in {path.name}")
        return 1

    if (kfilter := getattr(args, "kernel", None)) is not None:
        selected = [(lbl, obj) for lbl, obj, aliases in targets if kfilter in aliases]
        if not selected:
            avail = ", ".join(sorted({a for _, _, al in targets for a in al}))
            print(
                f"error: kernel or schedule {kfilter!r} not found (available: {avail})"
            )
            return 1
    else:
        selected = [(lbl, obj) for lbl, obj, _ in targets]

    do_suggest = bool(getattr(args, "suggest", False))
    md_blocks: list[str] = []
    json_reports: list[dict[str, Any]] = []
    failures = 0

    for label, obj in selected:
        try:
            target_obj = _specialize_for_roofline(obj, shapes)
            report = analyze_roofline(
                target_obj, profile=resolved_profile, shapes=shapes
            )
            opps = (
                suggest_optimizations(target_obj, profile=report.profile, shapes=shapes)
                if do_suggest
                else []
            )
        except Exception as exc:  # noqa: BLE001
            print(f"error analyzing {label}: {type(exc).__name__}: {exc}")
            failures += 1
            continue

        block = [report.summary()]
        if do_suggest:
            block.extend(["", "#### Optimization Opportunities"])
            block.extend(f"- {opp}" for opp in opps) if opps else block.append(
                "- None detected for the current schedule and hardware profile."
            )
        md_blocks.append("\n".join(block))

        entry: dict[str, Any] = {
            "name": label,
            "kernel_name": report.kernel_name,
            "target": report.target,
            "profile": _json_safe(dataclasses.asdict(report.profile)),
            "resolved_shapes": dict(report.resolved_shapes),
            "defaulted_shapes": list(report.defaulted_shapes),
            "arithmetic_intensity": float(report.arithmetic_intensity),
            "roofline_fraction": float(report.roofline_fraction),
            "bottleneck": report.bottleneck,
            "algorithmic_min": _json_safe(dataclasses.asdict(report.algorithmic_min)),
            "isa_pipe_ceiling": _json_safe(dataclasses.asdict(report.isa_pipe_ceiling)),
            "scheduled_ceiling": _json_safe(
                dataclasses.asdict(report.scheduled_ceiling)
            ),
            "littles_law": _json_safe(dataclasses.asdict(report.littles_law)),
            "notes": list(report.notes),
        }
        if do_suggest:
            entry["suggestions"] = [_json_safe(dataclasses.asdict(opp)) for opp in opps]
        json_reports.append(entry)

    if md_blocks:
        print("\n\n".join(md_blocks))
    if json_out := getattr(args, "json_out", None):
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "profile": profile_label,
                    "shapes": dict(shapes) if shapes else {},
                    "reports": json_reports,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return 1 if failures or not json_reports else 0


def calibrate(args: Any) -> int:
    """Run ``loopty calibrate`` portable hardware microbench probes."""
    import json

    from loopty.perf.profiler import calibrate_device

    target = getattr(args, "target", "c")
    try:
        dev = calibrate_device(
            target,
            suite=getattr(args, "suite", "full"),
            cache=not bool(getattr(args, "no_cache", False)),
            force=bool(getattr(args, "force", False)),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error calibrating {target!r}: {type(exc).__name__}: {exc}")
        return 1
    if save_path := getattr(args, "save", None):
        try:
            dev.save(save_path)
        except OSError as exc:
            print(f"error saving profile to {save_path}: {exc}")
            return 1
    print(
        json.dumps(dev.to_dict(), indent=2, allow_nan=False)
        if getattr(args, "json", False)
        else dev.summary()
    )
    return 0


def skill(args: Any) -> int:
    """Print a bundled Loopty agent skill (or companion guide) to stdout."""
    from loopty._skill import (
        checklist_path,
        contributor_skill_path,
        skill_path,
        zen_path,
    )

    if getattr(args, "zen", False):
        target = zen_path()
    elif getattr(args, "checklist", False):
        target = checklist_path()
    elif getattr(args, "contributor", False):
        target = contributor_skill_path()
    else:
        target = skill_path()
    if not target.is_file():
        print(f"error: bundled skill file not found: {target}")
        return 1
    text = target.read_text(encoding="utf-8")
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def install_skill(args: Any) -> int:
    """Install bundled Loopty skills for coding agents."""
    from loopty._skill import install_skill as _install_skill

    try:
        result = _install_skill(
            global_install=bool(getattr(args, "global_install", False)),
            agent=getattr(args, "agent", "all"),
            force=bool(getattr(args, "force", False)),
            name=getattr(args, "skill", "all"),
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    for path in result.installed:
        print(f"installed: {path}")
    for path in result.up_to_date:
        print(f"up to date: {path}")
    for path in result.conflicts:
        print(f"skipped (exists; pass --force to overwrite): {path}")
    return 1 if result.conflicts else 0


def doctor(args: Any) -> int:
    """Try the compilers and devices here for known faults (``loopty doctor``)."""
    from loopty.backends import doctor as checks

    found = []
    for tool in checks.tools():
        found.append(tool)
        if not args.json:
            print(checks.line(tool), flush=True)
    trial = None
    if args.minutes > 0:
        if not args.json:
            where = "on all that are good"
            print(f"\nRandom kernels {where}, for {args.minutes:g} min ...", flush=True)
        say = (lambda fault: None) if args.json else (
            lambda fault: print(f"\n{fault}\n", flush=True)
        )
        trial = checks.try_random_kernels(found, 60 * args.minutes, say)
        if not args.json:
            print(trial)
    if args.json:
        print(checks.as_json(found, trial))
    else:
        print(f"\n{checks.footer()}")
    return 0 if checks.is_ok(found) and not (trial and trial.faults) else 1


def cache(args: Any) -> int:
    """Inspect or clear Loopty's persistent on-disk cache (``loopty cache``)."""
    import json

    from loopty.backends.disk_cache import clear_disk_cache, disk_cache_stats

    action = getattr(args, "cache_action", None) or "stats"
    as_json = bool(getattr(args, "json", False))
    if action == "clear":
        tiers = getattr(args, "tier", None)
        summary = clear_disk_cache(tiers=tiers)
        if as_json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            mb = summary["freed_bytes"] / (1024 * 1024)
            print(
                f"cleared {summary['removed_files']} file(s) "
                f"({mb:.2f} MiB) from Loopty disk cache"
            )
        return 0
    stats = disk_cache_stats()
    if as_json:
        print(json.dumps(stats, indent=2, sort_keys=True))
    else:
        status = "enabled" if stats["enabled"] else "disabled"
        total_mb = stats["total_bytes"] / (1024 * 1024)
        cap = (
            f"{stats['max_bytes'] / (1024 * 1024):.1f} MiB"
            if stats["max_bytes"] is not None
            else "unlimited"
        )
        print(f"Loopty persistent disk cache: {status}")
        print(f"  root:    {stats['root']}")
        entries = stats["total_entries"]
        print(f"  usage:   {total_mb:.2f} MiB / {cap} ({entries} entries)")
        for tier, info in stats["tiers"].items():
            t_mb = info["bytes"] / (1024 * 1024)
            print(f"  {tier:15s} {info['entries']:6d} entries  ({t_mb:.2f} MiB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``loopty`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(version_line())
        return 0
    if args.verb is None:
        parser.print_help()
        return 0
    from loopty.backends.aot.wheel import _cli_aot_wheel_build

    dispatch = {
        "run": RunVerb().run,
        "migrate": migrate,
        "roofline": roofline,
        "calibrate": calibrate,
        "skill": skill,
        "install-skill": install_skill,
        "cache": cache,
        "doctor": doctor,
        "aot-wheel-build": _cli_aot_wheel_build,
    }
    return dispatch.get(args.verb, check)(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Lean theorem checking, rounding bounds, C readback, and certify()."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.ir.lean_program import (
    LeanProgram,
    NotExpressible,
    _Export,
    _joined,
    export,
)
from loopty.schedule.certificate.steps import (
    _LOOP_STEPS,
    _STORAGE_STEPS,
    NO_RULE,
    _loop_steps,
    _loop_text,
    _loops_moved,
)
from loopty.schedule.certificate.types import HEARTBEATS, Certificate, NoRule
from loopty.schedule.certificate.writer import _ALWAYS, _Writer, written
from loopty.schedule.rewrites import Added, Rewrite, evidence_of
from loopty.verify.lean_files import TIMED_OUT, out_of_heartbeats

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term
    from loopty.schedule import Schedule

#: Lean's own axioms, the only ones a proof here may rest on.
AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_MODULES = ("Program", "Reorder", "Sums", "Certificate", "Certify", "Remap", "Batch")


def _theorems() -> Path:
    """The directory of the Lean files, in an install or in a checkout."""
    here = Path(__file__).resolve()
    for place in (here.parents[2] / "_verified", here.parents[4] / "verified"):
        if place.joinpath("Certify.lean").is_file():
            return place
    raise FileNotFoundError("the Lean files of loopty are not installed")


def _run(command: Sequence[str], path: Path, cwd: Path, timeout: float) -> Any:
    return subprocess.run(
        command, cwd=cwd, env={**os.environ, "LEAN_PATH": str(path)},
        capture_output=True, text=True, timeout=timeout,
    )


def _compiled(lean: str, timeout: float) -> Path:
    """The compiled theorems, made once for each version of Lean."""
    from loopty.backends.disk_cache import cache_root

    source = _theorems()
    version = subprocess.run(
        [lean, "--version"], capture_output=True, text=True, timeout=60, check=True
    ).stdout
    digest = hashlib.sha256(version.encode())
    for name in _MODULES:
        digest.update(source.joinpath(f"{name}.lean").read_bytes())
    root = cache_root() or Path(tempfile.gettempdir()) / f"loopty-{os.getuid()}"
    done = root / "lean" / digest.hexdigest()[:24]
    if done.is_dir():
        return done
    done.parent.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(dir=done.parent))
    try:
        for name in _MODULES:
            out = _run(
                [lean, "-o", str(made / f"{name}.olean"), f"{name}.lean"],
                made, source, timeout,
            )
            if out.returncode:
                raise RuntimeError(f"{name}.lean: {out.stdout}{out.stderr}")
        try:
            made.rename(done)
        except OSError:  # another process was first
            if not done.is_dir():
                raise
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return done


@dataclass(frozen=True)
class RoundingBound:
    """Proved rounding difference bound for a regrouped sum or dot product (#755).

    Bounds ``|r_new - r_old|`` between two addition orders under the standard
    floating-point rounding model (``verified/Standard.lean``,
    ``verified/Within.lean``): relative error at most ``u = 2^-digits`` per
    operation, no overflow or underflow, and exact inputs.
    """

    array: str
    kind: str  # "sum" or "dot"
    precision: str
    digits: int
    unit: str
    terms: str
    expression: str
    theorem: str
    applies: bool = True
    inapplicable_reason: str = ""
    assumptions: str = (
        "standard rounding model (relative error at most u per operation, "
        "no overflow or underflow, exact inputs)"
    )

    def evaluate(
        self, magnitudes: Sequence[float] | Any, *, count: int | None = None
    ) -> float:
        """Numerical upper bound on ``|r_new - r_old|`` for concrete term magnitudes."""
        from fractions import Fraction

        if not self.applies:
            raise ValueError(
                self.inapplicable_reason
                or "rounding bound does not apply under these compiler flags"
            )
        vals = [abs(float(v)) for v in magnitudes]
        n = len(vals) if count is None else int(count)
        if n == 0:
            return 0.0
        exp = max(n - 1, 0) if self.kind == "sum" else n
        u = Fraction(1, 1 << self.digits)
        factor = 2 * ((1 + u) ** exp - 1)
        total_abs = sum(Fraction(v) for v in vals)
        return float(factor * total_abs)

    def __str__(self) -> str:
        if not self.applies:
            return (
                f"rounding bound for {self.array}: does not apply "
                f"({self.inapplicable_reason})"
            )
        return (
            f"rounding bound for {self.array} ({self.precision}, u = {self.unit}): "
            f"|r_new - r_old| <= {self.expression} "
            f"(proved in Lean: {self.theorem}; assumes {self.assumptions})"
        )


def _loose_flags(flags: Sequence[str] | str) -> tuple[str, ...]:
    """Return compiler flags in ``flags`` that break the standard rounding model."""
    from loopty.verify.right_value import _LOOSE

    tokens: list[str] = []
    if isinstance(flags, str):
        tokens.extend(flags.split())
    else:
        for item in flags:
            tokens.extend(str(item).split())
    return tuple(dict.fromkeys(tok for tok in tokens if tok in _LOOSE))


def _dtype_name(dtype: Any) -> str | None:
    """Canonical NumPy dtype name (e.g. ``'float32'``, ``'float64'``), or ``None``."""
    import numpy as np

    from loopty.ir.contract import native_storage

    try:
        return str(np.dtype(native_storage(dtype)).name)
    except Exception:  # noqa: BLE001
        return None


def _classify_sum_body(body: Any, types: dict[str, Any]) -> tuple[str, set[str]]:
    """Classify a reduction body as ``'sum'``, ``'dot'``, or ``'other'``."""
    from lanky.terms import Product as LankyProduct
    from lanky.terms import Subscript as LankySubscript
    from lanky.terms import Var as LankyVar

    from loopty.ir.expr import (
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType, ExplicitProduct

    def leaf_dtypes(node: Any) -> set[str] | None:
        if (
            isinstance(node, PRODUCT_TYPES | LankyProduct | ExplicitProduct)
            and len(node.children) == 2
            and type(node.children[0]) in (int, float)
            and node.children[0] in (-1, -1.0)
        ):
            return leaf_dtypes(node.children[1])
        if isinstance(node, SUBSCRIPT_TYPES | LankySubscript) and isinstance(
            node.aggregate, VAR_TYPES | LankyVar
        ):
            typ = types.get(node.aggregate.name)
            if isinstance(typ, ArrType):
                name = _dtype_name(typ.dtype)
                return {name} if name is not None else None
        if isinstance(node, VAR_TYPES | LankyVar):
            typ = types.get(node.name)
            if typ is not None and not isinstance(typ, ArrType):
                name = _dtype_name(typ)
                return {name} if name is not None else None
        return None

    plain = leaf_dtypes(body)
    if plain is not None:
        return "sum", plain
    if (
        isinstance(body, PRODUCT_TYPES | LankyProduct | ExplicitProduct)
        and len(body.children) == 2
    ):
        left = leaf_dtypes(body.children[0])
        right = leaf_dtypes(body.children[1])
        if left is not None and right is not None:
            return "dot", left | right
    return "other", set()


def _reduction_terms_text(stmt: Stmt, inames: Sequence[str]) -> str:
    """Symbolic or concrete count of terms over ``inames`` on ``stmt``."""
    from loopty.schedule.values import _loop_upper_extent

    if not inames:
        return "n"
    parts: list[str] = []
    const_prod = 1
    for name in inames:
        ext = _loop_upper_extent(stmt, name)
        if ext is None:
            parts.append(f"|{name}|")
        elif isinstance(ext, int):
            const_prod *= ext
        else:
            parts.append(str(ext))
    if not parts:
        return str(const_prod)
    if const_prod == 1:
        return " * ".join(parts)
    return f"{const_prod} * {' * '.join(parts)}"


def _rounding_bounds_for(
    term: Term, arrays: Sequence[str], flags: Sequence[str] | str
) -> tuple[RoundingBound, ...]:
    """Build proved :class:`RoundingBound` entries for regrouped ``arrays``."""
    from lanky.terms import Add as LankyAdd
    from lanky.terms import Subscript as LankySubscript
    from lanky.terms import Var as LankyVar

    from loopty.ir.expr import (
        ADD_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType, Reduction

    if not arrays:
        return ()
    loose = _loose_flags(flags)
    types = dict((*term.params, *term.temporaries, *term.tables))
    precisions = {"float32": (24, "2^-24"), "float64": (53, "2^-53")}
    out: list[RoundingBound] = []

    for array in dict.fromkeys(arrays):
        arr_typ = types.get(array)
        if not isinstance(arr_typ, ArrType):
            continue
        dtype_name = _dtype_name(arr_typ.dtype) or str(arr_typ.dtype)
        # Inspect statements writing `array` (either unexpanded reduce_sum or
        # accumulated steps) to classify sum vs dot product and term count.
        kind = "other"
        body_dtypes: set[str] = {dtype_name}
        terms_text = "n"
        for stmt in term.stmts:
            if stmt.assignee.array != array:
                continue
            red = None
            if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
                red = stmt.expr
            elif isinstance(stmt.expr, ADD_TYPES | LankyAdd):
                for child in stmt.expr.children:
                    if isinstance(child, Reduction) and child.op == "sum":
                        red = child
                        break
            if red is not None:
                kind, dts = _classify_sum_body(red.body, types)
                body_dtypes |= dts
                # Extract term count from the reduction's own domain.
                red_stmt = dataclasses.replace(
                    stmt, inames=tuple(red.inames), domain=red.domain, loop_domain=None
                )
                terms_text = _reduction_terms_text(red_stmt, red.inames)
                break
            if stmt.kind == "accumulate" and isinstance(
                stmt.expr, ADD_TYPES | LankyAdd
            ):
                # Expanded accumulation `arr[...] = arr[...] + term`.
                added = [
                    c
                    for c in stmt.expr.children
                    if not (
                        isinstance(c, SUBSCRIPT_TYPES | LankySubscript)
                        and isinstance(c.aggregate, VAR_TYPES | LankyVar)
                        and c.aggregate.name == array
                    )
                ]
                if len(added) == 1:
                    kind, dts = _classify_sum_body(added[0], types)
                    body_dtypes |= dts
                    # Loops not indexing the assignee are the reduction loops.
                    from loopty.ir.flow import free_names

                    idx_vars: set[str] = set()
                    for ix in stmt.assignee.indices:
                        idx_vars |= free_names(str(ix))
                    red_loops = [i for i in stmt.inames if i not in idx_vars]
                    terms_text = _reduction_terms_text(stmt, red_loops)
                    break

        if kind not in ("sum", "dot"):
            continue
        if dtype_name not in precisions or body_dtypes != {dtype_name}:
            label = (
                f"mixed precision ({', '.join(sorted(body_dtypes))})"
                if len(body_dtypes) > 1
                else dtype_name
            )
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=label,
                    digits=0,
                    unit="",
                    terms=terms_text,
                    expression="",
                    theorem="",
                    applies=False,
                    inapplicable_reason=(
                        f"no rounding bound is proved for {label} yet"
                    ),
                )
            )
            continue

        digits, unit = precisions[dtype_name]
        if kind == "sum":
            exp_text = f"({terms_text} - 1)" if terms_text != "1" else "0"
            expr = f"2 * ((1 + u)^{exp_text} - 1) * sum |term|"
            theorem = "Loopty.numbers_diff_within"
        else:
            expr = f"2 * ((1 + u)^{terms_text} - 1) * sum |a * b|"
            theorem = "Loopty.dot_diff_within"

        if loose:
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=dtype_name,
                    digits=digits,
                    unit=unit,
                    terms=terms_text,
                    expression=expr,
                    theorem=theorem,
                    applies=False,
                    inapplicable_reason=(
                        f"{loose[0]} breaks the standard rounding model, so the "
                        "rounding bound does not apply"
                    ),
                )
            )
        else:
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=dtype_name,
                    digits=digits,
                    unit=unit,
                    terms=terms_text,
                    expression=expr,
                    theorem=theorem,
                    applies=True,
                )
            )
    return tuple(out)


@dataclass(frozen=True)
class Verdict:
    """What Lean says of one step.

    ``verdict`` is ``"certified"``, ``"refused"`` where Lean did not prove the
    certificate, ``"not certified"`` where no rule covers the step, or
    ``"not checked"`` where there is no Lean, or it did not finish: it used up its
    heartbeats, the same on every machine, or it timed out on this one. ``reason`` says
    why it is not certified, and ``seconds`` is the time Lean took.
    """

    step: str
    verdict: str
    reason: str = ""
    certificate: Certificate | None = None
    seconds: float = 0.0
    rounding_bounds: tuple[RoundingBound, ...] = ()

    @property
    def certified(self) -> bool:
        return self.verdict == "certified"

    @property
    def exact(self) -> tuple[str, ...]:
        """The arrays whose sums are regrouped: the claim is about exact arithmetic."""
        return self.certificate.exact if self.certificate else ()

    def __str__(self) -> str:
        said = f"{self.step}: {self.verdict}"
        if self.certified and self.exact:
            said += (
                f" in exact arithmetic, since the sum in {', '.join(self.exact)} is "
                "regrouped; in floating point it may round otherwise"
            )
        said += f", {self.reason}" if self.reason else ""
        for bound in self.rounding_bounds:
            said += f"\n    {bound}"
        return said


def check(certificate: Certificate, *, timeout: float = 600) -> Verdict:
    """Lean's verdict on ``certificate``."""

    def said(verdict: str, reason: str = "", seconds: float = 0.0) -> Verdict:
        return Verdict(certificate.step, verdict, reason, certificate, seconds)

    lean = shutil.which("lean")
    if lean is None or os.environ.get("LANKY_LEAN_DISABLE"):
        return said("not checked", "Lean is disabled" if lean else "no lean on PATH")
    try:
        compiled = _compiled(lean, timeout)
    except subprocess.TimeoutExpired:
        return said("not checked", f"Lean {TIMED_OUT} after {timeout:g} s", timeout)
    with tempfile.TemporaryDirectory() as directory:
        place = Path(directory)
        place.joinpath("Step.lean").write_text(certificate.lean(), encoding="utf-8")
        start = time.perf_counter()
        try:
            out = _run([lean, "Step.lean"], compiled, place, timeout)
        except subprocess.TimeoutExpired:
            return said("not checked", f"Lean {TIMED_OUT} after {timeout:g} s", timeout)
        seconds = time.perf_counter() - start
    text = out.stdout + out.stderr
    if out.returncode and out_of_heartbeats(text):
        return said("not checked", f"Lean used up its {HEARTBEATS} heartbeats", seconds)
    if out.returncode:
        found = re.search(r"not proved:\n((?:(?!\S+:\d+:\d+: |').+\n?)*)", text)
        lines = found[1].splitlines() if found else text.strip().splitlines()[:3]
        return said("refused", "; ".join(dict.fromkeys(lines)), seconds)
    axioms = re.search(r"'same_memory' depends on axioms: \[([^\]]*)\]", text)
    if axioms is None or not set(re.split(r",\s*", axioms[1])) <= AXIOMS:
        return said("refused", f"the proof rests on more than Lean: {text}", seconds)
    return said("certified", "", seconds)


#: What a certificate does not cover.
TRUSTED = (
    "the Lean programs say what the kernel and its schedule mean, and the "
    "generated code runs the schedule"
)


@dataclass(frozen=True)
class Certified:
    """The verdicts on a schedule: one for each step that made a new kernel, one
    for all the steps on the loops of the last, optional Lean rounding bounds,
    and an explicit separate C99 readback evidence report (Proof L3)."""

    name: str
    sizes: tuple[str, ...]
    steps: tuple[Verdict, ...]
    rounding_bounds: tuple[RoundingBound, ...] = ()
    c_readback: Any = None

    @property
    def certified(self) -> bool:
        """Whether Lean proved every step."""
        return all(step.certified for step in self.steps)

    @property
    def c_readback_checked(self) -> bool:
        """Whether emitted C99 was read back and verified against the schedule."""
        return self.c_readback is not None and bool(self.c_readback.accepted)

    @property
    def evidence(self) -> dict[str, str]:
        """Explicit evidence labels separating Lean proofs from C99 readback."""
        if not self.steps:
            lean_label = "no-steps"
        elif self.certified:
            lean_label = "Lean-proved"
        else:
            lean_label = "not certified"
        if self.c_readback is None:
            rb_label = "skipped"
        else:
            rb_label = str(self.c_readback.evidence_label)
        return {"lean": lean_label, "c_readback": rb_label}

    @property
    def certificate(self) -> Certificate | None:
        """The certificate of the last step."""
        return self.steps[-1].certificate if self.steps else None

    def __str__(self) -> str:
        sizes = ", ".join(self.sizes)
        said = [f"{self.name}, for all sizes" + (f" {sizes}" if sizes else "")]
        said += [f"  {step}" for step in self.steps]
        step_bound_arrays = {
            bound.array for step in self.steps for bound in step.rounding_bounds
        }
        extra_bounds = [
            b for b in self.rounding_bounds if b.array not in step_bound_arrays
        ]
        for bound in extra_bounds:
            said.append(f"  {bound}")
        if self.c_readback is not None:
            said.append(f"  {self.c_readback}")
        if not self.steps:
            said.append("  no step was taken")
        elif self.certified:
            moves = [x for step in self.steps for x in step.certificate.moves]
            alike = dict.fromkeys(x.array for x in moves if not x.exact)
            if self.c_readback_checked:
                trusted_note = (
                    "the Lean programs say what the kernel and its schedule mean; "
                    "generated C was readback-checked (not Lean-proved)"
                )
            else:
                trusted_note = TRUSTED
            said.append(f"  Not proved, but trusted: {trusted_note}" + "".join(
                f", and the old sum in {array} was added up in the type of {array}"
                for array in alike
            ) + ".")
        return "\n".join(said)


def _run_c_readback_for_schedule(
    schedule: Schedule,
    *,
    has_schedule_transforms: bool,
    c_code: str | None = None,
    backend: str = "auto",
) -> Any:
    """Run Proof L3 C99 readback for ``schedule`` with explicit evidence labels."""
    from loopty.verify.c_readback import (
        CReadbackReport,
        report_from_legacy_read_back,
        verify_c_readback,
    )

    name = schedule._term.name
    target = getattr(schedule, "target", "c")
    if isinstance(target, str) and target not in ("c", "c-source"):
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend=target,
            reason=f"target is {target!r}, not C",
            not_read_construct=f"non-C target {target}",
        )

    if backend not in ("auto", "lir", "loopy"):
        raise ValueError(
            f"certify(read_back_backend={backend!r}): "
            "expected 'auto', 'lir', or 'loopy'"
        )

    if backend == "lir":
        if has_schedule_transforms:
            try:
                from loopty.backends.lir_lower import lower_schedule_to_lir

                lir_kernel = lower_schedule_to_lir(schedule, check_soundness=False)
            except Exception as exc:
                return CReadbackReport(
                    name=name,
                    verdict="not read back",
                    evidence_label="not read back",
                    backend="lir-c99",
                    reason=f"cannot lower transformed schedule to LIR C99: {exc}",
                    not_read_construct=type(exc).__name__,
                )
            return verify_c_readback(lir_kernel, code=c_code)
        return verify_c_readback(schedule._term, code=c_code)

    if backend == "auto" and not has_schedule_transforms:
        # Prefer zero-loopy LIR C99 readback on untransformed C schedules unless
        # caller explicitly passed loopy-style C text or LIR cannot lower the term.
        lir_report = verify_c_readback(schedule._term, code=c_code)
        if lir_report.accepted or lir_report.refused:
            return lir_report
        # Fall through to loopy readback if available (e.g. CSR/complex/loopy C).

    try:
        from loopty.verify.read_back import read_back as legacy_read_back

        rb = legacy_read_back(schedule, code=c_code)
    except Exception as exc:
        if backend == "auto" and not has_schedule_transforms:
            return verify_c_readback(schedule._term, code=c_code)
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="loopy-c99",
            reason=f"C readback unavailable: {exc}",
            not_read_construct=type(exc).__name__,
        )
    return report_from_legacy_read_back(rb)


def certify(
    schedule: Schedule,
    *,
    timeout: float = 600,
    flags: Sequence[str] | str = (),
    read_back: bool = True,
    c_code: str | None = None,
    read_back_backend: str = "auto",
) -> Certified:
    """The certificate of each step of ``schedule``, and what Lean says of it."""
    from loopty.verify.decided import Claim

    if isinstance(schedule, Claim):
        raise TypeError(
            f"{schedule.id} is a Claim, not a Schedule or DecidedFact; "
            "certify() requires a Schedule"
        )
    verdicts: list[Verdict] = []

    made = []
    term: Term | None = schedule._term
    while term is not None and (evidence := evidence_of(term)) is not None:
        made.append((term, evidence))
        term = evidence.source
    origin_term: Term = term if term is not None else schedule._term

    def one(step: str, write: Any, ref_term: Term) -> None:
        try:
            certificate = write()
        except (NoRule, NotExpressible) as exc:
            verdicts.append(Verdict(step, "not certified", str(exc)))
        else:
            verdict = check(certificate, timeout=timeout)
            if verdict.exact:
                bounds = _rounding_bounds_for(ref_term, verdict.exact, flags)
                if bounds:
                    verdict = dataclasses.replace(verdict, rounding_bounds=bounds)
            verdicts.append(verdict)

    from loopty.schedule.transform_certs import (
        apply_windows_to_program,
        written_batch,
        written_contract,
        written_rename,
    )

    for new, evidence in reversed(made):
        if evidence.record is None:
            verdicts.append(Verdict(
                evidence.by, "not certified",
                f"it makes another kernel, derived from {evidence.derived_from}",
            ))
            continue
        old, record = evidence.source, evidence.record
        if record.renamed:
            one(record.step, lambda: written_rename(old, new, record), old)  # noqa: B023
        elif record.lanes:
            one(record.step, lambda: written_batch(old, new, record), old)  # noqa: B023
        else:
            one(record.step, lambda: written(old, new, record), old)  # noqa: B023
    if schedule._precision_report is not None:  # a kernel of its own, with no record
        verdicts.append(Verdict(
            "precision", "not certified",
            f"no rule covers precision: {NO_RULE['precision']}",
        ))
    every = _loop_steps(schedule)
    steps = [step for step in every if step[0] not in _STORAGE_STEPS]
    storage = [step for step in every if step[0] in _STORAGE_STEPS]
    atomic = tuple(sorted(schedule._atomic))
    unknown = [
        name for name in dict.fromkeys(name for name, _ in steps)
        if name not in _LOOP_STEPS
    ]
    if unknown:
        verdicts.append(Verdict(
            _loop_text(schedule, steps), "not certified",
            "; ".join(
                f"no rule covers {name}: {NO_RULE.get(name, 'it is not in the table')}"
                for name in unknown
            ),
        ))
        verdicts += [
            Verdict(
                text, "not certified",
                "contract follows an uncertified loop step",
            )
            for _name, text in storage
        ]
    elif storage and schedule._windows:
        # 1. Certify loop moves sequentially before storage contraction.
        base_program: LeanProgram | None = None
        parallel_after: frozenset[str] = frozenset()
        term_after: Term | None = None
        record_after: Rewrite | None = None
        if steps or schedule._gone:
            def write_seq() -> Certificate:
                nonlocal base_program, parallel_after, term_after, record_after
                term_after, record_after, parallel_after = _loops_moved(schedule)
                cert_seq = written(
                    schedule._term, term_after, record_after,
                    parallel=frozenset(), unchanged=True,
                    assumptions=schedule._assumptions, atomic=atomic,
                )
                base_program = cert_seq.target
                return cert_seq

            one(_loop_text(schedule, steps), write_seq, origin_term)
        else:
            try:
                base_program = export(schedule._term)
            except NotExpressible as exc:
                verdicts.append(Verdict(
                    ".".join(text for _name, text in storage),
                    "not certified", str(exc),
                ))

        # 2. Certify storage contraction on the sequential program.
        contract_text = ".".join(text for _name, text in storage)
        contract_target: LeanProgram | None = None
        if base_program is not None:
            bp = base_program

            def write_contract() -> Any:
                nonlocal contract_target
                cert_c = written_contract(
                    bp, schedule._windows, schedule._term, contract_text,
                    assumptions=schedule._assumptions,
                )
                contract_target = cert_c.target
                return cert_c

            one(contract_text, write_contract, origin_term)

        # 3. If parallel tags are present, certify race-freedom on contracted cells.
        if (
            contract_target is not None
            and parallel_after
            and term_after is not None
            and record_after is not None
        ):
            ct = contract_target
            ta = term_after
            rec = record_after
            par = parallel_after

            def write_par() -> Certificate:
                par_raw = written(
                    schedule._term, ta, rec,
                    parallel=par, unchanged=True,
                    assumptions=schedule._assumptions, atomic=atomic,
                ).target
                par_prog = apply_windows_to_program(par_raw, schedule._windows)
                sizes = {name: k for k, name in enumerate(schedule._term.sizes)}
                given_list = [f"(.le (.const 0) (.var {k}))" for k in sizes.values()]
                writer_exp = _Export(schedule._term)
                given_list += [
                    writer_exp.condition(cond, sizes, schedule._term.stmts[0])
                    for cond in dict.fromkeys(
                        (*schedule._term.size_conditions, *schedule._assumptions)
                    )
                ]
                return _Writer(
                    f"parallel({', '.join(sorted(par))}) on contracted storage",
                    ct, par_prog, _joined("and", given_list or [_ALWAYS]),
                    atomic=atomic, identity=True,
                ).run()

            one(
                f"parallel({', '.join(sorted(par))}) on contracted storage",
                write_par,
                origin_term,
            )
    elif steps or schedule._gone:
        def write() -> Certificate:
            term, record, parallel = _loops_moved(schedule)
            return written(
                schedule._term, term, record, parallel=parallel, unchanged=True,
                assumptions=schedule._assumptions, atomic=atomic,
            )

        one(_loop_text(schedule, steps), write, origin_term)
    elif storage:
        verdicts += [
            Verdict(text, "not certified", "no active contracted window on schedule")
            for _name, text in storage
        ]
    # Collect rounding bounds from certified exact steps plus any schedule-level
    # reassociated sums (such as split_reduce, parallel_reduce, or vectorize).
    all_bounds: list[RoundingBound] = [
        bound for verdict in verdicts for bound in verdict.rounding_bounds
    ]
    covered = {bound.array for bound in all_bounds}
    regrouped_arrays: list[str] = list(sorted(schedule._reassoc))
    for new_term, evidence in reversed(made):
        record = evidence.record
        if record is None:
            continue
        if not record.step.startswith((
            "split(", "split_reduce(", "parallel_reduce(", "running(", "vectorize("
        )):
            continue
        old_stmts = {s.id: s for s in evidence.source.stmts}
        for _name, said in record.stmts:
            if isinstance(said, Added):
                continue
            for origin in said:
                if origin.law.kind in ("reassociated", "decided"):
                    src_stmt = old_stmts.get(origin.stmt)
                    if src_stmt is not None:
                        regrouped_arrays.append(src_stmt.assignee.array)
    extra_arrays = [
        arr for arr in dict.fromkeys(regrouped_arrays) if arr not in covered
    ]
    if extra_arrays:
        all_bounds.extend(_rounding_bounds_for(origin_term, extra_arrays, flags))
    c_readback_report: Any = None
    if read_back:
        has_transforms = bool(every) or bool(schedule._gone) or bool(schedule._windows)
        c_readback_report = _run_c_readback_for_schedule(
            schedule,
            has_schedule_transforms=has_transforms,
            c_code=c_code,
            backend=read_back_backend,
        )
    return Certified(
        schedule._term.name,
        tuple(schedule._term.sizes),
        tuple(verdicts),
        rounding_bounds=tuple(all_bounds),
        c_readback=c_readback_report,
    )


def lean_proved_certificate(cert: Any) -> bool:
    """Return True iff Lean actually executed and certified at least one step."""
    ev = getattr(cert, "evidence", None)
    if isinstance(ev, dict) and "lean" in ev:
        return ev["lean"] == "Lean-proved"
    steps = getattr(cert, "steps", None)
    if steps is not None:
        return bool(steps) and all(getattr(st, "certified", False) for st in steps)
    return False


# }}}

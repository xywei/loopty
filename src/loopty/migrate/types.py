"""Core data structures for :mod:`loopty.migrate`.

This module imports only the Python standard library so importing
``loopty`` or ``loopty.migrate`` pays zero startup cost and never eagerly
imports ``loopy``, ``islpy``, or ``pyopencl``.
"""

from __future__ import annotations

import json
import linecache
import math
from dataclasses import dataclass, field
from typing import Any, Literal

SourceKind = Literal[
    "loopy",
    "opencl",
    "cuda",
    "numpy",
    "scipy",
    "jax",
    "numba",
    "cython",
    "julia",
    "python",
]
EquivalenceStatus = Literal["proved", "differential_only", "failed", "skipped"]

__all__ = [
    "EquivalenceStatus",
    "MigrationCertificate",
    "MigrationDraft",
    "SourceKind",
    "load_draft_namespace",
]

_SYNTHETIC_COUNTER = 0


def load_draft_namespace(draft: MigrationDraft) -> dict[str, Any]:
    """Execute ``draft.full_source`` in a fresh namespace registered with linecache.

    Registering the synthetic filename in :mod:`linecache` allows Loopty's
    ``@kernel`` tracer and Lanky's frame/source inspection to read the lifted
    Python source without writing temporary files to disk.
    """
    global _SYNTHETIC_COUNTER
    _SYNTHETIC_COUNTER += 1
    filename = f"<loopty.migrate:{draft.kernel_name}#{_SYNTHETIC_COUNTER}>"
    lines = draft.full_source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] = lines[-1] + "\n"
    linecache.cache[filename] = (len(draft.full_source), None, lines, filename)
    namespace: dict[str, Any] = {"__name__": f"loopty_migrated_{draft.kernel_name}"}
    code = compile(draft.full_source, filename, "exec")
    exec(code, namespace)
    return namespace


@dataclass(frozen=True)
class MigrationDraft:
    """A lifted Loopty ``@kernel`` + ``Schedule`` migration draft."""

    kernel_name: str
    source_kind: SourceKind
    kernel_source: str
    schedule_source: str
    full_source: str
    warnings: tuple[str, ...] = ()
    extracted_args: tuple[str, ...] = ()
    extracted_sizes: tuple[str, ...] = ()

    def load(self) -> tuple[Any, Any]:
        """Execute :attr:`full_source` and return ``(kernel, schedule)``."""
        ns = load_draft_namespace(self)
        kern = ns.get(self.kernel_name)
        if kern is None:
            raise RuntimeError(
                f"Migrated draft did not define kernel {self.kernel_name!r}"
            )
        sched_fn = ns.get("schedule")
        sched = sched_fn() if callable(sched_fn) else None
        return kern, sched


def _json_safe(value: Any) -> Any:
    """Convert non-JSON-standard values (inf/nan/tuples) into JSON-safe values."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _fmt_err(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0.0:
        return "0.0"
    return f"{value:.3e}"


@dataclass(frozen=True)
class MigrationCertificate:
    """Zero-trust verification certificate for a migrated kernel."""

    kernel_name: str
    source_kind: str
    passed: bool
    obligations_summary: dict[str, int]
    symbolic_equivalence: EquivalenceStatus
    symbolic_detail: str
    differential_passed: bool | None
    cases_tested: int
    max_abs_err: float | None
    max_rel_err: float | None
    max_ulp_err: int | None
    failure_witness: str | None
    cost_report: dict[str, Any] | None
    legacy_loc: int
    loopty_loc: int
    speedup: float | None = None
    warnings: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return _json_safe(
            {
                "kernel_name": self.kernel_name,
                "source_kind": self.source_kind,
                "passed": self.passed,
                "obligations_summary": dict(self.obligations_summary),
                "symbolic_equivalence": self.symbolic_equivalence,
                "symbolic_detail": self.symbolic_detail,
                "differential_passed": self.differential_passed,
                "cases_tested": self.cases_tested,
                "max_abs_err": self.max_abs_err,
                "max_rel_err": self.max_rel_err,
                "max_ulp_err": self.max_ulp_err,
                "failure_witness": self.failure_witness,
                "cost_report": self.cost_report,
                "legacy_loc": self.legacy_loc,
                "loopty_loc": self.loopty_loc,
                "speedup": self.speedup,
                "warnings": list(self.warnings),
            }
        )

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this certificate as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        """Render a PR-ready Markdown verification review card."""
        verdict_badge = "PASS" if self.passed else "FAIL"
        ob = self.obligations_summary
        decided = ob.get("decided", 0)
        tested = ob.get("tested", 0)
        assumed = ob.get("assumed", 0)
        refuted = ob.get("refuted", 0)
        open_ct = ob.get("open", 0)
        total_ob = decided + tested + assumed + refuted + open_ct
        ob_status = "PASS" if refuted == 0 else "FAIL"

        sym_status = {
            "proved": "PROVED",
            "differential_only": "DIFFERENTIAL ONLY",
            "failed": "FAIL",
            "skipped": "SKIPPED",
        }.get(self.symbolic_equivalence, self.symbolic_equivalence.upper())

        if self.differential_passed is True:
            diff_status = f"PASS ({self.cases_tested} cases)"
        elif self.differential_passed is False:
            diff_status = f"FAIL ({self.cases_tested} cases)"
        else:
            diff_status = "SKIPPED"

        loc_delta = self.loopty_loc - self.legacy_loc
        loc_sign = "+" if loc_delta > 0 else ""

        lines = [
            f"## Loopty Migration Certificate: `{self.kernel_name}` ({verdict_badge})",
            "",
            f"- **Source kind**: `{self.source_kind}`",
            f"- **Overall verdict**: **{verdict_badge}**",
            (
                f"- **Code size**: {self.legacy_loc} legacy LOC -> "
                f"{self.loopty_loc} Loopty LOC ({loc_sign}{loc_delta})"
            ),
        ]
        if self.speedup is not None:
            lines.append(f"- **Measured speedup**: `{self.speedup:.2f}x`")

        ulp_s = (
            str(self.max_ulp_err) if self.max_ulp_err is not None else "n/a"
        )
        lines.extend(
            [
                "",
                "### Verification Summary",
                "",
                "| Gate | Status | Detail |",
                "| --- | --- | --- |",
                (
                    f"| Formal obligations | **{ob_status}** | "
                    f"{decided} decided, {tested} tested, {assumed} assumed, "
                    f"{refuted} refuted, {open_ct} open ({total_ob} total) |"
                ),
                (
                    f"| Symbolic equivalence | **{sym_status}** | "
                    f"{self.symbolic_detail} |"
                ),
                (
                    f"| Differential parity | **{diff_status}** | "
                    f"max_abs={_fmt_err(self.max_abs_err)}, "
                    f"max_rel={_fmt_err(self.max_rel_err)}, "
                    f"max_ulp={ulp_s} |"
                ),
            ]
        )

        if self.cost_report is not None:
            cr = self.cost_report
            wg = cr.get("wg")
            occ = cr.get("occupancy_pct")
            occ_s = f"{occ:.1f}%" if isinstance(occ, int | float) else "n/a"
            high_w = cr.get("high_warnings", ())
            hw_count = len(high_w) if isinstance(high_w, list | tuple) else int(high_w)
            cost_status = "PASS" if hw_count == 0 else f"WARN ({hw_count} high)"
            cost_detail = (
                f"wg={wg if wg is not None else 'sym'}, occ={occ_s}, "
                f"local={cr.get('local_bytes', 0)}B, "
                f"private={cr.get('private_bytes', 0)}B, "
                f"est_regs={cr.get('est_regs', 0)}, "
                f"barriers={cr.get('barriers', 0)}"
            )
            lines.append(f"| Static cost model | **{cost_status}** | {cost_detail} |")

        if self.failure_witness:
            lines.extend(
                [
                    "",
                    "### Failure Witness",
                    "",
                    "```text",
                    self.failure_witness,
                    "```",
                ]
            )

        if self.cost_report and self.cost_report.get("high_warnings"):
            hw = self.cost_report["high_warnings"]
            if isinstance(hw, list | tuple) and hw:
                lines.extend(["", "### High-Severity Cost Warnings", ""])
                for item in hw:
                    lines.append(f"- {item}")

        if self.warnings:
            lines.extend(["", "### Migration Warnings", ""])
            for warn in self.warnings:
                lines.append(f"- {warn}")

        return "\n".join(lines) + "\n"

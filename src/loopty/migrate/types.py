"""Core stdlib-only data structures for :mod:`loopty.migrate`."""

from __future__ import annotations

import json
import linecache
import math
from dataclasses import dataclass, field, fields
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
    """Execute ``draft.full_source`` in a fresh namespace registered with linecache."""
    global _SYNTHETIC_COUNTER
    _SYNTHETIC_COUNTER += 1
    filename = f"<loopty.migrate:{draft.kernel_name}#{_SYNTHETIC_COUNTER}>"
    lines = draft.full_source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    linecache.cache[filename] = (len(draft.full_source), None, lines, filename)
    namespace: dict[str, Any] = {"__name__": f"loopty_migrated_{draft.kernel_name}"}
    exec(compile(draft.full_source, filename, "exec"), namespace)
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
        return kern, (sched_fn() if callable(sched_fn) else None)


def _json_safe(value: Any) -> Any:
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
    return "0.0" if value == 0.0 else f"{value:.3e}"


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
        return _json_safe({f.name: getattr(self, f.name) for f in fields(self)})

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this certificate as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        """Render a PR-ready Markdown verification review card."""
        verdict = "PASS" if self.passed else "FAIL"
        ob = self.obligations_summary
        ob_keys = ("decided", "tested", "assumed", "refuted", "open")
        decided, tested, assumed, refuted, open_ct = (ob.get(k, 0) for k in ob_keys)
        ob_status = "PASS" if refuted == 0 else "FAIL"
        sym_status = {
            "proved": "PROVED",
            "differential_only": "DIFFERENTIAL ONLY",
            "failed": "FAIL",
            "skipped": "SKIPPED",
        }.get(self.symbolic_equivalence, self.symbolic_equivalence.upper())
        if self.differential_passed is None:
            diff_status = "SKIPPED"
        else:
            tag = "PASS" if self.differential_passed else "FAIL"
            diff_status = f"{tag} ({self.cases_tested} cases)"
        loc_delta = self.loopty_loc - self.legacy_loc
        loc_sign = "+" if loc_delta > 0 else ""
        ulp_s = str(self.max_ulp_err) if self.max_ulp_err is not None else "n/a"

        lines = [
            f"## Loopty Migration Certificate: `{self.kernel_name}` ({verdict})",
            "",
            f"- **Source kind**: `{self.source_kind}`",
            f"- **Overall verdict**: **{verdict}**",
            (
                f"- **Code size**: {self.legacy_loc} legacy LOC -> "
                f"{self.loopty_loc} Loopty LOC ({loc_sign}{loc_delta})"
            ),
        ]
        if self.speedup is not None:
            lines.append(f"- **Measured speedup**: `{self.speedup:.2f}x`")

        total_ob = decided + tested + assumed + refuted + open_ct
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
                f"| Symbolic equivalence | **{sym_status}** | {self.symbolic_detail} |",
                (
                    f"| Differential parity | **{diff_status}** | "
                    f"max_abs={_fmt_err(self.max_abs_err)}, "
                    f"max_rel={_fmt_err(self.max_rel_err)}, max_ulp={ulp_s} |"
                ),
            ]
        )

        if self.cost_report is not None:
            cr = self.cost_report
            wg, occ = cr.get("wg"), cr.get("occupancy_pct")
            occ_s = f"{occ:.1f}%" if isinstance(occ, int | float) else "n/a"
            high_w = cr.get("high_warnings", ())
            hw_count = len(high_w) if isinstance(high_w, list | tuple) else int(high_w)
            cost_status = "PASS" if hw_count == 0 else f"WARN ({hw_count} high)"
            lines.append(
                f"| Static cost model | **{cost_status}** | "
                f"wg={wg if wg is not None else 'sym'}, occ={occ_s}, "
                f"local={cr.get('local_bytes', 0)}B, "
                f"private={cr.get('private_bytes', 0)}B, "
                f"est_regs={cr.get('est_regs', 0)}, barriers={cr.get('barriers', 0)} |"
            )

        if self.failure_witness:
            lines.extend(
                ["", "### Failure Witness", "", "```text", self.failure_witness, "```"]
            )
        hw = self.cost_report.get("high_warnings") if self.cost_report else None
        if isinstance(hw, list | tuple) and hw:
            lines.extend(
                ["", "### High-Severity Cost Warnings", "", *(f"- {w}" for w in hw)]
            )
        if self.warnings:
            lines.extend(
                ["", "### Migration Warnings", "", *(f"- {w}" for w in self.warnings)]
            )
        return "\n".join(lines) + "\n"

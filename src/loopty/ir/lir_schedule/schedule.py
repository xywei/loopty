# SPDX-License-Identifier: MIT
"""Core ``LIRSchedule`` container, region discovery, lineage, and navigation."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from loopty.ir.lir import (
    LIRAffineRegion,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRStmt,
    LIRWhile,
    verify_lir,
)
from loopty.ir.region_lineage import (
    RegionHandle,
    RegionLineage,
    RegionLineageEdge,
    build_semantic_path,
    format_region_table,
    resolve_region_selector,
)

from .analysis import _analyze_effects, _find_loops, _resolve_single_loop
from .compile import _CompileAndBridgeMixin
from .regions import _discover_regions, _enclosing_region_at_path
from .structural import _StructuralTransformsMixin
from .transforms import _ParallelAndMultilayerMixin
from .types import (
    _VALID_LIR_REGION_NAME_RE,
    LIRAffineRegionInfo,
    LIRTransformError,
    LIRTransformRecord,
)


class LIRSchedule(
    _StructuralTransformsMixin,
    _ParallelAndMultilayerMixin,
    _CompileAndBridgeMixin,
):
    """Immutable, checked structural schedule over a non-polyhedral :class:`LIRKernel`.

    When to use / Gotchas:
        - Wraps ``@kernel(non_polyhedral=True)`` (``while``, CSR/ragged loops,
          ``local_scratch``, ``@loopty.foreign`` calls) and runs
          :func:`~loopty.ir.lir.verify_lir` after every transform.
        - Use :meth:`hoist_invariant`, :meth:`parallelize_disjoint`,
          :meth:`schedule_dynamic`, :meth:`stage_gather`, and :meth:`on_region`
          to optimize outer non-affine control flow while delegating inner
          affine regions to :class:`~loopty.Schedule` / ``loopy``.
        - Every step records an explicit evidence label in :attr:`history`.

    Example::

        sched = (
            LIRSchedule(csr_knl.to_lir())
            .hoist_invariant("row")
            .parallelize_disjoint("row")
            .schedule_dynamic("row", policy="guided")
        )
        fast = sched.compile(openmp=True)

    Evidence:
        ``verify_lir`` + ``structural-checked`` (or ``ISL-decided`` on lifted
        affine regions; ``readback-checked`` on compiled C99;
        ``external-ffi-unverified`` if invoking ``@loopty.foreign``).
    """

    def __init__(
        self,
        kernel: LIRKernel,
        *,
        _history: tuple[LIRTransformRecord, ...] = (),
        _callees: tuple[LIRKernel, ...] = (),
        _preset_report: Any = None,
        _lineage: RegionLineage | None = None,
        _ftz_mode: str = "off",
        _ftz_enabled: bool = False,
    ) -> None:
        if not isinstance(kernel, LIRKernel):
            raise TypeError(
                f"LIRSchedule expects an LIRKernel, got {type(kernel).__name__}"
            )
        errors = verify_lir(kernel)
        if errors:
            raise LIRTransformError(
                f"LIRKernel {kernel.name!r} failed verify_lir: " + "; ".join(errors)
            )
        self._kernel = kernel
        self._history = tuple(_history)
        self._callees = tuple(_callees)
        self._preset_report = _preset_report
        self._ftz_mode = _ftz_mode
        self._ftz_enabled = bool(_ftz_enabled)
        if _lineage is None:
            all_regs = _discover_regions(
                kernel, require_loop=False, include_non_affine=True
            )
            self._lineage = RegionLineage(
                edges=(),
                active=tuple(r.to_handle() for r in all_regs),
            )
        else:
            self._lineage = _lineage

    @property
    def preset(self) -> Any:
        """The :class:`~loopty.schedule.presets.PresetReport`, if preset-built."""
        return self._preset_report

    def _with_preset_report(self, report: Any) -> LIRSchedule:
        return LIRSchedule(
            self._kernel,
            _history=self._history,
            _callees=self._callees,
            _preset_report=report,
            _lineage=self._lineage,
            _ftz_mode=self._ftz_mode,
            _ftz_enabled=self._ftz_enabled,
        )

    @property
    def ftz_mode(self) -> str:
        """Configured MXCSR FTZ+DAZ mode (``'on'``, ``'off'``, or ``'auto'``)."""
        return self._ftz_mode

    @property
    def ftz_enabled(self) -> bool:
        """Whether scoped MXCSR FTZ+DAZ lowering is active on this schedule."""
        return self._ftz_enabled

    def with_ftz(
        self,
        mode: str = "on",
        *,
        float_cert: Any = None,
    ) -> LIRSchedule:
        """Configure opt-in scoped x86 MXCSR FTZ+DAZ subnormal flushing.

        When active (``mode='on'``, or ``mode='auto'`` on narrow floats /
        subnormal-risk ``float_cert``), generated C99 saves MXCSR on entry,
        enables FTZ+DAZ, restores MXCSR before exit, and tags evidence
        provenance with ``'fp_relaxed'``.
        """
        from loopty.ir.lir._ftz_c import (
            FTZ_EVIDENCE_LABEL,
            normalize_ftz_mode,
            resolve_ftz_enabled,
        )

        norm = normalize_ftz_mode(mode)
        dtypes = [p.dtype for p in self._kernel.params]
        enabled = resolve_ftz_enabled(norm, dtypes, float_cert=float_cert)
        if enabled:
            rec = LIRTransformRecord(
                transform="with_ftz",
                target=self._kernel.name,
                evidence=FTZ_EVIDENCE_LABEL,
                details=f"scoped MXCSR FTZ+DAZ enabled (mode={norm!r})",
            )
            new_hist = (*self._history, rec)
        else:
            new_hist = tuple(
                r for r in self._history if r.transform != "with_ftz"
            )
        return LIRSchedule(
            self._kernel,
            _history=new_hist,
            _callees=self._callees,
            _preset_report=self._preset_report,
            _lineage=self._lineage,
            _ftz_mode=norm,
            _ftz_enabled=enabled,
        )

    def apply_preset(self, preset: Any, **overrides: Any) -> LIRSchedule:
        """Apply a named checked transform preset to this ``LIRSchedule``."""
        presets_mod = importlib.import_module("loopty.schedule.presets")
        return presets_mod.apply_preset(self, preset, **overrides)

    @property
    def has_foreign_calls(self) -> bool:
        """Whether this schedule or any callee invokes an external FFI routine."""
        from loopty.ir.lir._foreign_c import has_foreign_calls

        return has_foreign_calls(self._kernel, self._callees)

    @property
    def evidence(self) -> tuple[str, ...]:
        """Honest evidence provenance labels for this schedule."""
        from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL

        labels: list[str] = []
        for rec in self._history:
            if rec.evidence and rec.evidence not in labels:
                labels.append(rec.evidence)
        if self.has_foreign_calls:
            labels = [
                lbl
                for lbl in labels
                if lbl not in ("ISL-decided", "Lean-proved")
            ]
            if FOREIGN_EVIDENCE_LABEL not in labels:
                labels.append(FOREIGN_EVIDENCE_LABEL)
        elif not labels:
            labels.append("structural-checked")
        if self._ftz_enabled and "fp_relaxed" not in labels:
            labels.append("fp_relaxed")
        return tuple(labels)

    def explain(self) -> str:
        """Return a human-readable summary of applied transforms and evidence."""
        lines = [
            f"LIRSchedule(kernel={self._kernel.name!r}, "
            f"regions={[r.name for r in self.regions()]}, "
            f"evidence={list(self.evidence)})",
            "Transform history:",
        ]
        if self._history:
            for rec in self._history:
                detail = f" -- {rec.details}" if rec.details else ""
                lines.append(
                    f"  - {rec.transform}({rec.target!r}) [{rec.evidence}]{detail}"
                )
        else:
            lines.append("  (identity LIR schedule)")
        if self._lineage.edges:
            lines.append("Region lineage:")
            for edge in self._lineage.edges:
                lines.append(f"  - {edge.format_edge()}")
        if self._preset_report is not None:
            lines.append("")
            lines.append(self._preset_report.explain())
        return "\n".join(lines)

    @property
    def kernel(self) -> LIRKernel:
        """The current structural-checked :class:`LIRKernel`."""
        return self._kernel

    @property
    def history(self) -> tuple[LIRTransformRecord, ...]:
        """Immutable tuple of all transforms, evidence labels, and contracts."""
        return self._history

    @property
    def callees(self) -> tuple[LIRKernel, ...]:
        """Outlined or called helper kernels attached to this schedule."""
        return self._callees

    def _next(
        self,
        new_kernel: LIRKernel,
        record: LIRTransformRecord,
        *,
        callees: tuple[LIRKernel, ...] | None = None,
        lineage_edge: RegionLineageEdge | None = None,
    ) -> LIRSchedule:
        errors = verify_lir(new_kernel)
        if errors:
            raise LIRTransformError(
                f"Internal verification failure after {record.transform} on "
                f"{record.target!r}: " + "; ".join(errors)
            )
        new_all = _discover_regions(
            new_kernel, require_loop=False, include_non_affine=True
        )
        new_handles = tuple(r.to_handle() for r in new_all)
        new_lineage = self._lineage.with_update(
            active=new_handles,
            edge=lineage_edge,
        )
        return LIRSchedule(
            new_kernel,
            _history=(*self._history, record),
            _callees=self._callees if callees is None else callees,
            _lineage=new_lineage,
            _ftz_mode=self._ftz_mode,
            _ftz_enabled=self._ftz_enabled,
        )

    # -----------------------------------------------------------------------
    # Region Discovery, First-Class Addressing & Region Lineage DAG
    # -----------------------------------------------------------------------

    def regions(
        self,
        *,
        require_loop: bool = True,
        include_non_affine: bool = False,
    ) -> tuple[LIRAffineRegionInfo, ...]:
        """Re-discover regions (affine by default, or all if ``include_non_affine``)."""
        return _discover_regions(
            self._kernel,
            require_loop=require_loop,
            include_non_affine=include_non_affine,
        )

    def _all_region_infos(self) -> tuple[LIRAffineRegionInfo, ...]:
        return _discover_regions(
            self._kernel, require_loop=False, include_non_affine=True
        )

    def region(
        self,
        name: str | RegionHandle | None = None,
        *,
        writes: str | None = None,
        reads: str | None = None,
        loop: str | None = None,
        affine: bool | None = None,
    ) -> RegionHandle:
        """Address a region by explicit anchor, semantic path, or structural selector.

        Raises :class:`StaleRegionError` if ``name`` was superseded by a prior
        transform, or :class:`AmbiguousRegionError` if >1 active region matches.
        """
        handles = tuple(r.to_handle() for r in self._all_region_infos())
        return resolve_region_selector(
            handles,
            self._lineage,
            name=name,
            writes=writes,
            reads=reads,
            loop=loop,
            affine=affine,
        )

    def show_regions(self) -> str:
        """Render a human-readable summary of active regions and lineage DAG."""
        handles = tuple(r.to_handle() for r in self._all_region_infos())
        return format_region_table(
            handles,
            lineage=self._lineage,
            title=f"Regions of {self._kernel.name}",
        )

    def region_lineage(self) -> RegionLineage:
        """Return the immutable Region Lineage DAG for this schedule."""
        return self._lineage

    def _resolve_loop_or_region(
        self,
        target: str | RegionHandle,
        *,
        allow_while: bool = False,
        transform_name: str,
    ) -> tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, str | None]:
        """Resolve ``target`` as a loop var, dot-path, or active region handle."""
        tname = (
            (target.hierarchical_path or target.id)
            if isinstance(target, RegionHandle)
            else target
        )
        if self._lineage.is_stale(tname):
            raise self._lineage.make_stale_error(tname)

        matches = _find_loops(self._kernel, tname, allow_while=allow_while)
        if len(matches) == 1:
            path, idx, node, _ = matches[0]
            enc = _enclosing_region_at_path(self._kernel, path, idx)
            parent_reg_id = enc[2].name if enc is not None else None
            return path, idx, node, parent_reg_id
        if len(matches) > 1:
            path, idx, node = _resolve_single_loop(
                self._kernel,
                tname,
                allow_while=allow_while,
                transform_name=transform_name,
            )
            enc = _enclosing_region_at_path(self._kernel, path, idx)
            return path, idx, node, (enc[2].name if enc is not None else None)

        # Try resolving as an active region handle (explicit anchor, hierarchical
        # path, or semantic path).
        all_regs = self._all_region_infos()
        exact_regs = [
            r
            for r in all_regs
            if r.name == tname or (r.hierarchical_path and r.hierarchical_path == tname)
        ]
        reg_matches = (
            exact_regs
            if exact_regs
            else [r for r in all_regs if r.to_handle().matches_name(tname)]
        )
        if len(reg_matches) > 1:
            from loopty.ir.region_lineage import AmbiguousRegionError

            raise AmbiguousRegionError(
                f"{transform_name}: region query {tname!r} matched "
                f"{len(reg_matches)} regions:\n  "
                + "\n  ".join(r.to_handle().summary_line() for r in reg_matches),
                matches=[r.to_handle() for r in reg_matches],
                selector={"name": tname},
            )
        if len(reg_matches) == 1:
            reg = reg_matches[0]
            reg_lineage_id = reg.hierarchical_path or reg.name
            inner_block = (
                reg.region_node.body if reg.region_node is not None else reg.stmts
            )
            inner_path = (
                (*reg.path, reg.stmt_slice[0], "region")
                if reg.region_node is not None
                else reg.path
            )
            loop_type: Any = (LIRFor, LIRWhile) if allow_while else LIRFor
            for sub_i, sub_s in enumerate(inner_block):
                if isinstance(sub_s, loop_type):
                    if reg.region_node is not None:
                        return inner_path, sub_i, sub_s, reg_lineage_id
                    return reg.path, reg.stmt_slice[0] + sub_i, sub_s, reg_lineage_id
                if (
                    isinstance(sub_s, LIRAffineRegion)
                    and len(sub_s.body) == 1
                    and isinstance(sub_s.body[0], loop_type)
                ):
                    return (
                        (*inner_path, sub_i, "region"),
                        0,
                        sub_s.body[0],
                        reg_lineage_id,
                    )

        path, idx, node = _resolve_single_loop(
            self._kernel, tname, allow_while=allow_while, transform_name=transform_name
        )
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        return path, idx, node, (enc[2].name if enc is not None else None)

    def _semantic_id_for_loop(
        self,
        path: tuple[int | str, ...],
        idx: int,
        loop_node: LIRFor,
        parent_reg_id: str | None,
    ) -> tuple[str, str]:
        """Return ``(lineage_parent_id, valid_lir_stem)`` for a loop transform."""
        if parent_reg_id is not None:
            leaf = parent_reg_id.rsplit("/", 1)[-1]
            stem = leaf if _VALID_LIR_REGION_NAME_RE.match(leaf) else loop_node.var
            return parent_reg_id, stem
        enc_loops: list[str] = []
        block: Sequence[LIRStmt] = self._kernel.body
        k = 0
        while k < len(path):
            p_i = path[k]
            p_b = path[k + 1]
            assert isinstance(p_i, int) and isinstance(p_b, str)
            node = block[p_i]
            if p_b == "for":
                assert isinstance(node, LIRFor)
                enc_loops.append(node.var)
                block = node.body
            elif p_b == "while":
                assert isinstance(node, LIRWhile)
                enc_loops.append(node.name or "while")
                block = node.body
            elif p_b == "then":
                assert isinstance(node, LIRIf)
                block = node.then_body
            elif p_b == "else":
                assert isinstance(node, LIRIf)
                block = node.else_body
            elif p_b == "region":
                assert isinstance(node, LIRAffineRegion)
                block = node.body
            k += 2
        eff = _analyze_effects((loop_node,))
        sem = build_semantic_path(
            enc_loops, eff.loop_vars, sorted(eff.bufs_written), fallback=loop_node.var
        )
        return sem, loop_node.var

    def __repr__(self) -> str:
        return (
            f"LIRSchedule(kernel={self._kernel.name!r}, "
            f"transforms={len(self._history)}, "
            f"regions={[r.name for r in self.regions()]})"
        )

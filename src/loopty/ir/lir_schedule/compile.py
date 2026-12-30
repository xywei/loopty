# SPDX-License-Identifier: MIT
"""Region bridging, arena planning, codegen, compilation, and AOT lowering mixin."""

from __future__ import annotations

import importlib
import inspect
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from loopty.ir.lir import (
    LIRAffineRegion,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRKernelCall,
    LIRStmt,
    LIRVar,
    emit_c,
    optimize_lir,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    RegionHandle,
    RegionLineage,
    RegionLineageEdge,
)

from .analysis import (
    _analyze_effects,
    _collect_scope_at_path,
    _replace_slice_at_path,
    _rewrite_addr_spaces_stmts,
)
from .lift import lift_region_to_schedule
from .regions import (
    _build_region_wrapper,
    _synthesize_standalone_kernel_from_region,
)
from .types import (
    CompiledLIRKernel,
    LIRAffineRegionInfo,
    LIRTransformError,
    LIRTransformRecord,
)


class _CompileAndBridgeMixin:
    """Region specialization, arena planning, compilation, and AOT methods."""

    if TYPE_CHECKING:
        _kernel: LIRKernel
        _callees: tuple[LIRKernel, ...]
        _lineage: RegionLineage

        def _next(
            self,
            new_kernel: LIRKernel,
            record: LIRTransformRecord,
            *,
            callees: tuple[LIRKernel, ...] | None = None,
            lineage_edge: RegionLineageEdge | None = None,
        ) -> Self: ...
        def regions(
            self,
            *,
            require_loop: bool = True,
            include_non_affine: bool = False,
        ) -> tuple[LIRAffineRegionInfo, ...]: ...
        def _all_region_infos(self) -> tuple[LIRAffineRegionInfo, ...]: ...
        def fuse(
            self,
            first: str | RegionHandle,
            second: str | RegionHandle,
            *,
            name: str | None = None,
        ) -> Self: ...
        def apply_preset(self, preset: Any, **overrides: Any) -> Self: ...

    # -----------------------------------------------------------------------
    # Bidirectional Bridge: on_region & specialize_region_with_loopy
    # -----------------------------------------------------------------------

    def _find_region_info(
        self, name: str | RegionHandle
    ) -> LIRAffineRegionInfo:
        query = (
            (name.hierarchical_path or name.id)
            if isinstance(name, RegionHandle)
            else name
        )
        if self._lineage.is_stale(query):
            raise self._lineage.make_stale_error(query)
        regions = self.regions(require_loop=False)
        exact = [
            reg
            for reg in regions
            if reg.name == query
            or (reg.hierarchical_path and reg.hierarchical_path == query)
        ]
        if len(exact) == 1:
            return exact[0]
        matches = [
            reg
            for reg in regions
            if reg.to_handle().matches_name(query)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            from loopty.ir.region_lineage import AmbiguousRegionError

            raise AmbiguousRegionError(
                f"Affine region query {query!r} matched {len(matches)} regions:\n  "
                + "\n  ".join(r.to_handle().summary_line() for r in matches),
                matches=[r.to_handle() for r in matches],
                selector={"name": query},
            )
        # Check if it refers to a non-affine region to give a crisp diagnostic.
        all_regs = self._all_region_infos()
        for reg in all_regs:
            if not reg.is_affine and reg.to_handle().matches_name(query):
                raise LIRTransformError(
                    f"Region {query!r} is currently {NON_AFFINE_STATUS} and cannot "
                    "be lifted directly to Schedule; shape it first with "
                    "stage_gather(), fission(), or chunk_ragged()."
                )
        avail = [r.hierarchical_path or r.name for r in regions]
        raise LIRTransformError(
            f"Affine region {query!r} not found in kernel {self._kernel.name!r}; "
            f"available regions: {avail}"
        )

    def on_region(
        self,
        name: str,
        fn: Callable[[Any], Any],
        *,
        optimize: bool = True,
        outline: bool = False,
        certify: bool = False,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        target: str = "c",
    ) -> Self:
        """Lift region ``name`` to ``Schedule``, apply ``fn``, and splice back.

        1. Locates the named :class:`LIRAffineRegion` (or auto-discovered affine
           island, including newly created islands from ``stage_gather``,
           ``fission``, or ``chunk_ragged``).
        2. Lifts it to a real :class:`~loopty.schedule.Schedule`.
        3. Applies ``fn(sched)`` (supporting ``.tile``, ``.split``,
           ``.interchange``, ``.vectorize``, ``.unroll``, ``.cache_private``,
           S2 ISL checks, and optional ``.certify()``).
        4. Lowers back to ``LIR`` via ``lower_schedule_to_lir`` (enforcing S2
           and optional L2 Lean certification) and optionally runs
           :func:`~loopty.ir.lir.optimize_lir`.
        5. Verifies effect-boundary preservation and splices the optimized
           region inline (or as an outlined ``LIRKernelCall`` if ``outline=True``).
        """
        info = self._find_region_info(name)
        vars_scope, bufs_scope = _collect_scope_at_path(
            self._kernel, info.path, info.stmt_slice[0]
        )

        reg_node = (
            info.region_node
            if info.region_node is not None
            else _build_region_wrapper(
                info.name,
                info.stmts,
                vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
        )

        sub_kernel, promoted_spaces = _synthesize_standalone_kernel_from_region(
            reg_node,
            vars_scope=vars_scope,
            bufs_scope=bufs_scope,
            name=info.name,
        )
        lifted_sched = lift_region_to_schedule(sub_kernel, target=target)

        # Invoke user callback `fn(sched)`.
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        transformed_sched = (
            fn(lifted_sched) if len(pos_params) <= 1 else fn(lifted_sched, lifted_sched)
        )
        if transformed_sched is None:
            raise LIRTransformError(
                f"on_region({name!r}): transform callback returned None; "
                "return the transformed Schedule"
            )

        # Lower back to LIR and capture whether Lean certified >= 1 step.
        lir_lower_mod = importlib.import_module("loopty.backends.lir_lower")
        lowered_sub: LIRKernel
        lean_proved: bool
        lowered_sub, lean_proved = lir_lower_mod._lower_schedule_to_lir_with_cert(
            transformed_sched,
            check_soundness=True,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
        )
        if optimize:
            lowered_sub = optimize_lir(lowered_sub)

        # Verify effect-boundary preservation against original region outputs.
        lowered_eff = _analyze_effects(lowered_sub.body)
        sub_buf_params = {p.name for p in sub_kernel.params if p.is_buffer}
        written_external = lowered_eff.bufs_written & sub_buf_params
        unexpected_writes = written_external - set(info.outputs)
        if unexpected_writes:
            raise LIRTransformError(
                f"on_region({name!r}): transformed region writes buffer(s) "
                f"{sorted(unexpected_writes)} outside original region outputs "
                f"{list(info.outputs)}"
            )

        # Classify evidence honestly.
        evidence: str
        if certify and lean_proved:
            evidence = "Lean-proved"
        elif getattr(transformed_sched, "_steps", ()) or getattr(
            transformed_sched, "_records", ()
        ):
            evidence = "ISL-decided"
        else:
            evidence = "structural-checked"

        new_callees = self._callees
        replacement_stmt: LIRStmt
        if outline:
            call_args: list[LIRExpr | str] = []
            for p in lowered_sub.params:
                if p.is_buffer:
                    call_args.append(p.name)
                else:
                    call_args.append(LIRVar(p.name, p.dtype))
            replacement_stmt = LIRKernelCall(
                callee=lowered_sub.name,
                args=tuple(call_args),
                is_outlined_region=True,
            )
            # Replace existing callee of the same name if re-specializing.
            filtered = tuple(c for c in self._callees if c.name != lowered_sub.name)
            new_callees = (*filtered, lowered_sub)
        else:
            # Restore original enclosing address spaces for PRIVATE/SHARED buffers.
            restored_spaces = {
                bname: bufs_scope[bname].address_space
                for bname in promoted_spaces
                if bname in bufs_scope
            }
            spliced_body = (
                _rewrite_addr_spaces_stmts(lowered_sub.body, restored_spaces)
                if restored_spaces
                else lowered_sub.body
            )
            replacement_stmt = LIRAffineRegion(
                name=info.name,
                body=spliced_body,
                inputs=reg_node.inputs,
                outputs=reg_node.outputs,
                params=reg_node.params,
            )

        new_body = _replace_slice_at_path(
            self._kernel.body, info.path, info.stmt_slice, (replacement_stmt,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        step_names = tuple(
            st[0]
            for st in getattr(transformed_sched, "_steps", ())
            if isinstance(st, tuple) and st
        )
        target_name = name.id if isinstance(name, RegionHandle) else name
        lineage_edge = RegionLineageEdge(
            transform="on_region",
            parents=(info.name,),
            children=(info.name,),
            child_statuses=((info.name, AFFINE_STATUS),),
            details=f"scheduled via Schedule (steps={list(step_names)})",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="on_region",
                target=target_name,
                evidence=evidence,
                details=(
                    f"transformed affine region {target_name!r} via Schedule "
                    f"(steps={list(step_names)}, opt={optimize}, outline={outline})"
                ),
            ),
            callees=new_callees,
            lineage_edge=lineage_edge,
        )

    def specialize_region_with_loopy(
        self,
        name: str,
        *,
        transform_fn: Callable[[Any], Any] | Sequence[Any] | None = None,
        target: str | Any = "c",
    ) -> tuple[Any, Any]:
        """Outline region ``name`` and specialize it via ``LoopyBackend``.

        Returns ``(outlined_program, specialized_loopy_region)`` directly from
        :mod:`loopty.backends.loopy_outline` without importing ``loopy`` until
        this method is actually called.
        """
        info = self._find_region_info(name)
        outline_mod = importlib.import_module("loopty.backends.loopy_outline")
        cand = outline_mod.AffineRegionCandidate(
            region_id=info.name,
            path=info.path,
            stmt_slice=info.stmt_slice,
            stmts=info.stmts,
            explicit=info.explicit,
            inputs=info.inputs,
            outputs=info.outputs,
            read_write=info.read_write,
            scalar_params=info.params,
            loop_vars=info.loop_vars,
        )
        outlined = outline_mod.outline_affine_region(self._kernel, cand, name=name)
        if transform_fn is None:
            transforms: Sequence[Any] = ()
        elif callable(transform_fn):
            transforms = (transform_fn,)
        else:
            transforms = tuple(transform_fn)
        spec = outline_mod.specialize_region_with_loopy(
            outlined.regions[name],
            transforms=transforms,
            target=target,
        )
        return outlined, spec

    # -----------------------------------------------------------------------
    # Pure-LIR Codegen, Compilation, Execution & AOT Bridge (ZERO loopy)
    # -----------------------------------------------------------------------

    def emit_c(
        self,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        emit_callee_defs: bool = True,
    ) -> str:
        """Emit standalone pure-LIR C99 source (zero ``loopy``)."""
        c_src = emit_c(
            self._kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=self._callees,
            emit_callee_defs=emit_callee_defs,
        )
        if getattr(self, "_ftz_enabled", False):
            from loopty.ir.lir._ftz_c import wrap_c_ftz_daz

            c_src = wrap_c_ftz_daz(c_src, entry_name=self._kernel.name)
        return c_src

    # -----------------------------------------------------------------------
    # Multi-Stage Arena Plan, Stage Fusion & Unified AOT Build
    # -----------------------------------------------------------------------

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        """Compute a liveness-colored zero-``malloc`` :class:`ArenaPlan`."""
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        arena_mod = importlib.import_module("loopty.pipeline.arena")
        ArenaAllocation = arena_mod.ArenaAllocation
        ArenaPlan = arena_mod.ArenaPlan
        align_up = arena_mod.align_up

        size_map = dict(sizes or {})

        # Collect body-local buffer allocations and top-level stage statements.
        alloc_specs: dict[str, LIRAlloc] = {}
        stage_stmts: list[LIRStmt] = []
        for st in self._kernel.body:
            if isinstance(st, LIRAlloc) and st.is_buffer:
                alloc_specs[st.name] = st
            else:
                stage_stmts.append(st)

        if not alloc_specs:
            return ArenaPlan(
                allocations={},
                alignment=alignment,
                naive_scratch_bytes=0,
                arena_bytes=0,
            )

        # Compute exact [first_write, last_read] stage intervals per local buffer.
        intervals: dict[str, list[int]] = {}
        for st_idx, st in enumerate(stage_stmts):
            eff = _analyze_effects((st,))
            touched = (eff.bufs_read | eff.bufs_written) & set(alloc_specs)
            for bname in touched:
                if bname not in intervals:
                    intervals[bname] = [st_idx, st_idx]
                else:
                    intervals[bname][1] = st_idx

        def _eval_dim(expr: LIRExpr) -> int:
            if isinstance(expr, LIRConst) and isinstance(expr.value, int):
                return int(expr.value)
            if isinstance(expr, LIRVar):
                if expr.name not in size_map:
                    raise ValueError(
                        f"arena_plan(): concrete size required for symbolic dim "
                        f"{expr.name!r} (pass sizes={{{expr.name!r}: ...}})"
                    )
                return int(size_map[expr.name])
            if isinstance(expr, LIRBinary):
                lv = _eval_dim(expr.left)
                rv = _eval_dim(expr.right)
                if expr.op == "+":
                    return lv + rv
                if expr.op == "-":
                    return lv - rv
                if expr.op == "*":
                    return lv * rv
                if expr.op == "//":
                    return lv // rv
            raise ValueError(f"arena_plan(): cannot evaluate shape dim {expr!r}")

        entries: list[tuple[str, int, int, int, int, tuple[int, ...], str]] = []
        naive_bytes = 0
        for bname, alloc in alloc_specs.items():
            shape_vals = tuple(_eval_dim(d) for d in alloc.shape)
            numel = 1
            for d in shape_vals:
                numel *= d
            nbytes = numel * alloc.dtype.byte_width
            aligned_nbytes = align_up(max(nbytes, 1), alignment)
            naive_bytes += aligned_nbytes
            fw, lr = intervals.get(bname, [0, max(len(stage_stmts) - 1, 0)])
            entries.append(
                (bname, fw, lr, nbytes, aligned_nbytes, shape_vals, alloc.dtype.scalar)
            )
        entries.sort(key=lambda item: (item[1], -item[4], item[0]))

        allocs: dict[str, Any] = {}
        arena_bytes = 0
        for bname, fw, lr, nbytes, aligned_nbytes, shape_vals, dtype_str in entries:
            active = [
                o
                for o in allocs.values()
                if o.first_write <= lr and fw <= o.last_read
            ]
            used_colors = {o.color for o in active}
            color = 0
            while color in used_colors:
                color += 1
            cand = 0
            ranges = sorted((o.offset, o.offset + o.aligned_nbytes) for o in active)
            for sb, eb in ranges:
                if cand + aligned_nbytes <= sb:
                    break
                if cand < eb:
                    cand = align_up(eb, alignment)
            allocs[bname] = ArenaAllocation(
                name=bname,
                offset=cand,
                nbytes=nbytes,
                aligned_nbytes=aligned_nbytes,
                first_write=fw,
                last_read=lr,
                color=color,
                dtype=dtype_str,
                shape=shape_vals,
            )
            arena_bytes = max(arena_bytes, align_up(cand + aligned_nbytes, alignment))

        plan = ArenaPlan(
            allocations=allocs,
            alignment=alignment,
            naive_scratch_bytes=naive_bytes,
            arena_bytes=arena_bytes,
        )
        plan.verify_disjoint()
        return plan

    def fuse_stages(
        self,
        first: str | RegionHandle,
        second: str | RegionHandle | None = None,
        *,
        name: str | None = None,
    ) -> Self:
        """Checked producer-consumer fusion of two adjacent stages/regions."""
        if (
            second is None
            and isinstance(first, Sequence)
            and not isinstance(first, str)
        ):
            items = tuple(first)
            if len(items) < 2:
                raise LIRTransformError(
                    "fuse_stages() requires at least two stage/region handles"
                )
            sched = self
            for nxt in items[1:]:
                sched = sched.fuse(items[0], nxt, name=name)
            return sched
        if second is None:
            raise LIRTransformError(
                "fuse_stages() requires two stage/region handles"
            )
        return self.fuse(first, second, name=name)

    def build_aot(
        self,
        *,
        name: str | None = None,
        output_dir: str | Path,
        target: str = "native",
        external_modules: Sequence[Any] = (),
        openmp: bool = True,
        arena_bytes: int | None = None,
        verify_readback: bool | str = True,
        **kwargs: Any,
    ) -> Any:
        """Build this schedule into an AOT native or WebAssembly library bundle."""
        aot_mod = importlib.import_module("loopty.backends.aot")
        lib_name = name or self._kernel.name
        aot_target = "c" if target in ("native", "c") else target
        spec = self.to_aot_spec(
            name=self._kernel.name,
            verify_readback=verify_readback,
        )
        return aot_mod.build_library(
            [spec],
            output_dir,
            name=lib_name,
            target=aot_target,
            openmp=False if aot_target == "wasm" else openmp,
            arena_bytes=arena_bytes,
            verify_readback=verify_readback,
            external_modules=external_modules,
            **kwargs,
        )

    def compile(
        self,
        target: str = "c",
        *,
        openmp: bool = False,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        extra_cflags: Sequence[str] = (),
        cache: bool = False,
        preset: Any = None,
        **preset_overrides: Any,
    ) -> Any:
        """Compile this scheduled kernel to a native shared library (zero ``loopy``)."""
        if target not in ("c", "native", "aot_native", "aot_wasm"):
            raise ValueError(
                f"LIRSchedule.compile(target={target!r}): expected 'c', "
                "'aot_native', or 'aot_wasm'"
            )
        sched = self
        eff_preset = preset
        if target in ("aot_native", "aot_wasm") and eff_preset is None:
            eff_preset = target
        if eff_preset is not None:
            ov = dict(preset_overrides)
            if openmp:
                ov.setdefault("openmp", True)
            sched = sched.apply_preset(eff_preset, **ov)
        report = getattr(sched, "_preset_report", None)
        hints = dict(report.compile_hints) if report is not None else {}
        if hints.get("backend") == "aot":
            aot_mod = importlib.import_module("loopty.backends.aot")
            aot_target = "wasm" if hints.get("aot_target") == "wasm" else "c"
            lib_name = (
                preset_overrides.get("lib_name")
                or hints.get("lib_name")
                or sched._kernel.name
            )
            out_dir = preset_overrides.get("output_dir") or hints.get("output_dir")
            if out_dir is None:
                out_dir = Path(tempfile.mkdtemp(prefix=f"loopty_aot_{lib_name}_"))
            spec = sched.to_aot_spec(
                name=sched._kernel.name,
                verify_readback=hints.get("verify_readback", True),
            )
            kw: dict[str, Any] = {
                "name": lib_name,
                "target": aot_target,
                "openmp": (
                    False
                    if aot_target == "wasm"
                    else bool(hints.get("openmp", openmp))
                ),
            }
            if hints.get("arena_bytes") is not None:
                kw["arena_bytes"] = int(hints["arena_bytes"])
            return aot_mod.build_library([spec], out_dir, **kw)
        if cache or eff_preset is not None:
            c_cache_mod = importlib.import_module("loopty.backends.c_cache")
            eff_omp = bool(openmp or hints.get("openmp", False))
            return c_cache_mod.compile_lir_c_cached(
                sched,
                cache=True if cache or eff_preset is not None else False,
                openmp=eff_omp,
                extra_flags=extra_cflags,
                optimize=False,
                verify_readback=hints.get("verify_readback", False),
                preset_record=report,
            )
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("No C compiler (cc/gcc/clang) found on PATH")
        c_src = sched.emit_c(
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            emit_callee_defs=True,
        )
        tmpdir = tempfile.TemporaryDirectory(prefix="loopty_lir_sched_")
        c_path = Path(tmpdir.name) / f"{sched._kernel.name}.c"
        so_path = Path(tmpdir.name) / f"lib{sched._kernel.name}.so"
        c_path.write_text(c_src, encoding="utf-8")

        from loopty.ir.lir._foreign_c import (
            collect_foreign_calls,
            collect_foreign_cflags,
            collect_foreign_link_flags,
        )

        fcalls = collect_foreign_calls(sched._kernel, sched._callees)
        ffi_cflags = collect_foreign_cflags(fcalls)
        ffi_link_flags = collect_foreign_link_flags(fcalls)

        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-fPIC",
            "-shared",
            *(("-fopenmp",) if openmp else ()),
            *ffi_cflags,
            *extra_cflags,
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
            *ffi_link_flags,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tmpdir.cleanup()
            raise RuntimeError(
                f"C99 compilation failed for {sched._kernel.name!r} "
                f"(exit {proc.returncode}):\n{proc.stderr}\n--- C99 source ---\n{c_src}"
            )
        return CompiledLIRKernel(
            sched._kernel,
            c_src,
            so_path,
            tmpdir,
            evidence=getattr(sched, "evidence", ()),
        )

    def execute(
        self,
        args: Mapping[str, Any],
        *,
        openmp: bool = False,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
    ) -> dict[str, Any]:
        """Compile and run this scheduled kernel natively via C99 (zero ``loopy``)."""
        compiled = self.compile(
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
        )
        try:
            return compiled.execute(args)
        finally:
            compiled.close()

    def to_aot_spec(
        self,
        *,
        name: str | None = None,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        certify: bool | None = None,
        verify_readback: bool | str | None = None,
        description: str = "",
    ) -> Any:
        """Package this scheduled kernel as an ``AOTKernelSpec`` (zero ``loopy``)."""
        aot_mod = importlib.import_module("loopty.backends.aot")
        return aot_mod.AOTKernelSpec(
            source=self if self._callees else self._kernel,
            name=name or self._kernel.name,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
            verify_readback=verify_readback,
            description=description,
        )

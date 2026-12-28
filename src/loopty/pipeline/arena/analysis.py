"""Pipeline stage flattening, shape checks, and liveness-colored arena planning."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pymbolic.primitives as prim

from loopty.ir.expr import VAR_TYPES
from loopty.pipeline.expr import (
    align_up,
    eval_dim_expr,
    parse_dim,
)

from .types import (
    _IDENT_RE,
    ArenaAllocation,
    ArenaPlan,
    BufferSpec,
    IndexView,
    LoopStage,
    ReshapeView,
    Stage,
    SubView,
    _FlatStage,
    _resolve_numpy_dtype,
    _shape_of,
    _stage_array_dtype,
    _stored_as_sort,
)
from .views import (
    _binding_target,
    _is_concrete_dim,
    _normalize_buffer_specs,
    _shape_expr_to_c,
    _shape_text,
    _stage_rw_params,
    _stage_term,
    _subst_axis,
    _validate_views,
)


class _PipelineAnalysisMixin:
    """Analysis, shape reconciliation, and arena liveness planning for ``Pipeline``."""

    def __init__(
        self,
        name: str,
        stages: Sequence[Stage | LoopStage | Any],
        *,
        inputs: Any = (),
        outputs: Any = (),
        buffers: Any = (),
        alignment: int = 64,
        size_hints: Mapping[str, int] | None = None,
    ) -> None:
        if not name.isidentifier():
            raise ValueError(f"pipeline name must be a valid identifier, got {name!r}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        self.name = name
        self.alignment = int(alignment)
        self.size_hints: dict[str, int] = dict(size_hints or {})
        self.stages: tuple[Stage | LoopStage, ...] = tuple(
            s if isinstance(s, Stage | LoopStage) else Stage(s) for s in stages
        )
        if not self.stages:
            raise ValueError("Pipeline requires at least one stage")

        self._input_specs = _normalize_buffer_specs(inputs)
        self._output_specs = _normalize_buffer_specs(outputs)
        explicit_buffers = _normalize_buffer_specs(buffers, allow_nbytes=True)
        io_overlap = set(explicit_buffers) & (
            set(self._input_specs) | set(self._output_specs)
        )
        if io_overlap:
            raise ValueError(
                f"buffer(s) {sorted(io_overlap)} are already declared in "
                "inputs=/outputs=; use buffers= only for internal arena buffers"
            )
        self._scratch_specs: dict[str, BufferSpec] = dict(explicit_buffers)
        self._flat_stages: list[_FlatStage] = []
        self._loop_count_params: list[str] = []
        self._buffer_dtypes: dict[str, Any] = {}
        self._buffer_shapes: dict[str, tuple[Any, ...]] = {}
        self._buffer_is_scalar: dict[str, bool] = {}
        self._size_params: list[str] = []
        self._stage_size_maps: dict[int, dict[str, str]] = {}
        self._arena_plan_cache: dict[
            tuple[tuple[tuple[str, int], ...], int], ArenaPlan
        ] = {}
        self._lifetimes: dict[str, tuple[int, int]] | None = None
        self._precision_report: Any = None
        self._conditioning: Any = None
        self._analyze()

    def _analyze(self) -> None:
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import size_names

        def flatten(
            nodes: Sequence[Stage | LoopStage], loop_stack: tuple[LoopStage, ...]
        ) -> None:
            loop_vars = {lp.var for lp in loop_stack}
            for node in nodes:
                if isinstance(node, LoopStage):
                    if isinstance(node.count, str):
                        for tok in _IDENT_RE.findall(node.count):
                            if tok not in self._loop_count_params:
                                self._loop_count_params.append(tok)
                    flatten(node.stages, (*loop_stack, node))
                    continue

                term = _stage_term(node)
                reads, writes = _stage_rw_params(term)
                resolved: dict[str, Any] = {}
                read_bufs: set[str] = set()
                write_bufs: set[str] = set()
                for pname, ptype in term.params:
                    binding = node.args.get(pname, pname)
                    resolved[pname] = binding
                    target, _off, lit = _binding_target(binding)
                    if target is None and lit is not None:
                        continue
                    assert target is not None
                    if isinstance(ptype, ArrType):
                        if pname in reads:
                            read_bufs.add(target)
                        if pname in writes:
                            write_bufs.add(target)
                    elif (
                        target.isidentifier()
                        and target not in self._input_specs
                        and target not in self._output_specs
                        and target not in loop_vars
                    ):
                        self._input_specs[target] = BufferSpec(
                            name=target, dtype=_resolve_numpy_dtype(ptype),
                            is_scalar=True,
                        )
                self._flat_stages.append(
                    _FlatStage(
                        index=len(self._flat_stages), stage=node, term=term,
                        loop_stack=loop_stack, resolved_args=resolved,
                        read_buffers=read_bufs, written_buffers=write_bufs,
                    )
                )

        flatten(self.stages, ())

        dtype_source: dict[str, str] = {}
        shape_source: dict[str, str] = {}
        for role_label, spec_map in (
            ("inputs", self._input_specs),
            ("outputs", self._output_specs),
            ("buffers", self._scratch_specs),
        ):
            for name, spec in spec_map.items():
                if spec.dtype is not None:
                    self._buffer_dtypes[name] = _resolve_numpy_dtype(spec.dtype)
                    dtype_source[name] = f"{role_label} spec"
                if spec.shape:
                    self._buffer_shapes[name] = tuple(spec.shape)
                    shape_source[name] = f"{role_label} spec"
                if role_label == "buffers":
                    self._buffer_is_scalar[name] = False
                elif spec.is_scalar:
                    self._buffer_is_scalar[name] = True

        # Pass 0.5: unify polymorphic (unbound DType) stages against concrete
        # pipeline BufferSpec / non-polymorphic stage dtypes (e.g. float32 W7A8).
        known_dtypes: dict[str, Any] = dict(self._buffer_dtypes)
        for flat in self._flat_stages:
            src_k = getattr(flat.stage.schedule, "source", flat.stage.schedule)
            unbound = tuple(getattr(src_k, "unbound_type_params", ()))
            p_dts = getattr(src_k, "_param_dtypes", {}) if unbound else {}
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in flat.term.params:
                if pname in p_dts:
                    continue
                target, _off, lit = _binding_target(flat.resolved_args[pname])
                if (target is None and lit is not None) or target in loop_vars:
                    continue
                assert target is not None
                if isinstance(ptype, ArrType):
                    known_dtypes.setdefault(
                        target, _stage_array_dtype(flat.term, pname, ptype)
                    )

        stage_replacements: dict[int, Stage] = {}
        for _ in range(max(2, len(self._flat_stages) + 1)):
            progressed = False
            for flat in self._flat_stages:
                sched_obj = flat.stage.schedule
                src_k = getattr(sched_obj, "source", sched_obj)
                unbound = tuple(getattr(src_k, "unbound_type_params", ()))
                if not unbound or not hasattr(sched_obj, "specialize"):
                    continue
                p_dts = getattr(src_k, "_param_dtypes", {})
                loop_vars = {lp.var for lp in flat.loop_stack}
                bindings: dict[Any, Any] = {}
                for dt in unbound:
                    seen: set[Any] = set()
                    for pname, param_dt in p_dts.items():
                        if param_dt != dt or pname not in flat.resolved_args:
                            continue
                        target, _off, lit = _binding_target(flat.resolved_args[pname])
                        if target is None and lit is not None:
                            if hasattr(lit, "dtype"):
                                seen.add(_resolve_numpy_dtype(lit.dtype))
                            continue
                        if target in loop_vars or target is None:
                            continue
                        if target in known_dtypes:
                            seen.add(known_dtypes[target])
                    if len(seen) == 1:
                        chosen = next(iter(seen))
                        try:
                            bindings[dt] = dt.check(chosen)
                        except TypeError:
                            pass
                if not bindings:
                    continue
                spec_sched = sched_obj.specialize(bindings)
                if spec_sched is sched_obj:
                    continue
                new_stage = replace(flat.stage, schedule=spec_sched)
                new_term = _stage_term(new_stage)
                stage_replacements[id(flat.stage)] = new_stage
                flat.stage = new_stage
                flat.term = new_term
                for pname, ptype in new_term.params:
                    target, _off, lit = _binding_target(flat.resolved_args[pname])
                    if (target is None and lit is not None) or target in loop_vars:
                        continue
                    assert target is not None
                    if isinstance(ptype, ArrType):
                        known_dtypes.setdefault(
                            target, _stage_array_dtype(new_term, pname, ptype)
                        )
                progressed = True
            if not progressed:
                break

        if stage_replacements:
            def _rewrite_nodes(
                nodes: tuple[Stage | LoopStage, ...],
            ) -> tuple[Stage | LoopStage, ...]:
                rebuilt: list[Stage | LoopStage] = []
                for node in nodes:
                    if isinstance(node, LoopStage):
                        rebuilt.append(
                            LoopStage(
                                node.var,
                                node.count,
                                _rewrite_nodes(node.stages),
                                name=node.name,
                            )
                        )
                    else:
                        rebuilt.append(stage_replacements.get(id(node), node))
                return tuple(rebuilt)

            self.stages = _rewrite_nodes(self.stages)

        # Pass 1: discover internal buffers, infer & validate dtypes, classify scalars
        for flat in self._flat_stages:
            term = flat.term
            stage_label = flat.stage.name or term.name
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in term.params:
                target, _off, lit = _binding_target(flat.resolved_args[pname])
                if (target is None and lit is not None) or target in loop_vars:
                    continue
                assert target is not None
                if isinstance(ptype, ArrType):
                    dt = _stage_array_dtype(term, pname, ptype)
                    from_spec = dtype_source.get(target, "").endswith(" spec")
                    if (
                        from_spec
                        and _stored_as_sort(ptype.dtype)
                        and self._buffer_dtypes[target].kind in "iub"
                    ):
                        # The caller's integers are converted, with a range check.
                        self._buffer_dtypes[target] = dt
                    if target in self._buffer_dtypes:
                        if self._buffer_dtypes[target] != dt:
                            raise ValueError(
                                f"dtype mismatch for buffer {target!r}: "
                                f"{self._buffer_dtypes[target]} "
                                f"(from {dtype_source.get(target, 'spec')}) vs "
                                f"{dt} (from stage {stage_label!r} param {pname!r})"
                            )
                    else:
                        self._buffer_dtypes[target] = dt
                    dtype_source[target] = f"stage {stage_label!r} param {pname!r}"
                    self._buffer_is_scalar[target] = False
                    if (
                        target not in self._input_specs
                        and target not in self._output_specs
                        and target not in self._scratch_specs
                    ):
                        self._scratch_specs[target] = BufferSpec(name=target, dtype=dt)
                elif target.isidentifier():
                    dt = _resolve_numpy_dtype(ptype)
                    have = self._buffer_dtypes.setdefault(target, dt)
                    if have.kind == dt.kind == "i" and dt.itemsize < have.itemsize:
                        # The range check of a call has to be the narrower one.
                        self._buffer_dtypes[target] = dt
                    self._buffer_is_scalar.setdefault(target, True)
                    in_spec = self._input_specs.get(target)
                    if in_spec is not None and not in_spec.is_scalar:
                        self._input_specs[target] = BufferSpec(
                            name=target, dtype=dt, is_scalar=True
                        )

        # Pass 2: fixed-point shape & symbolic-size unification across all stages
        stage_smaps: dict[int, dict[str, str]] = {
            flat.index: {} for flat in self._flat_stages
        }
        for _ in range(max(4, len(self._flat_stages) * 2 + 2)):
            changed = False
            for flat in self._flat_stages:
                term = flat.term
                stage_label = flat.stage.name or term.name
                stage_smap = stage_smaps[flat.index]
                loop_vars = {lp.var for lp in flat.loop_stack}

                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, _lit = _binding_target(binding)
                    if target is None or target in loop_vars:
                        continue
                    if isinstance(binding, ReshapeView) or (
                        isinstance(binding, SubView) and binding.shape is not None
                    ):
                        vcls = type(binding).__name__
                        assert binding.shape is not None
                        if len(binding.shape) != len(ptype.axes):
                            raise ValueError(
                                f"{vcls} on buffer {target!r} shape "
                                f"{binding.shape!r} rank {len(binding.shape)} "
                                f"does not match stage {stage_label!r} param "
                                f"{pname!r} rank {len(ptype.axes)}"
                            )
                        aligned: tuple[Any, ...] | None = binding.shape
                        existing = self._buffer_shapes.get(target, binding.shape)
                    elif target not in self._buffer_shapes:
                        continue
                    else:
                        existing = self._buffer_shapes[target]
                        if isinstance(binding, IndexView):
                            if len(existing) != len(ptype.axes) + 1:
                                raise ValueError(
                                    f"IndexView on buffer {target!r} (shape "
                                    f"{existing!r}) yields rank "
                                    f"{len(existing) - 1}, incompatible with "
                                    f"stage {stage_label!r} param {pname!r} "
                                    f"rank {len(ptype.axes)}"
                                )
                            aligned = existing[1:]
                        elif isinstance(binding, SubView) or off is not None:
                            aligned = (
                                existing[-len(ptype.axes) :]
                                if len(existing) > len(ptype.axes)
                                else None
                            )
                        else:
                            if len(existing) != len(ptype.axes):
                                raise ValueError(
                                    f"incompatible shape rank for buffer "
                                    f"{target!r}: {existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) "
                                    f"vs {tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            aligned = existing
                    if aligned is None:
                        continue
                    for ex_ax, st_ax in zip(aligned, ptype.axes, strict=True):
                        ex_c, st_c = _is_concrete_dim(ex_ax), _is_concrete_dim(st_ax)
                        if ex_c is not None and st_c is not None:
                            if ex_c != st_c:
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"{existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) vs "
                                    f"{tuple(ptype.axes)!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            continue
                        if not isinstance(st_ax, VAR_TYPES):
                            continue
                        cand = str(ex_ax if ex_c is None else ex_c).strip()
                        if not (cand.isidentifier() or cand.isdigit()):
                            cand = f"({cand})"
                        if not cand.isidentifier() and st_ax.name in size_names(cand):
                            continue  # one name is one size: they are compared below
                        prev = stage_smap.get(st_ax.name)
                        if prev is None or (not prev.isdigit() and cand.isdigit()):
                            stage_smap[st_ax.name] = cand
                            changed = True
                        elif (
                            prev.isdigit()
                            and cand.isdigit()
                            and int(prev) != int(cand)
                        ):
                            raise ValueError(
                                f"incompatible shape for buffer {target!r}: "
                                f"dimension {st_ax.name!r} resolves to both "
                                f"{prev} and {cand} in stage {stage_label!r} "
                                f"param {pname!r}"
                            )

                for pname, ptype in term.params:
                    if not isinstance(ptype, ArrType) or not ptype.axes:
                        continue
                    binding = flat.resolved_args[pname]
                    target, off, _lit = _binding_target(binding)
                    if target is None or target in loop_vars or off is not None:
                        continue
                    if isinstance(binding, ReshapeView | SubView):
                        if target not in self._buffer_shapes:
                            src_axes = (
                                binding.shape
                                if binding.shape is not None
                                else ptype.axes
                            )
                            self._buffer_shapes[target] = tuple(
                                _subst_axis(ax, stage_smap) for ax in src_axes
                            )
                            shape_source[target] = (
                                f"{type(binding).__name__} in stage "
                                f"{stage_label!r} param {pname!r}"
                            )
                            changed = True
                        continue
                    inferred = tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
                    if target not in self._buffer_shapes:
                        self._buffer_shapes[target] = inferred
                        shape_source[target] = f"stage {stage_label!r} param {pname!r}"
                        changed = True
                        continue
                    existing = self._buffer_shapes[target]
                    if len(existing) != len(inferred):
                        raise ValueError(
                            f"incompatible shape rank for buffer {target!r}: "
                            f"{existing!r} (from {shape_source.get(target, 'spec')}) "
                            f"vs {inferred!r} "
                            f"(from stage {stage_label!r} param {pname!r})"
                        )
                    refined: list[Any] = []
                    did_refine = False
                    for ex_ax, inf_ax in zip(existing, inferred, strict=True):
                        ex_c, inf_c = _is_concrete_dim(ex_ax), _is_concrete_dim(inf_ax)
                        if ex_c is not None and inf_c is not None:
                            if ex_c != inf_c:
                                raise ValueError(
                                    f"incompatible shape for buffer {target!r}: "
                                    f"{existing!r} "
                                    f"(from {shape_source.get(target, 'spec')}) vs "
                                    f"{inferred!r} "
                                    f"(from stage {stage_label!r} param {pname!r})"
                                )
                            refined.append(ex_ax)
                        elif ex_c is None and inf_c is not None:
                            refined.append(inf_c)
                            did_refine = True
                            shape_source[target] = (
                                f"stage {stage_label!r} param {pname!r}"
                            )
                        else:
                            refined.append(ex_ax)
                    if did_refine:
                        self._buffer_shapes[target] = tuple(refined)
                        changed = True
            if not changed and not self._name_sizes_alike(stage_smaps):
                break

        # Pass 3: register canonical size parameters deterministically
        canonical_sizes: list[str] = []

        def reg_size(sname: str) -> None:
            if sname not in canonical_sizes:
                canonical_sizes.append(sname)

        def reg_axes(axes: Sequence[Any]) -> None:
            for ax in axes:
                if isinstance(ax, VAR_TYPES):
                    reg_size(ax.name)
                elif isinstance(ax, str) and ax.strip().isidentifier():
                    reg_size(ax.strip())

        for flat in self._flat_stages:
            stage_smap = stage_smaps[flat.index]
            loop_vars = {lp.var for lp in flat.loop_stack}
            for pname, ptype in flat.term.params:
                if not isinstance(ptype, ArrType):
                    continue
                binding = flat.resolved_args[pname]
                target, off, _lit = _binding_target(binding)
                if target is None or target in loop_vars:
                    continue
                if isinstance(binding, ReshapeView) or (
                    isinstance(binding, SubView) and binding.shape is not None
                ):
                    assert binding.shape is not None
                    reg_axes(binding.shape)
                elif off is not None and not isinstance(binding, IndexView):
                    continue
                if target in self._buffer_shapes:
                    reg_axes(self._buffer_shapes[target])
            for sname in flat.term.sizes:
                if sname not in stage_smap:
                    stage_smap[sname] = sname
                    reg_size(sname)
                else:
                    for used in sorted(size_names(stage_smap[sname])):
                        reg_size(used)
            self._stage_size_maps[flat.index] = stage_smap
        self._compare_shapes(shape_source)

        self._size_params = canonical_sizes
        for name, sspec in list(self._scratch_specs.items()):
            self._scratch_specs[name] = BufferSpec(
                name=name,
                shape=self._buffer_shapes.get(name, sspec.shape) or sspec.shape,
                dtype=(
                    self._buffer_dtypes[name]
                    if name in self._buffer_dtypes
                    else sspec.dtype
                ),
                is_scalar=False, nbytes=sspec.nbytes,
                alignment=sspec.alignment, zero_init=sspec.zero_init,
            )
        _validate_views(self, self.size_hints)

    def _name_sizes_alike(self, stage_smaps: Mapping[int, dict[str, str]]) -> bool:
        """Take ``(n + 3) // 4`` for a buffer of ``(m + 3) // 4``: ``n`` is ``m``.

        A name stays where the pipeline or a binding has it, or where one stage has
        both. Says whether it found one.
        """
        from loopty.ir.compose import rename_expr
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import compare, parsed, size_names

        specs = (self._input_specs, self._output_specs, self._scratch_specs)
        declared = {
            name
            for spec in (spec for group in specs for spec in group.values())
            for length in spec.shape or ()
            for name in size_names(length)
        }
        used = []
        for flat in self._flat_stages:
            known = stage_smaps[flat.index]
            lengths = (known.get(size, size) for size in flat.term.sizes)
            used.append({name for length in lengths for name in size_names(length)})
            for given in (*flat.resolved_args.values(), *flat.loop_stack):
                declared.update(re.findall(r"[^\W\d]\w*", str(given)))

        def renamed(length: Any, old: str, new: str) -> Any:
            return rename_expr(parsed(length), {}, {old: prim.Variable(new)})

        for flat in self._flat_stages:
            for pname, ptype in flat.term.params:
                binding = flat.resolved_args[pname]
                if not isinstance(ptype, ArrType) or not isinstance(binding, str):
                    continue
                target, off, _lit = _binding_target(binding)
                if target not in self._buffer_shapes or off is not None:
                    continue
                for have, axis in zip(
                    self._buffer_shapes[target], ptype.axes, strict=True
                ):
                    want = _subst_axis(axis, stage_smaps[flat.index])
                    ours, theirs = size_names(want), size_names(have)
                    if len(ours) != 1 or len(theirs) != 1 or ours == theirs:
                        continue
                    (old,), (new,) = ours, theirs
                    if (
                        isinstance(parsed(want), VAR_TYPES)
                        or old in declared
                        or any({old, new} <= names for names in used)
                        or compare(renamed(want, old, new), have) is not None
                    ):
                        continue
                    for known, stage in zip(
                        stage_smaps.values(), self._flat_stages, strict=True
                    ):
                        for size in stage.term.sizes:
                            length = known.get(size, size)
                            if length == old:
                                known[size] = new
                            elif old in size_names(length):
                                known[size] = f"({renamed(length, old, new)})"
                    for name, shape in self._buffer_shapes.items():
                        self._buffer_shapes[name] = tuple(
                            renamed(ax, old, new) if old in size_names(ax) else ax
                            for ax in shape
                        )
                    return True
        return False

    def _compare_shapes(self, declared_by: Mapping[str, str]) -> None:
        """Refuse a stage that declares another shape for a buffer than it has."""
        from loopty.ir.term import ArrType
        from loopty.pipeline.lengths import compare

        for flat in self._flat_stages:
            label = flat.stage.name or flat.term.name
            names = dict(self._stage_size_maps[flat.index])
            for pname, ptype in flat.term.params:
                bound = flat.resolved_args[pname]
                if not isinstance(ptype, ArrType) and isinstance(bound, int | str):
                    names[pname] = f"({bound})"
            for pname, ptype in flat.term.params:
                if not isinstance(ptype, ArrType) or not ptype.axes:
                    continue
                binding = flat.resolved_args[pname]
                target, off, _lit = _binding_target(binding)
                have = getattr(binding, "shape", None)
                what = f"the view of {target!r}"
                if have is None:
                    if target not in self._buffer_shapes:
                        continue
                    have, what = self._buffer_shapes[target], f"the buffer {target!r}"
                    if isinstance(binding, IndexView):
                        have, what = have[1:], f"a row of {target!r}"
                    elif off is not None or isinstance(binding, SubView):
                        continue  # any part of the buffer
                want = tuple(_subst_axis(ax, names) for ax in ptype.axes)
                for axis, (one, other) in enumerate(zip(have, want, strict=True)):
                    if ptype.ragged[axis]:
                        continue
                    found = compare(one, other)
                    if found is not None:
                        source = declared_by.get(target or "", "")
                        raise ValueError(
                            f"{self.name}: {what} has shape {_shape_text(have)}"
                            + (f" (from {source})" if source else "")
                            + f", and stage {label!r} declares {pname!r} with shape "
                            f"{_shape_text(want)}. The lengths of axis {axis} are "
                            f"{found}."
                        )

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(self._input_specs.keys())

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(self._output_specs.keys())

    @property
    def internal_buffers(self) -> tuple[str, ...]:
        return tuple(self._scratch_specs.keys())

    @property
    def scratch_buffers(self) -> tuple[str, ...]:
        return tuple(self._scratch_specs.keys())

    @property
    def buffer_specs(self) -> dict[str, BufferSpec]:
        out: dict[str, BufferSpec] = {}
        for spec_map in (self._input_specs, self._output_specs):
            for name, spec in spec_map.items():
                out[name] = BufferSpec(
                    name=name,
                    shape=self._buffer_shapes.get(name, spec.shape),
                    dtype=self._buffer_dtypes.get(name, spec.dtype),
                    is_scalar=self._buffer_is_scalar.get(name, spec.is_scalar),
                    nbytes=spec.nbytes, alignment=spec.alignment,
                    zero_init=spec.zero_init,
                )
        out.update(self._scratch_specs)
        return out

    @property
    def stage_count(self) -> int:
        return len(self._flat_stages)

    @property
    def size_params(self) -> tuple[str, ...]:
        return tuple(self._size_params)

    @property
    def loop_count_params(self) -> tuple[str, ...]:
        return tuple(self._loop_count_params)

    def liveness_intervals(self) -> dict[str, tuple[int, int]]:
        """The first and the last stage at which each scratch buffer is in use.

        See :func:`loopty.pipeline.lifetimes.buffer_lifetimes`.
        """
        if self._lifetimes is None:
            from loopty.pipeline.lifetimes import buffer_lifetimes

            self._lifetimes = buffer_lifetimes(self)
        return dict(self._lifetimes)

    def _scratch_nbytes(
        self, spec: BufferSpec, sizes: Mapping[str, int]
    ) -> tuple[int, tuple[int, ...]]:
        if spec.nbytes is not None:
            # A request for more: the cells of the shape have their place anyway.
            needed = 0
            if spec.shape and spec.dtype is not None:
                needed, _ = self._scratch_nbytes(replace(spec, nbytes=None), sizes)
            return max(int(spec.nbytes), needed), ()
        if not spec.shape:
            raise ValueError(
                f"internal buffer {spec.name!r} has neither nbytes nor shape"
            )
        if spec.dtype is None:
            raise ValueError(f"internal buffer {spec.name!r} has unknown dtype")
        dt = _resolve_numpy_dtype(spec.dtype)
        dims = tuple(eval_dim_expr(ax, sizes) for ax in spec.shape)
        numel = 1
        for d in dims:
            numel *= d
        return numel * int(dt.itemsize), dims

    def _scratch_nbytes_c(self, spec: BufferSpec) -> str:
        if spec.nbytes is not None:
            least = f"((size_t){int(spec.nbytes)}ULL)"
            if not spec.shape or spec.dtype is None:
                return least
            needed = self._scratch_nbytes_c(replace(spec, nbytes=None))
            return f"({needed} > {least} ? {needed} : {least})"
        if not spec.shape or spec.dtype is None:
            raise ValueError(
                f"internal buffer {spec.name!r} needs shape+dtype or nbytes"
            )
        dt = _resolve_numpy_dtype(spec.dtype)
        factors = [f"(size_t)({_shape_expr_to_c(ax, {})})" for ax in spec.shape]
        factors.append(f"(size_t){int(dt.itemsize)}ULL")
        return "(" + " * ".join(factors) + ")"

    def plan_arena(
        self, *, sizes: Mapping[str, int] | None = None, alignment: int | None = None
    ) -> ArenaPlan:
        """Run greedy interval-graph coloring & aligned offset packing."""
        align = self.alignment if alignment is None else int(alignment)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {align}")
        merged_sizes = {**self.size_hints, **(sizes or {})}
        plan_key = (tuple(sorted(merged_sizes.items())), align)
        if plan_key in self._arena_plan_cache:
            return self._arena_plan_cache[plan_key]
        _validate_views(self, merged_sizes)
        intervals = self.liveness_intervals()

        entries: list[tuple[str, int, int, int, int, int, tuple[int, ...], Any]] = []
        naive_bytes = 0
        for name, spec in self._scratch_specs.items():
            nbytes, shape = self._scratch_nbytes(spec, merged_sizes)
            buf_align = max(align, spec.alignment or align)
            aligned_nbytes = align_up(max(nbytes, 1), buf_align)
            naive_bytes += aligned_nbytes
            fw, lr = intervals[name]
            entries.append((
                name, fw, lr, nbytes, aligned_nbytes, buf_align, shape, spec.dtype
            ))
        entries.sort(key=lambda item: (item[1], -item[4], item[0]))

        allocs: dict[str, ArenaAllocation] = {}
        arena_bytes = 0
        for name, fw, lr, nbytes, aligned_nbytes, buf_align, shape, dtype in entries:
            active = [
                o for o in allocs.values()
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
                    cand = align_up(eb, buf_align)
            allocs[name] = ArenaAllocation(
                name=name, offset=cand, nbytes=nbytes, aligned_nbytes=aligned_nbytes,
                first_write=fw, last_read=lr, color=color, dtype=dtype, shape=shape,
            )
            arena_bytes = max(arena_bytes, align_up(cand + aligned_nbytes, align))

        plan = ArenaPlan(
            allocations=allocs, alignment=align,
            naive_scratch_bytes=naive_bytes, arena_bytes=arena_bytes,
        )
        plan.verify_disjoint()
        self._arena_plan_cache[plan_key] = plan
        return plan

    def _symbolic_color_groups(self) -> tuple[dict[str, int], dict[int, list[str]]]:
        intervals = self.liveness_intervals()
        colors: dict[str, int] = {}
        groups: dict[int, list[str]] = {}
        for name, (fw, lr) in sorted(
            intervals.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0])
        ):
            used = {
                colors[other]
                for other, (ofw, olr) in intervals.items()
                if other in colors and ofw <= lr and fw <= olr
            }
            c = 0
            while c in used:
                c += 1
            colors[name] = c
            groups.setdefault(c, []).append(name)
        return colors, groups

    def call_sizes(
        self, arguments: Mapping[str, Any], hints: Mapping[str, int] | None = None
    ) -> dict[str, int]:
        """The sizes of a call with ``arguments``.

        The lengths of the arrays decide, and arrays that disagree are refused.
        ``hints`` (and ``size_hints``) fill in only what no array has.
        """
        from loopty.ir.contract import agreed_sizes, given_sizes

        lengths = []
        for name, declared in self._buffer_shapes.items():
            if name in self._scratch_specs or arguments.get(name) is None:
                continue
            shape = _shape_of(arguments[name])
            if len(shape) != len(declared):
                raise ValueError(
                    f"{self.name}: {name} has {len(shape)} axes, and "
                    f"{len(declared)} are declared"
                )
            lengths += [
                (name, axis, parse_dim(one) if isinstance(one, str) else one, length)
                for axis, (one, length) in enumerate(zip(declared, shape, strict=True))
            ]
        return agreed_sizes(
            self.name, lengths, given_sizes(arguments),
            {**self.size_hints, **(hints or {})},
        )

    def _stop_where_outgrown(
        self, planned: Mapping[str, tuple[BufferSpec, int]]
    ) -> list[str]:
        """C lines that stop where a buffer needs more than its fixed place has.

        The offsets in the source are those of the planned sizes, and the entrypoint
        gets the sizes from its caller. The products are taken in 64 bits, which
        ``size_t`` does not have in WebAssembly.
        """
        return [
            f"  if ({self._scratch_nbytes_c(spec).replace('size_t', 'uint64_t')} > "
            f"{nbytes}ULL) __builtin_trap(); /* {name} has {nbytes} bytes */"
            for name, (spec, nbytes) in planned.items()
            if any(_is_concrete_dim(ax) is None for ax in spec.shape)
        ]

    def _outgrown(self, plan: ArenaPlan, sizes: Mapping[str, int]) -> bool:
        """Whether a buffer needs more memory at ``sizes`` than ``plan`` gives it."""
        return any(
            self._scratch_nbytes(spec, sizes)[0] > plan.allocations[name].nbytes
            for name, spec in self._scratch_specs.items()
        )

    def arena_plan(
        self, *, sizes: Mapping[str, int] | None = None, alignment: int | None = None
    ) -> ArenaPlan:
        return self.plan_arena(sizes=sizes, alignment=alignment)

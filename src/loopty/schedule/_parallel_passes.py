"""Parallelism, vectorization, hardware tagging, and GPU mapping passes on Schedule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty import _lazy_module
from loopty.ir.handles import Handle
from loopty.schedule.buildable import (
    _atomic_kernel,
    _full_simd_lanes,
    _replicate_row_lengths,
)
from loopty.schedule.dependences import _zeros_tags
from loopty.schedule.helpers import (
    _C_SIMD_TAGS,
    _HOST_SIMD_TAGS,
    _HOST_TAGS,
    _REPLAYED_AT,
    IllegalCast,
    _apply_wg_tile,
    _call_text,
    _called_at,
    _clamp_2d_tile,
    _is_cpu_device,
    _joined,
    _prev_pow2,
    _resolve_device_object,
    _WorkgroupPlan,
    format_host_threads_tag,
    is_host_threads_tag,
    parallel_tag,
)
from loopty.schedule.records import (
    _C_TARGETS,
    _GPU_TARGETS,
    _axis,
    _expecting_v1_scheduler,
    _loopy_tag,
    _resolve_parallel_reduce_width,
    _transformed,
)
from loopty.schedule.transforms import _check_factor
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import loopy as lp

    from loopty.schedule.schedule import Schedule
else:
    lp: Any = _lazy_module("loopy", globals(), "lp")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


@declining_methods
class _ScheduleParallelMixin:
    def parallel_for(
        self,
        loops: Any,
        *,
        device: Any = None,
        local_size: int | Sequence[int] | None = None,
        prefer_inner: bool = True,
        fallback: str = "shrink",
    ) -> Schedule:
        """Schedule one loop or a 2D ``(outer, inner)`` pair for OpenCL work-groups."""
        if fallback not in ("shrink", "error"):
            raise ValueError(
                f"fallback must be 'shrink' or 'error', got {fallback!r}"
            )
        if isinstance(device, str):
            low = device.lower()
            if low not in ("auto", "cpu", "gpu"):
                raise ValueError(
                    f"device string must be 'auto', 'cpu', or 'gpu', got {device!r}"
                )
            device = low
        if isinstance(loops, Sequence) and not isinstance(loops, str | bytes | Handle):
            loop_tuple = tuple(loops)
            if len(loop_tuple) == 0:
                raise ValueError("parallel_for() requires at least one loop")
            if len(loop_tuple) > 2:
                raise ValueError(
                    f"parallel_for() supports 1 or 2 loops, got {len(loop_tuple)}"
                )
        else:
            loop_tuple = (loops,)

        resolved_device = _resolve_device_object(device)
        is_cpu = _is_cpu_device(device)

        if len(loop_tuple) == 1:
            (loop,) = loop_tuple
            ls_1d: int | None
            if local_size is None:
                ls_1d = None
            elif isinstance(local_size, Sequence) and not isinstance(
                local_size, str | bytes
            ):
                if len(local_size) != 1:
                    raise ValueError(
                        "local_size for a 1D parallel_for must be a positive "
                        f"integer or 1-tuple, got {local_size!r}"
                    )
                val = local_size[0]
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    raise ValueError(
                        f"local_size must be a positive integer, got {local_size!r}"
                    )
                ls_1d = val
            elif (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size >= 1
            ):
                ls_1d = local_size
            else:
                raise ValueError(
                    f"local_size must be a positive integer, got {local_size!r}"
                )

            if device == "auto" and ls_1d is None:
                probe = self.on_groups(loop)
                out = probe._clone()
                out._workgroup_plan = _WorkgroupPlan(
                    base=self,
                    loops=(loop,),
                    prefer_inner=prefer_inner,
                    fallback=fallback,
                    device="auto",
                )
                return out

            if ls_1d is not None:
                wg = ls_1d
            elif device == "gpu":
                wg = 64
            elif is_cpu or resolved_device is None:
                wg = 1
            else:
                wg = 64
            if resolved_device is not None and wg > 1:
                max_wg = getattr(resolved_device, "max_work_group_size", None)
                if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
                    wg = _prev_pow2(max_wg)
            if wg <= 1:
                return self.on_groups(loop)
            return self.split(loop, wg).on_groups(loop.outer).on_items(loop.inner)

        # 2D multi-axis parallel_for((outer, inner), ...)
        outer, inner = loop_tuple
        outer_iname = self._loop(outer, f"parallel_for(({outer!r}, {inner!r}))")
        inner_iname = self._loop(inner, f"parallel_for(({outer!r}, {inner!r}))")
        if outer_iname == inner_iname:
            raise ValueError(
                f"parallel_for(({outer!r}, {inner!r})) requires two distinct loops"
            )

        def _probe_2d() -> Schedule:
            if prefer_inner:
                return self.on_groups(inner, axis=0).on_groups(outer, axis=1)
            return self.on_groups(outer, axis=0).on_groups(inner, axis=1)

        if local_size is not None:
            if (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size == 1
            ):
                out_wg, in_wg = 1, 1
            elif (
                isinstance(local_size, Sequence)
                and not isinstance(local_size, str | bytes)
                and len(local_size) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 1
                    for v in local_size
                )
            ):
                # Convention: local_size matches loops order = (outer_wg, inner_wg)
                out_wg, in_wg = int(local_size[0]), int(local_size[1])
            else:
                raise ValueError(
                    "for 2D parallel_for((outer, inner), ...), local_size must be "
                    "a (outer_wg, inner_wg) pair of positive integers, 1, or None; "
                    f"got {local_size!r}"
                )
            tile = _clamp_2d_tile(
                (in_wg, out_wg), resolved_device, prefer_inner=prefer_inner
            )
            if tile[0] <= 1:
                # Verify independence of BOTH outer and inner eagerly via isl
                # even though the concrete schedule keeps inner sequential.
                _probe_2d()
            return _apply_wg_tile(
                self, (outer, inner), tile, prefer_inner=prefer_inner
            )

        # local_size is None: eagerly check independence of BOTH loops via isl.
        probe = _probe_2d()
        if is_cpu:
            return self.on_groups(outer)

        out = probe._clone()
        out._workgroup_plan = _WorkgroupPlan(
            base=self,
            loops=(outer, inner),
            prefer_inner=prefer_inner,
            fallback=fallback,
            device=device,
        )
        return out

    def parallel_reduce(
        self,
        loop: Any,
        width: int | None = None,
        axis: int = 0,
        device: Any = None,
    ) -> Schedule:
        """Reduce ``loop`` in parallel across a GPU work-group in ``__local`` memory."""
        from loopty.backends.backend import ParallelReduceRequest, lower_parallel_reduce

        axis_num = _axis(axis, "parallel_reduce", loop)
        prelim_text = f"parallel_reduce({loop!r})"
        resolved_width = _resolve_parallel_reduce_width(
            width, device, self._target, prelim_text
        )
        kwargs: dict[str, Any] = {"width": resolved_width}
        if axis_num:
            kwargs["axis"] = axis_num
        recipe = ("parallel_reduce", (loop,), kwargs)
        text = _call_text(recipe)

        iname = self._loop(loop, text)
        if iname not in self._reductions:
            raise ValueError(
                f"{text}: {self._shown(iname)} is not a reduction binder of "
                f"{self._handles.name}"
            )
        self._refuse_tagged(
            (iname,), text, "call parallel_reduce before tagging the binder"
        )
        key = self._reductions[iname]
        if key in self._nested_in:
            raise ValueError(
                f"{text}: {self._shown(iname)} belongs to a nested reduction; "
                "apply parallel_reduce to an outer reduction binder instead"
            )
        stmt_id, pos_str = key.rsplit(":", 1)
        pos = int(pos_str)
        stmt = next((s for s in self._term.stmts if s.id == stmt_id), None)
        if stmt is not None:
            from loopty.schedule.records import _reduction_nesting_of

            nesting = _reduction_nesting_of(stmt.expr)
            if pos < len(nesting):
                red_op = nesting[pos][0].op
                if red_op != "sum":
                    raise ValueError(
                        f"{text}: parallel_reduce supports reduce_sum only, "
                        f"not reduce_{red_op}"
                    )

        if resolved_width == 1:
            return self

        accumulated, exactness = self._reduction_info[key]
        is_integer = key in self._term.integer_accumulations
        shown_arr = self._shown_array(accumulated)
        if not is_integer and exactness == "exact":
            message = (
                f"{text} illegal: it would partition the accumulation into "
                f"{shown_arr} across {resolved_width} work items and sum them "
                "in a reduction tree, which reassociates an exact reduction"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {accumulated} is exact",
                step=recipe,
                reason=message,
                about=accumulated,
            )
            raise IllegalCast(message, witness=None, fact=fact)

        draft = self._draft()
        if is_integer:
            exact_fact = self._fact(
                "exactness",
                f"the integer accumulation into {shown_arr} is partitioned "
                f"across {resolved_width} lanes (j = {resolved_width}*k + tid) "
                f"and summed in a halving tree by {text}, which is bitwise exact",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree is exact for fixed-width integer addition into "
                    f"{accumulated}"
                ),
                step=recipe,
                about=accumulated,
            )
        else:
            draft.reassoc.add(accumulated)
            exact_fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} is reassociated by {text}, "
                "so its result is compared at 'reassoc'",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree; exactness of {accumulated} lowered to reassoc"
                ),
                step=recipe,
                about=accumulated,
            )

        existing_lane = draft.parallel_reduce_lanes.get((stmt_id, axis_num))
        reuse_tid: str | None = None
        if existing_lane is not None:
            existing_tid, existing_width = existing_lane
            if existing_width != resolved_width:
                raise ValueError(
                    f"{text}: statement already uses local axis l.{axis_num} "
                    f"for parallel_reduce with width={existing_width}, not "
                    f"{resolved_width}"
                )
            reuse_tid = existing_tid

        if draft.kernel is not None:
            try:
                result = lower_parallel_reduce(
                    ParallelReduceRequest(
                        kernel=draft.kernel,
                        iname=iname,
                        width=resolved_width,
                        axis=axis_num,
                        reuse_tid=reuse_tid,
                        row_length_inits=self._lowering.row_length_inits,
                        warp_shuffle=(self._target == "cuda" and axis_num == 0),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{text}: {exc}") from exc
            tid = result.tid_iname
            bk = result.counter_iname
            draft.kernel = result.kernel
            if result.partial_name:
                draft.parallel_reduce_temps.append(result.partial_name)
        else:
            tid = reuse_tid or f"{iname}_tid"
            bk = f"{iname}_k"

        draft.children[iname] = (bk, tid)
        draft.reductions.pop(iname)
        draft.reductions[bk] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            bk,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            draft.outside[bk] = draft.outside.pop(iname)
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.add(bk)
        draft.tags[tid] = f"l.{axis_num}"
        draft.parallel_reduce_axes.setdefault(stmt_id, set()).add(f"l.{axis_num}")
        draft.parallel_reduce_lanes[(stmt_id, axis_num)] = (tid, resolved_width)
        return self._commit(draft, text, recipe, leading=(exact_fact,), cast=False)

    def mma_tile(
        self,
        handle: Any,
        *,
        m: int | None = None,
        n: int | None = None,
        k: int | None = None,
        dtype: Any = "float16",
        trans_b: bool = False,
        level: str = "wmma",
        warps: int | None = None,
        stages: int = 2,
    ) -> Schedule:
        """Lower a checked matrix-multiply contraction onto CUDA Tensor Cores."""
        from loopty.schedule.mma import apply_mma_tile as _apply_mma_tile

        return _apply_mma_tile(
            self,
            handle,
            m=m,
            n=n,
            k=k,
            dtype=dtype,
            trans_b=trans_b,
            level=level,
            warps=warps,
            stages=stages,
        )

    def use_tensor_core(self, output: Any, *, isa: str = "avx512_vnni") -> Schedule:
        """Compute a sum of products of bytes with the processor's own instruction.

        ``output`` is the array of ``c[i, j] = reduce_sum((np.int32(0) + a[i, r]) *
        (np.int32(0) + b[j, r]) for r in ...)``, with ``a`` and ``b`` in ``int8`` or
        ``uint8``. ``isa="avx512_vnni"`` takes 64 products at a time with ``vpdpbusd``.
        The result is the same to the last bit, also where the sum wraps. A processor
        without the instruction runs the plain loop. A kernel that means something else
        than the instruction computes is refused, and the message says what differs.
        """
        from loopty.schedule.tensor_core import apply_use_tensor_core

        return apply_use_tensor_core(self, output, isa=isa)

    def swizzle_local(
        self,
        array: Any,
        *,
        bits: int = 3,
        base: int = 3,
        shift: int = 3,
        cols: int | None = None,
        elem_bytes: int | None = None,
    ) -> Schedule:
        """Attach a checked CuTe-style XOR shared-memory swizzle layout to ``array``."""
        from loopty.backends.cuda.swizzle import SwizzleLayout, swizzle_cuda_preamble

        recipe_kw: dict[str, Any] = {"bits": bits, "base": base, "shift": shift}
        if cols is not None:
            recipe_kw["cols"] = cols
        if elem_bytes is not None:
            recipe_kw["elem_bytes"] = elem_bytes
        recipe = ("swizzle_local", (array,), recipe_kw)
        text = _call_text(recipe)

        if isinstance(array, str) and array in self._windows:
            arr_name = array
        else:
            arr_name = self._array(array, text)

        inferred_bytes = elem_bytes
        if inferred_bytes is None:
            arr_type = self._term.array_types.get(arr_name)
            if arr_type is not None:
                dt = getattr(arr_type, "dtype", None)
                if dt is not None and hasattr(dt, "itemsize"):
                    inferred_bytes = int(dt.itemsize)
                elif dt is not None:
                    try:
                        inferred_bytes = int(np.dtype(dt).itemsize)
                    except TypeError:
                        inferred_bytes = None
            if inferred_bytes is None:
                inferred_bytes = 2

        eff_cols = cols if cols is not None else (1 << (base + bits))
        layout = SwizzleLayout(
            bits=bits,
            base=base,
            shift=shift,
            cols=eff_cols,
            elem_bytes=inferred_bytes,
        )
        check_rows = max(8, 1 << bits)
        if not layout.check_bijection(check_rows):
            msg = (
                f"{text} illegal: Swizzle<{bits}, {base}, {shift}> is not a "
                f"bijection on {check_rows}x{eff_cols}"
            )
            raise IllegalCast(
                msg,
                witness=None,
                fact=self._fact(
                    "swizzle-layout",
                    f"{self._shown_array(arr_name)} swizzle is bijective",
                    status="refuted",
                    witness=None,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                    about=arr_name,
                ),
            )
        bank_report = layout.check_bank_conflicts(rows=check_rows)
        if bits > 0 and not bank_report["conflict_free"]:
            msg = (
                f"{text} illegal: loopty.backends.cuda.hw_layout "
                f"refuted Swizzle<{bits}, "
                f"{base}, {shift}> on cols={eff_cols} (elem_bytes={inferred_bytes}) "
                f"with bank conflicts (row_ways={bank_report['row_ways']}, "
                f"col_ways={bank_report['col_ways']})"
            )
            raise IllegalCast(
                msg,
                witness=bank_report,
                fact=self._fact(
                    "swizzle-layout",
                    f"{self._shown_array(arr_name)} swizzle is 32-bank conflict-free",
                    status="refuted",
                    witness=bank_report,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                    about=arr_name,
                ),
            )

        other = self._clone()
        existing_swz = dict(self.__dict__.get("_swizzle_layouts", {}))
        existing_swz[arr_name] = layout
        other._swizzle_layouts = existing_swz
        if self._target == "cuda" and other._kernel is not None:
            pre = swizzle_cuda_preamble(layout)
            for attr in ("_kernel", "_code"):
                unit = getattr(other, attr, None)
                if unit is not None and hasattr(unit, "default_entrypoint"):
                    e = unit.default_entrypoint
                    pres = list(e.preambles)
                    if not any(tag == pre[0] for tag, _ in pres):
                        pres.append(pre)
                        setattr(
                            other, attr, unit.with_kernel(e.copy(preambles=tuple(pres)))
                        )
        fact = self._fact(
            "swizzle-layout",
            f"{self._shown_array(arr_name)} uses verified Swizzle<{bits}, {base}, "
            f"{shift}> (cols={eff_cols}, elem_bytes={inferred_bytes}, "
            f"row_ways={bank_report['row_ways']}, col_ways={bank_report['col_ways']})",
            status="decided",
            witness=None,
            detail=(
                f"bijection=True, conflict_free={bank_report['conflict_free']}, "
                f"hw_layout_max_ways={bank_report['max_ways']}"
            ),
            step=recipe,
            oracle="loopty.backends.cuda.hw_layout",
            about=arr_name,
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._facts = (*self._facts, fact)
        return other

    def warp_specialize(
        self,
        *,
        producer_warps: int = 1,
        consumer_warpgroups: int = 1,
        stages: int = 2,
        pending_wgmma: int = 0,
    ) -> Schedule:
        """Attach and formally verify a producer-consumer ``mbarrier`` ring schedule."""
        from loopty.backends.cuda import hw_layout
        from loopty.schedule.storage import UnsupportedStoragePlan

        recipe = (
            "warp_specialize",
            (),
            {
                "producer_warps": producer_warps,
                "consumer_warpgroups": consumer_warpgroups,
                "stages": stages,
                "pending_wgmma": pending_wgmma,
            },
        )
        text = _call_text(recipe)
        if self._target != "cuda":
            raise UnsupportedStoragePlan(
                f"{text}: warp_specialize requires target='cuda'"
            )

        if type(producer_warps) is not int or producer_warps < 1:
            raise ValueError(
                f"{text}: producer_warps must be >= 1, got {producer_warps!r}"
            )
        if type(consumer_warpgroups) is not int or consumer_warpgroups not in (1, 2):
            raise ValueError(
                f"{text}: consumer_warpgroups must be 1 or 2, "
                f"got {consumer_warpgroups!r}"
            )
        if type(stages) is not int or stages < 2 or stages > 3:
            raise ValueError(
                f"{text}: circular mbarrier ring requires stages in (2, 3) to "
                f"avoid producer-consumer stall/deadlock, got stages={stages!r}"
            )
        if type(pending_wgmma) is not int or pending_wgmma < 0:
            raise ValueError(
                f"{text}: pending_wgmma must be an integer >= 0, got {pending_wgmma!r}"
            )
        if pending_wgmma >= stages:
            counterexample = {
                "hazard": "WAR",
                "stages": stages,
                "pending_wgmma": pending_wgmma,
                "slot": 0,
                "reason": (
                    f"pending_wgmma={pending_wgmma} >= stages={stages} allows "
                    "producer to overwrite stage slot 0 before in-flight "
                    "wgmma.wait_group completes"
                ),
            }
            raise IllegalCast(
                f"{text} illegal: {counterexample['reason']}",
                witness=counterexample,
                fact=self._fact(
                    "warp-specialize",
                    "warp-specialized circular mbarrier ring is WAR/RAW/deadlock-free",
                    status="refuted",
                    witness=counterexample,
                    detail=counterexample["reason"],
                    step=recipe,
                    reason=counterexample["reason"],
                ),
            )

        n_blocks = max(8, stages * 4)
        hw_ring = hw_layout.verify_tma_ring_protocol(
            hw_layout.WarpGroupRingSpec(
                stages=stages,
                producer_warps=producer_warps,
                consumer_warps=4 * consumer_warpgroups,
                pending=pending_wgmma,
                n_tiles=n_blocks,
            )
        )
        if not hw_ring.safe:
            msg = (
                f"{text} illegal: loopty.backends.cuda.hw_layout refuted ring "
                f"({hw_ring.violation_kind}): {hw_ring.counterexample}"
            )
            raise IllegalCast(
                msg,
                witness=hw_ring.counterexample,
                fact=self._fact(
                    "warp-specialize",
                    "warp-specialized ring verified by loopty.backends.cuda.hw_layout",
                    status="refuted",
                    witness=hw_ring.counterexample,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                ),
            )

        spec = {
            "producer_warps": producer_warps,
            "consumer_warpgroups": consumer_warpgroups,
            "stages": stages,
            "pending_wgmma": pending_wgmma,
            "total_threads": (producer_warps + 4 * consumer_warpgroups) * 32,
            "verified_blocks": n_blocks,
            "hw_ring_states": hw_ring.states_explored,
        }
        other = self._clone()
        other._warp_specialization = spec
        fact = self._fact(
            "warp-specialize",
            f"warp-specialized {producer_warps}P/{consumer_warpgroups}WG "
            f"{stages}-stage mbarrier ring (pending_wgmma={pending_wgmma}) "
            f"is WAR/RAW/deadlock-free",
            status="decided",
            witness=None,
            detail=(
                f"total_threads={spec['total_threads']}, "
                f"verified_blocks={n_blocks}, "
                f"bfs_states={hw_ring.states_explored}"
            ),
            step=recipe,
            oracle="loopty.backends.cuda.hw_layout",
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._facts = (*self._facts, fact)
        return other

    @property
    def swizzle_layouts(self) -> dict[str, Any]:
        """Checked XOR swizzle layouts attached via :meth:`swizzle_local`."""
        return dict(self.__dict__.get("_swizzle_layouts", {}))

    @property
    def warp_specialization(self) -> dict[str, Any] | None:
        """Checked warp-specialization spec attached via :meth:`warp_specialize`."""
        spec = self.__dict__.get("_warp_specialization")
        return None if spec is None else dict(spec)

    @property
    def mma_specs(self) -> tuple[Any, ...]:
        """Checked Tensor-Core tile specs attached via :meth:`mma_tile`."""
        return tuple(self.__dict__.get("_wmma_specs", ()))

    def tag(self, loop: Any = None, tag: str | None = None, **names: Any) -> Schedule:
        """Put a loop on a target coordinate, loopy's tag: ``tag(spmv.r, "g.0")``."""
        if names or (isinstance(loop, str) and tag is None and ":" in loop):
            raise TypeError(self._tag_spelled(loop, names))
        return self._tag(loop, tag)

    def _tag_spelled(self, loop: Any, names: Mapping[str, Any]) -> str:
        """Why ``tag(i="g.0")`` or ``tag("i:g.0")`` is refused, with the step to w..."""
        if names:
            pairs = list(names.items())
            given = "the keyword" + ("s " if len(pairs) > 1 else " ") + ", ".join(
                f"{name}={value!r}" for name, value in pairs
            )
        else:
            name, _colon, value = loop.partition(":")
            pairs = [(name.strip(), value.strip())]
            given = f"the string {loop!r}"
        found = [self._named_like(name, "loop") for name, _value in pairs]
        example = self._an_example("loop") or "k.i"
        if len(pairs) == 1:
            ((_name, value),) = pairs
            written = _joined(
                [f"tag({path}, {value!r})" for path in found[0] or [example]], "or"
            )
        else:
            written = (
                "tag({"
                + ", ".join(
                    f"{(paths or [example])[0]}: {value!r}"
                    for paths, (_name, value) in zip(found, pairs, strict=True)
                )
                + "})"
            )
        if all(found):
            return (
                f"tag() takes a loop handle and its tag, not {given}: write {written}"
            )
        return (
            f"tag() takes a loop handle and its tag, such as {written}, not {given}"
        )

    def _tag(
        self,
        loop: Any,
        tag: str | None,
        text: str | None = None,
        recipe: tuple[str, tuple, dict] | None = None,
    ) -> Schedule:
        """:meth:`tag`, written as ``text`` and ``recipe`` where they are given."""

        if isinstance(loop, Mapping):
            if tag is not None:
                raise TypeError(
                    "tag() takes a loop and its tag, or a dict of loops and tags, "
                    "not both"
                )
            pairs = list(loop.items())
            recipe = recipe or ("tag", (dict(loop),), {})
            text = text or "tag({" + ", ".join(f"{h!r}: {t!r}" for h, t in pairs) + "})"
        else:
            if tag is None:
                if isinstance(loop, str):
                    raise TypeError(self._wanted(loop, "tag()", "loop", "loop"))
                raise TypeError(
                    f"tag({loop!r}) names no tag; tag(loop, 'g.0') puts a loop on "
                    "a work group axis, as loopy's tags read"
                )
            pairs = [(loop, tag)]
            recipe = recipe or ("tag", (loop, tag), {})
            text = text or f"tag({loop!r}, {tag!r})"
        if not pairs:
            raise ValueError("tag({}) names no loop to tag")
        draft = self._draft()
        inames: dict[str, str] = {}
        given: dict[str, Any] = {}
        for handle, value in pairs:
            if not isinstance(value, str):
                raise TypeError(
                    f"{text}: a tag is loopy's text, such as 'g.0', not {value!r}"
                )
            for name in self._loop_names(handle, text):
                if name in inames and inames[name] != value:
                    # two handles of one loop, as after a fusion, given two tags
                    raise ValueError(
                        f"{text}: {given[name]!r} and {handle!r} are one loop, "
                        f"{self._shown(name)}, which takes one tag, not "
                        f"{inames[name]!r} and {value!r}"
                    )
                inames[name] = value
                given.setdefault(name, handle)
        _ZERO_LOOPY_TAGS = frozenset(
            {
                "threads",
                "lanes",
                "unr",
                "unr_hint",
                "vec",
                "c_vec",
                "omp_simd",
                "ilp",
                "ilp.seq",
                "forc",
            }
        )
        if (
            self._lowering is None
            and any(
                value not in _ZERO_LOOPY_TAGS and not is_host_threads_tag(value)
                for value in inames.values()
            )
        ):
            try:
                self._ensure_loopy()
                draft.kernel = self._kernel
            except ImportError:
                pass
        for name, value in inames.items():
            if draft.kernel is None and (
                value in _ZERO_LOOPY_TAGS or is_host_threads_tag(value)
            ):
                continue
            try:
                _loopy_tag(value)
            except ValueError as exc:
                if value in _C_SIMD_TAGS:
                    raise ValueError(
                        f"{text}: the installed loopy backend does not implement "
                        f"the C SIMD tag {value!r}"
                    ) from exc
                raise ValueError(
                    f"{text}: loopy cannot read the tag {value!r} of "
                    f"{self._shown(name)}: {exc}"
                ) from exc
        for name, value in inames.items():
            previous = draft.tags.get(name)
            if (previous is not None and previous != value
                    and (previous in _HOST_TAGS or value in _HOST_TAGS)):
                raise ValueError(
                    f"{text}: {self._shown(name)} already has tag {previous!r}; "
                    "apply one host tag to an untagged loop"
                )
            if value in _HOST_TAGS and draft.target not in _C_TARGETS:
                raise ValueError(
                    f"{text}: the host's threads and lanes are the C target's; "
                    f"on {draft.target!r} put {self._shown(name)} on a hardware "
                    f"axis, on_groups({given[name]!r})"
                )
            if value in _HOST_SIMD_TAGS and self._atomic and draft.target in _C_TARGETS:
                raise ValueError(
                    f"{text}: the C target makes updates atomic in one thread "
                    f"only, and {', '.join(sorted(self._atomic))} is updated "
                    "atomically; run its updates in sequence"
                )
            if is_host_threads_tag(value) and name in draft.reductions:
                raise ValueError(
                    f"{text}: {self._shown(name)} is the loop of a sum, whose "
                    "iterations add into one accumulator; run the loop of the "
                    "statement around it on the host's threads instead"
                )
        for name, value in inames.items():
            if name not in draft.reductions or not parallel_tag(value):
                continue
            # Running the pieces of a reduction at the same time sums them in an
            key = draft.reductions[name]
            if key in self._term.integer_accumulations:
                continue
            accumulated, exactness = draft.reduction_info[key]
            if exactness == "exact":
                shown = self._shown_array(accumulated)
                message = (
                    f"{text} illegal: it would run the pieces of the "
                    f"accumulation into {shown} at the same time, which "
                    "reassociates an exact reduction. To allow parallel "
                    "reduction, declare it with exactness='reassoc' "
                    "(e.g. reduce_sum(..., exactness='reassoc')), or keep "
                    "this reduction loop sequential"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "exactness",
                        f"the accumulation into {shown} may be reassociated",
                        status="refuted",
                        witness=None,
                        detail=f"the accumulation into {accumulated} is exact",
                        step=recipe,
                        reason=message,
                        about=accumulated,
                    ),
                )
            draft.reassoc.add(accumulated)
        draft.tags.update(inames)
        if draft.target in _GPU_TARGETS and self._term.scoped_temporaries:
            self._check_local_scoped_tags(
                draft.tags, self._iname_origin, text, recipe=recipe
            )
        # the zeros of an array the program makes go where it is stored
        if draft.kernel is not None and self._lowering is not None:
            zeros = _zeros_tags(draft, self._term, self._lowering.insn_ids)
            draft.tags.update(zeros)
            if draft.parallel_reduce_temps:
                from loopy.kernel.data import LocalInameTag

                from loopty.backends.backend import privatize_parallel_reduce_temps

                for name, value in inames.items():
                    if isinstance(_loopy_tag(value), LocalInameTag):
                        draft.kernel = _transformed(
                            draft.kernel,
                            privatize_parallel_reduce_temps,
                            name,
                            draft.parallel_reduce_temps,
                        )
            draft.kernel = _transformed(
                draft.kernel,
                lp.tag_inames,
                {
                    name: _loopy_tag(value) if value in _HOST_TAGS else value
                    for name, value in {**dict(inames), **zeros}.items()
                },
            )
            if any(value in _HOST_TAGS for value in inames.values()):
                draft.kernel = _transformed(draft.kernel, _lower.with_host_flags)
            if (
                draft.target in _C_TARGETS
                and draft.atomic
                and any(is_host_threads_tag(value) for value in inames.values())
            ):
                reordered_any = False
                for array in sorted(draft.atomic):
                    updates = [
                        stmt
                        for stmt in self._term.stmts
                        if stmt.assignee.array == array and stmt.exactness is not None
                    ]
                    ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
                    draft.kernel = _transformed(
                        draft.kernel, _atomic_kernel, array, ids
                    )
                    if len(updates) > 1:
                        reordered_any = True
                if reordered_any and draft.kernel is not None:
                    draft.kernel = self._ordered_by_dependences(draft)
            draft.kernel = _transformed(
                draft.kernel, _replicate_row_lengths, self._lowering.row_length_inits
            )
            if any(
                value.split(".")[0] in ("ilp", "vec")
                for value in inames.values()
            ):
                draft.kernel = _transformed(draft.kernel, _expecting_v1_scheduler)
        return self._commit(draft, text, recipe)

    def parallel(
        self,
        loop: Any,
        *,
        schedule: str | None = None,
        chunk_size: int | None = None,
    ) -> Schedule:
        """Run a loop's iterations on the host's threads: ``parallel(k.box)``.

        Optional ``schedule`` (``"static"`` | ``"dynamic"`` | ``"guided"``) and
        ``chunk_size`` (positive integer) emit an explicit OpenMP runtime
        ``schedule(<policy>[, <chunk_size>])`` clause while preserving full ISL
        loop-carried independence checking (or LIR disjointness checking on
        non-polyhedral schedules).
        """
        if isinstance(loop, Mapping):
            raise TypeError("parallel() takes one loop handle")
        tag_str = format_host_threads_tag(schedule, chunk_size)
        if getattr(self, "_lir_schedule", None) is not None:
            loop_name = loop.name if isinstance(loop, Handle) else loop
            return self.parallelize_disjoint(
                loop_name, schedule=schedule, chunk_size=chunk_size
            )
        kwargs: dict[str, Any] = {}
        parts = [f"{loop!r}"]
        if schedule is not None:
            norm_sched = schedule.strip().lower()
            kwargs["schedule"] = norm_sched
            parts.append(f"schedule={norm_sched!r}")
        if chunk_size is not None:
            kwargs["chunk_size"] = chunk_size
            parts.append(f"chunk_size={chunk_size!r}")
        return self._tag(
            loop,
            tag_str,
            text=f"parallel({', '.join(parts)})",
            recipe=("parallel", (loop,), kwargs),
        )

    def parallelize(
        self,
        loop: Any,
        *,
        schedule: str | None = None,
        chunk_size: int | None = None,
    ) -> Schedule:
        """Tag ``loop`` for checked multi-threaded execution (OpenMP on C).

        When to use / Gotchas:
            - Ergonomic alias of :meth:`parallel`. Use on outer independent
              loops after :meth:`tile` / :meth:`batch` so threads share large
              contiguous chunks instead of false-sharing fine iterations.
            - Pass ``schedule="guided"`` or ``schedule="dynamic"`` (with
              optional ``chunk_size``) for ragged or imbalanced workloads where
              static partitioning leaves straggler threads.
            - Refuses with :class:`IllegalCast` if ISL finds a loop-carried
              read/write dependence across iterations; for reductions use
              :meth:`parallel_reduce`, and for non-polyhedral LIR loops use
              ``LIRSchedule.parallelize_disjoint`` or ``schedule_dynamic``.
            - Control thread count at runtime via
              :func:`loopty.runtime.set_num_threads`.

        Example::

            fast = Schedule(axpy, target="c").parallelize(
                axpy.i, schedule="guided", chunk_size=16
            ).compile_c()

        Evidence:
            ``ISL-decided`` (disjoint writes / zero loop-carried dependences);
            ``readback-checked`` on emitted C99.
        """
        return self.parallel(loop, schedule=schedule, chunk_size=chunk_size)

    def simd(self, loop: Any) -> Schedule:
        """Run a loop's iterations in the host's vector lanes: ``simd(k.b)``."""
        if isinstance(loop, Mapping):
            raise TypeError("simd() takes one loop handle")
        return self._tag(
            loop, "lanes", text=f"simd({loop!r})", recipe=("simd", (loop,), {})
        )

    def vectorize(
        self,
        loop: Any,
        width: int | None = None,
        *,
        pattern: str | None = None,
    ) -> Schedule:
        """Portably vectorize ``loop`` on C or OpenCL."""
        if isinstance(loop, Mapping):
            raise TypeError("vectorize() takes one loop handle")
        if width is not None and (
            isinstance(width, bool) or not isinstance(width, int)
        ):
            raise TypeError("vectorize() width must be a positive integer or None")
        if pattern is not None:
            from lanky.ledger import Status

            from loopty.backends.dot_isa import (
                SUPPORTED_ISAS,
                check_dot_obligations,
                detect_widening_dots,
            )

            isa_for_pattern = (
                ("wasm_simd128" if self._target == "wasm" else "x86_avx2")
                if pattern in ("widening_dot", "dot")
                else pattern
            )
            if isa_for_pattern not in SUPPORTED_ISAS and pattern not in (
                "widening_dot",
                "dot",
            ):
                known = ", ".join(("widening_dot", *SUPPORTED_ISAS))
                raise ValueError(
                    f"unknown vectorize pattern {pattern!r}; expected one of: {known}"
                )
            loop_name = self._loop(loop, f"vectorize({loop!r}, pattern={pattern!r})")
            dots = detect_widening_dots(self, isa=isa_for_pattern)
            matched = [d for d in dots if d.reduction_iname == loop_name]
            if not matched:
                raise ValueError(
                    f"vectorize(..., pattern={pattern!r}): no widening integer "
                    f"dot reduction found on loop {loop_name!r}"
                )
            for dot in matched:
                for fact in check_dot_obligations(dot.spec):
                    if fact.status is Status.REFUTED:
                        raise IllegalCast(
                            fact.statement,
                            witness=fact.provenance.get("witness"),
                            fact=fact,
                        )
        if self._target in _C_TARGETS:
            if width is None:
                return self.simd(loop)
            _check_factor(width)
            token = _REPLAYED_AT.set(_called_at())
            try:
                split_sched = self.split(loop, width)
                inner_names = split_sched._loop_names(
                    loop.inner, f"vectorize({loop!r}, width={width})"
                )
                if split_sched._kernel is None:
                    try:
                        split_sched._ensure_loopy()
                    except ImportError:
                        pass
                entry = (
                    None
                    if split_sched._kernel is None
                    else split_sched._kernel.default_entrypoint
                )
                if entry is not None and all(
                    _full_simd_lanes(entry, name, width) for name in inner_names
                ):
                    return split_sched.tag(loop.inner, "omp_simd")
                return split_sched.simd(loop.inner)
            finally:
                _REPLAYED_AT.reset(token)
        vec_width = 4 if width is None else width
        if vec_width not in (2, 4, 8, 16):
            raise ValueError(
                f"vectorize() on {self._target!r} requires width in "
                f"(2, 4, 8, 16), got {vec_width!r}"
            )
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, vec_width)
            return split_sched.tag(loop.inner, "vec")
        finally:
            _REPLAYED_AT.reset(token)

    def with_host_isa(self, *, contract: bool | None = None) -> Schedule:
        """Build for the host's own instruction set: ``-march=native``."""
        from loopty.backends.lower import (
            NO_CONTRACTION_FLAG,
            _no_contraction_preambles,
            allows_contraction,
        )

        if contract is not None and type(contract) is not bool:
            raise TypeError("contract must be True, False or None")
        permitted = allows_contraction(self._term)
        if contract and not permitted:
            raise ValueError("an exact output forbids floating-point contraction")
        options = {} if contract is None else {"contract": contract}
        text = (
            "with_host_isa()" if not options else f"with_host_isa(contract={contract})"
        )
        recipe = ("with_host_isa", (), options)
        draft = self._draft()
        if draft.target not in ("c", "c-source"):
            raise ValueError(
                f"{text}: a host build is the C target's; {draft.target!r} "
                "builds for its device"
            )
        flags = ["-march=native", "-fno-math-errno", "-fno-trapping-math"]
        fuse = permitted and contract is not False
        flags.append("-ffp-contract=fast" if fuse else NO_CONTRACTION_FLAG)

        def built(kernel: Any) -> Any:
            entry = kernel.default_entrypoint
            options = [
                flag for flag in (entry.options.build_options or ())
                if not flag.startswith("-ffp-contract=")
            ]
            pragmas = _no_contraction_preambles(draft.target)
            preserved = tuple(p for p in entry.preambles if p not in pragmas)
            kernel = kernel.with_kernel(entry.copy(
                preambles=preserved if fuse else (*pragmas, *preserved)
            ))
            added = [flag for flag in flags if flag not in options]
            return lp.set_options(kernel, build_options=[*options, *added])

        draft.kernel = _transformed(draft.kernel, built)
        out = self._commit(draft, text, recipe, cast=False)
        if self.__dict__.get("_pack_specs"):
            out._pack_specs = self._pack_specs
            out._pack_facts = self.__dict__.get("_pack_facts", ())
            packed_code = _transformed(self._code, built)
            out._code = packed_code
            out._code_origin = packed_code
            out._hoisted = None
        return out

    def on_groups(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop in a work group of its own: ``tag(loop, "g.0")``."""
        return self._on_axis("on_groups", "g", loops, axis)

    def on_items(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop on a work item of its own: ``tag(loop, "l.0")``."""
        return self._on_axis("on_items", "l", loops, axis)

    def _on_axis(
        self, method: str, letter: str, loops: Sequence[Any], axis: int
    ) -> Schedule:
        """:meth:`on_groups` and :meth:`on_items`, with one loop or several."""
        if not loops:
            raise TypeError(f"{method}() names a loop to put on the axis")
        number = _axis(axis, method, loops[0])
        kwargs = {"axis": number} if number else {}
        recipe = (method, tuple(loops), kwargs)
        if len(loops) == 1:
            return self._tag(loops[0], f"{letter}.{number}", _call_text(recipe), recipe)
        return self._tag(
            {loop: f"{letter}.{number}" for loop in loops},
            None,
            _call_text(recipe),
            recipe,
        )

    def distribute_mpi(
        self,
        axis: int = 0,
        *,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        halo_offset_arg: str | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
        strict_soundness: bool | None = None,
    ) -> Any:
        """Schedule multi-node MPI domain decomposition and overlapped halo exchange.

        Returns a :class:`loopty.pipeline.mpi.DistributedMPISchedule` that leaves
        the underlying ``@kernel`` mathematics unchanged while partitioning
        ``axis`` across MPI ranks, statically proving interior/boundary overlap
        safety, halo sufficiency, and absence of loop-carried dependences along
        ``axis`` in ISL, and executing the 3-stage overlapped latency-hiding
        pipeline (``Isend/Irecv || Interior -> Waitall -> Boundary``).
        """
        from loopty.pipeline.mpi import DistributedMPISchedule

        return DistributedMPISchedule(
            self,
            axis=axis,
            halo=halo,
            periodic=periodic,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            halo_offset_arg=halo_offset_arg,
            reduce_op=reduce_op,
            backend=backend,
            compile_kwargs=compile_kwargs,
            use_isl=use_isl,
            strict_soundness=strict_soundness,
        )

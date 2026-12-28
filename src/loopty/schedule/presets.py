# SPDX-License-Identifier: MIT
"""Checked transform packages (presets) for ``Schedule`` and ``LIRSchedule``.

Every preset in this module is strictly a named, composable sequence of
**checked** :class:`~loopty.schedule.Schedule` or
:class:`~loopty.ir.lir_schedule.LIRSchedule` transforms — never an unchecked
C template. Each applied step flows through Loopty's real soundness checks
(ISL dependence/reindexing verification, structural LIR verification, Lanky
disjoint-write contracts, optional L2 Lean certification, and optional L3
C99 readback) and records exact evidence labels:

- ``"ISL-decided"``
- ``"Lean-proved"``
- ``"readback-checked"``
- ``"structural-checked"``
- ``"Lanky-contract"``
- ``"numerically tested"``
- ``"waived"``

Design invariants:
- **Zero ``loopy`` imports** (eager or lazy).
- **Zero ``loopty.backends`` imports** (preserves the strict L2 downward DAG).
- **Zero eager ``islpy`` or ``numpy`` imports** at module load time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "PRESET_NAMES",
    "PresetReport",
    "PresetStepRecord",
    "TransformPreset",
    "apply_preset",
    "get_preset",
    "list_presets",
]

#: Canonical ordered names of all built-in checked transform presets.
PRESET_NAMES: tuple[str, ...] = (
    "cpu_fast",
    "cpu_ragged_csr",
    "cpu_tensor_sweep",
    "cpu_recurrence",
    "gpu_opencl",
    "gpu_cuda",
    "aot_native",
    "aot_wasm",
)


@dataclass(frozen=True)
class PresetStepRecord:
    """One checked transform step attempted during :func:`apply_preset`."""

    step: str
    status: Literal["applied", "skipped", "hint"]
    evidence: str
    details: str = ""

    def format_line(self) -> str:
        tail = f" -- {self.details}" if self.details else ""
        return f"  [{self.status}] {self.step} ({self.evidence}){tail}"


@dataclass(frozen=True)
class PresetReport:
    """Immutable audit record attached to a preset-scheduled target."""

    preset: str
    target: str
    overrides: dict[str, Any] = field(default_factory=dict)
    steps: tuple[PresetStepRecord, ...] = ()
    compile_hints: dict[str, Any] = field(default_factory=dict)

    @property
    def history(self) -> tuple[PresetStepRecord, ...]:
        """Exact sequence of checked transforms applied (or cleanly skipped)."""
        return self.steps

    @property
    def applied_steps(self) -> tuple[PresetStepRecord, ...]:
        """Only the checked transforms that modified the schedule."""
        return tuple(s for s in self.steps if s.status == "applied")

    @property
    def evidence_summary(self) -> tuple[str, ...]:
        """Deduplicated evidence labels recorded across applied steps."""
        seen: list[str] = []
        for s in self.steps:
            if s.status == "applied" and s.evidence and s.evidence not in seen:
                seen.append(s.evidence)
        return tuple(seen)

    def explain(self) -> str:
        """Return a human-readable summary of applied transforms and evidence."""
        lines = [
            f"Preset: {self.preset!r} (target={self.target!r})",
            f"Overrides: {dict(self.overrides)}",
            f"Evidence: {', '.join(self.evidence_summary) or 'none'}",
            "Checked transform history:",
        ]
        if self.steps:
            lines.extend(s.format_line() for s in self.steps)
        else:
            lines.append("  (no transforms recorded)")
        if self.compile_hints:
            lines.append(f"Compile hints: {dict(self.compile_hints)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class TransformPreset:
    """Declarative descriptor for a named checked transform package."""

    name: str
    description: str
    target: str
    supported_inputs: tuple[str, ...]
    default_overrides: Mapping[str, Any]
    evidence_classes: tuple[str, ...]
    planned_steps: tuple[str, ...]

    @property
    def history(self) -> tuple[str, ...]:
        """Canonical checked transform steps composed by this preset."""
        return self.planned_steps

    def explain(self, **overrides: Any) -> str:
        """Explain what checked transforms and evidence this preset composes."""
        merged = {**dict(self.default_overrides), **overrides}
        lines = [
            f"TransformPreset({self.name!r})",
            f"  Description: {self.description}",
            f"  Target: {self.target!r}",
            f"  Supported inputs: {', '.join(self.supported_inputs)}",
            f"  Evidence classes: {', '.join(self.evidence_classes)}",
            f"  Effective options: {merged}",
            "  Planned checked transforms:",
            *(f"    - {step}" for step in self.planned_steps),
        ]
        return "\n".join(lines)

    def apply(self, target: Any, **overrides: Any) -> Any:
        """Apply this preset's checked transforms to ``Schedule`` or ``LIRSchedule``."""
        return apply_preset(target, self, **overrides)


# ---------------------------------------------------------------------------
# Built-in Preset Registry
# ---------------------------------------------------------------------------

_PRESETS: dict[str, TransformPreset] = {
    "cpu_fast": TransformPreset(
        name="cpu_fast",
        description=(
            "Default CPU C99 preset: auto-tiles 2D/3D compute and reduction nests "
            "(expand_reduction + tile/split + interchange + unroll + simd/vectorize "
            "+ parallel where ISL-legal) and enables optimize_lir() 4x12 register-"
            "accumulator hoisting into zero-loopy disk-cached C99."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "mr": 4,
            "nr": 12,
            "kc": None,
            "vector_width": 8,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "expand_reduction (for 2D/3D reduction nests)",
            "tile / split (4x12 register tile for reductions or spatial cache tiles)",
            "interchange (hoist reduction loop / unit-stride inner axis)",
            "unroll + simd/vectorize (ISL-checked inner register & SIMD loops)",
            "parallel (ISL-checked outer OpenMP threads when openmp=True)",
            "optimize_lir() (full-tile specialization + register-accumulator hoisting)",
        ),
    ),
    "cpu_ragged_csr": TransformPreset(
        name="cpu_ragged_csr",
        description=(
            "Checked CSR / FMM ragged-loop preset: composes LIRSchedule "
            "stage_gather + chunk_ragged + parallelize_disjoint + on_region "
            "inner tile/unroll/vectorize + optimize_lir()."
        ),
        target="c",
        supported_inputs=("LIRSchedule", "Schedule"),
        default_overrides={
            "chunk_size": 4,
            "tile_size": 4,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "structural-checked",
            "ISL-decided",
            "Lanky-contract",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "stage_gather (stage indirect array reads into contiguous scratch)",
            "chunk_ragged (strip-mine ragged loop into fixed affine chunks + epilogue)",
            "parallelize_disjoint (structural or Lanky-contract outer row parallelism)",
            "on_region (lift chunk island -> unroll/tile/vectorize -> splice)",
            "optimize_lir() (zero-loopy LIR tile and accumulator optimization)",
        ),
    ),
    "cpu_tensor_sweep": TransformPreset(
        name="cpu_tensor_sweep",
        description=(
            "Checked separable tensor-sweep preset: composes fold_symmetric "
            "even/odd parity folding (when symmetric contraction is present) + "
            "cache-resident X -> Y -> Z sweep scheduling + optimize_lir() FMA hoisting."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "parity": "even_odd",
            "fold_axes": None,
            "tile_size": 8,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "fold_symmetric (even/odd parity folding with compile/runtime witness)",
            "separable X -> Y -> Z loop ordering + cache-resident tiling/splitting",
            "unroll + simd on innermost sweep axis (ISL-checked)",
            "parallel on outermost independent batch/sweep axis (ISL-checked)",
            "optimize_lir() (register-accumulator & FMA hoisting)",
        ),
    ),
    "cpu_recurrence": TransformPreset(
        name="cpu_recurrence",
        description=(
            "Checked recurrence preset: keeps scalar-carry recurrence loops "
            "sequential and register-resident, hoists invariants, parallelizes "
            "independent outer loops where legal, and runs optimize_lir()."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "preserve carried scalar recurrence loop order (register-resident carry)",
            "hoist_invariant (on LIRSchedule loops with zero-trip speculation guards)",
            "simd on independent inner vector axis (only where ISL-legal)",
            "parallel / parallelize_disjoint on outermost independent batch loop",
            "optimize_lir() (zero-loopy LIR optimization)",
        ),
    ),
    "gpu_opencl": TransformPreset(
        name="gpu_opencl",
        description=(
            "Checked OpenCL GPU preset: retargets to 'opencl', applies checked "
            "workgroup parallel_for tagging and optional __local / add_prefetch "
            "staging, lazily dispatching through LoopyBackend / loopy_outline."
        ),
        target="opencl",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": (16, 16),
            "local_size": None,
            "prefetch_arrays": (),
            "certify": False,
            "verify_readback": False,
        },
        evidence_classes=("ISL-decided", "structural-checked", "Lean-proved"),
        planned_steps=(
            "retarget('opencl')",
            "parallel_for (ISL-checked workgroup g.0/l.0 mapping)",
            "__local staging / add_prefetch (via lazy LoopyBackend / loopy_outline)",
        ),
    ),
    "gpu_cuda": TransformPreset(
        name="gpu_cuda",
        description=(
            "Checked CUDA GPU preset: retargets to 'cuda', applies checked "
            "block/thread parallel_for tagging and optional __shared / add_prefetch "
            "staging, lazily dispatching through LoopyBackend / loopy_outline."
        ),
        target="cuda",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": (16, 16),
            "local_size": None,
            "prefetch_arrays": (),
            "certify": False,
            "verify_readback": False,
        },
        evidence_classes=("ISL-decided", "structural-checked", "Lean-proved"),
        planned_steps=(
            "retarget('cuda')",
            "parallel_for (ISL-checked CUDA block/thread grid mapping)",
            "__shared staging / add_prefetch (via lazy LoopyBackend / loopy_outline)",
        ),
    ),
    "aot_native": TransformPreset(
        name="aot_native",
        description=(
            "Checked native AOT bundle preset: composes cpu_fast checked transforms "
            "and targets loopty.aot.build_library(..., target='native') for a "
            "self-contained .so/.a + AOTArena with zero loopy or Python deps."
        ),
        target="native",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
            "arena_bytes": None,
            "lib_name": None,
            "output_dir": None,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "apply cpu_fast checked CPU transforms",
            "optimize_lir() (zero-loopy LIR optimization)",
            "loopty.aot.build_library(..., target='native') -> .so/.a + AOTArena",
        ),
    ),
    "aot_wasm": TransformPreset(
        name="aot_wasm",
        description=(
            "Checked WebAssembly AOT bundle preset: composes single-threaded "
            "cpu_fast checked transforms (openmp=False) and targets "
            "loopty.aot.build_library(..., target='wasm') for .wasm/.wat + AOTArena."
        ),
        target="wasm",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "openmp": False,
            "certify": False,
            "verify_readback": True,
            "arena_bytes": None,
            "lib_name": None,
            "output_dir": None,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "apply single-threaded cpu_fast checked transforms (openmp=False)",
            "optimize_lir() (zero-loopy LIR optimization)",
            "loopty.aot.build_library(..., target='wasm') -> .wasm/.wat + AOTArena",
        ),
    ),
}


def list_presets() -> tuple[str, ...]:
    """Return the canonical tuple of registered checked transform preset names."""
    return PRESET_NAMES


def get_preset(name: str | TransformPreset) -> TransformPreset:
    """Resolve a preset by name (or return an existing :class:`TransformPreset`)."""
    if isinstance(name, TransformPreset):
        return name
    if not isinstance(name, str):
        raise TypeError(
            f"preset must be a string or TransformPreset, got {type(name).__name__}"
        )
    key = name.strip()
    preset = _PRESETS.get(key)
    if preset is None:
        avail = ", ".join(PRESET_NAMES)
        raise ValueError(
            f"Unknown transform preset {name!r}; available presets: {avail}"
        )
    return preset


# ---------------------------------------------------------------------------
# Schedule Handle & Introspection Helpers (Zero loopy, Zero backends)
# ---------------------------------------------------------------------------


def _is_schedule(obj: Any) -> bool:
    return (
        hasattr(obj, "_term")
        and hasattr(obj, "_layout")
        and hasattr(obj, "_order")
        and hasattr(obj, "_domains")
        and hasattr(obj, "_loops")
    )


def _is_lir_schedule(obj: Any) -> bool:
    if _is_schedule(obj):
        return False
    return (
        hasattr(obj, "stage_gather")
        and hasattr(obj, "chunk_ragged")
        and hasattr(obj, "parallelize_disjoint")
        and hasattr(obj, "regions")
        and hasattr(obj, "on_region")
        and hasattr(obj, "kernel")
    )


def _loop_handle(sched: Any, iname: str) -> Any | None:
    """Resolve an active loop name on ``sched`` to its :class:`Loop` handle."""
    from loopty.ir.handles import Loop

    for key, names in sched._loops.items():
        if names == (iname,):
            if key[0] is None:
                # Made loop: (None, made_name, part_tuple)
                return Loop(sched._handles, None, key[2], key[1])
            binder, _unused, part = key
            return Loop(sched._handles, binder, part)
    return None


def _array_handle(sched: Any, arr_name: str) -> Any:
    """Resolve an array parameter/temp name on ``sched`` to an :class:`Array` handle."""
    from loopty.ir.handles import Array

    return Array(sched._handles, (), arr_name, arr_name)


def _normalize_tile_sizes(
    tile_size: int | Sequence[int] | None, ndim: int, defaults: tuple[int, ...]
) -> tuple[int, ...]:
    if tile_size is None:
        if len(defaults) >= ndim:
            return defaults[:ndim]
        return (*defaults, *((defaults[-1],) * (ndim - len(defaults))))
    if isinstance(tile_size, int) and not isinstance(tile_size, bool):
        if tile_size < 2:
            raise ValueError(f"tile_size must be >= 2, got {tile_size}")
        return (tile_size,) * ndim
    if isinstance(tile_size, Sequence) and not isinstance(tile_size, str | bytes):
        vals = tuple(int(v) for v in tile_size)
        if not vals or any(v < 2 for v in vals):
            raise ValueError(
                f"tile_size entries must be integers >= 2, got {tile_size!r}"
            )
        if len(vals) >= ndim:
            return vals[:ndim]
        return (*vals, *((vals[-1],) * (ndim - len(vals))))
    raise TypeError(
        f"tile_size must be int, sequence of int, or None; got {tile_size!r}"
    )


def _attach_preset_report(target: Any, report: PresetReport) -> Any:
    """Attach ``report`` onto ``Schedule`` or ``LIRSchedule`` without mutation."""
    if _is_schedule(target):
        out = target._clone()
        out._preset_report = report
        return out
    # LIRSchedule is immutable: attach on a lightweight shallow clone if supported.
    if hasattr(target, "_with_preset_report"):
        return target._with_preset_report(report)
    object.__setattr__(target, "_preset_report", report)
    return target


def _try_schedule_step(
    sched: Any,
    step_desc: str,
    fn: Any,
    steps: list[PresetStepRecord],
    *,
    evidence: str = "ISL-decided",
) -> tuple[Any, bool]:
    """Attempt one checked Schedule transform; record applied or clean ISL skip."""
    try:
        nxt = fn(sched)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - ISL/checked refusal recorded cleanly
        steps.append(
            PresetStepRecord(
                step=step_desc,
                status="skipped",
                evidence=evidence,
                details=f"refused/inapplicable: {exc}",
            )
        )
        return sched, False
    steps.append(PresetStepRecord(step=step_desc, status="applied", evidence=evidence))
    return nxt, True


# ---------------------------------------------------------------------------
# Schedule Preset Implementations (100% Checked Transforms, Zero loopy)
# ---------------------------------------------------------------------------


def _apply_cpu_fast_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
    *,
    force_openmp: bool | None = None,
) -> Any:
    openmp = bool(opts.get("openmp", True) if force_openmp is None else force_openmp)
    tile_size = opts.get("tile_size")
    mr = int(opts.get("mr") or 4)
    nr = int(opts.get("nr") or 12)
    kc = opts.get("kc")
    vec_w = int(opts.get("vector_width") or 8)

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    term = sched._term
    order = tuple(sched.order)
    stmts = tuple(term.stmts)

    # Pattern 1: 2D/3D reduction nest (e.g. GEMM c[i,j] = sum_r a[i,r]*b[r,j],
    # batched GEMM c[g,i,j] = sum_r ...) -> expand_reduction + MRxNR register tile
    # + reduction-outer interchange + unroll(i.inner) + simd(j.inner) + parallel!
    if (
        len(stmts) == 1
        and len(sched._sums) == 1
        and len(order) >= 2
        and not sched._history
    ):
        stmt = stmts[0]
        red_inames = next(iter(sched._sums.values()))
        if len(red_inames) == 1:
            r_name = red_inames[0]
            out_arr_name = stmt.assignee.array
            # Use the last 2 spatial loops for 2D register tiling (MR x NR).
            i_name, j_name = order[-2], order[-1]
            batch_names = order[:-2]
            if tile_size is not None:
                eff_mr, eff_nr = _normalize_tile_sizes(tile_size, 2, (mr, nr))
            else:
                eff_mr, eff_nr = mr, nr
            # Keep register tile within optimize_lir()'s MR*NR <= 64 budget.
            if eff_mr * eff_nr > 64:
                eff_mr = min(eff_mr, 4)
                eff_nr = min(eff_nr, 12)

            arr_h = _array_handle(sched, out_arr_name)
            over_handles = tuple(
                h for nm in order if (h := _loop_handle(sched, nm)) is not None
            )
            expanded, ok_exp = _try_schedule_step(
                sched,
                f"expand_reduction({out_arr_name}, over={order})",
                lambda s: s.expand_reduction(arr_h, over=over_handles),
                steps,
            )
            if ok_exp:
                s_work = expanded
                i_h = _loop_handle(s_work, i_name)
                j_h = _loop_handle(s_work, j_name)
                r_h = _loop_handle(s_work, r_name)
                iz_name = f"{i_name}_zero"
                jz_name = f"{j_name}_zero"
                iz_h = _loop_handle(s_work, iz_name)
                jz_h = _loop_handle(s_work, jz_name)

                ok_reg = False
                if (
                    i_h is not None
                    and j_h is not None
                    and r_h is not None
                    and iz_h is not None
                    and jz_h is not None
                ):
                    # Try splitting for MR x NR register-accumulator hoisting.
                    def _do_reg_tile(s: Any) -> Any:
                        cur = (
                            s.split(iz_h, eff_mr)
                            .split(jz_h, eff_nr)
                            .split(i_h, eff_mr)
                            .split(j_h, eff_nr)
                        )
                        if kc is not None and int(kc) >= 2:
                            cur = cur.split(r_h, int(kc))
                            r_parts = [r_h.outer, r_h.inner]
                        else:
                            r_parts = [r_h]

                        # Reorder so outer tiles match for zero-init & accum,
                        # and reduction loop(s) wrap (i.inner, j.inner).
                        desired: list[Any] = []
                        for bn in batch_names:
                            bz_h = _loop_handle(cur, f"{bn}_zero")
                            b_h = _loop_handle(cur, bn)
                            if bz_h is not None:
                                desired.append(bz_h)
                            if b_h is not None:
                                desired.append(b_h)
                        desired.extend(
                            [
                                iz_h.outer,
                                i_h.outer,
                                jz_h.outer,
                                j_h.outer,
                                iz_h.inner,
                                jz_h.inner,
                                *r_parts,
                                i_h.inner,
                                j_h.inner,
                            ]
                        )
                        cur = cur.interchange(*desired)
                        # Fuse matching outer loops when legal.
                        for bn in batch_names:
                            bz_h = _loop_handle(cur, f"{bn}_zero")
                            b_h = _loop_handle(cur, bn)
                            if bz_h is not None and b_h is not None:
                                cur = cur.fuse(bz_h, b_h)
                        cur = cur.fuse(iz_h.outer, i_h.outer)
                        cur = cur.fuse(jz_h.outer, j_h.outer)
                        return cur

                    s_work, ok_reg = _try_schedule_step(
                        s_work,
                        f"register_tile({i_name}={eff_mr}, {j_name}={eff_nr}"
                        + (f", {r_name}={kc}" if kc else "")
                        + ") + interchange + fuse",
                        _do_reg_tile,
                        steps,
                    )

                if ok_reg:
                    s_work, _ = _try_schedule_step(
                        s_work,
                        f"unroll({i_name}.inner)",
                        lambda s: s.unroll(_loop_handle(s, f"{i_name}_inner")),
                        steps,
                    )
                    s_work, _ = _try_schedule_step(
                        s_work,
                        f"simd({j_name}.inner)",
                        lambda s: s.simd(_loop_handle(s, f"{j_name}_inner")),
                        steps,
                    )
                    if openmp:
                        outer_par = s_work.order[0]
                        par_h = _loop_handle(s_work, outer_par)
                        if par_h is not None:
                            s_work, _ = _try_schedule_step(
                                s_work,
                                f"parallel({outer_par})",
                                lambda s, h=par_h: s.parallel(h),
                                steps,
                            )
                    steps.append(
                        PresetStepRecord(
                            step="optimize_lir(register_accumulator_hoisting)",
                            status="hint",
                            evidence="structural-checked",
                            details=(
                                f"enables {eff_mr}x{eff_nr} scalar register-"
                                "accumulator hoisting in optimize_lir()"
                            ),
                        )
                    )
                    return s_work

    # Pattern 2: General 2D/3D compute/stencil nest -> tile + simd + parallel.
    if len(order) >= 2:
        # Tile the innermost 2 loops (for 2D) or last 2-3 loops (for 3D).
        spatial_to_tile = order[-2:] if len(order) == 2 else order[-2:]
        t0, t1 = _normalize_tile_sizes(tile_size, 2, (16, 16))
        h0 = _loop_handle(sched, spatial_to_tile[0])
        h1 = _loop_handle(sched, spatial_to_tile[1])
        if h0 is not None and h1 is not None:
            sched, ok_tile = _try_schedule_step(
                sched,
                f"tile({spatial_to_tile[0]}, {spatial_to_tile[1]}, {t0}, {t1})",
                lambda s: s.tile(h0, h1, t0, t1),
                steps,
            )
            if ok_tile:
                inner_name = f"{spatial_to_tile[1]}_inner"
                inner_h = _loop_handle(sched, inner_name)
                if inner_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({inner_name})",
                        lambda s, h=inner_h: s.simd(h),
                        steps,
                    )
        if openmp and sched.order:
            outer_name = sched.order[0]
            outer_h = _loop_handle(sched, outer_name)
            if outer_h is not None and outer_name not in sched.tags:
                sched, _ = _try_schedule_step(
                    sched,
                    f"parallel({outer_name})",
                    lambda s, h=outer_h: s.parallel(h),
                    steps,
                )
    elif len(order) == 1:
        loop_name = order[0]
        w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
        h = _loop_handle(sched, loop_name)
        if h is not None:
            sched, ok_split = _try_schedule_step(
                sched,
                f"split({loop_name}, {w})",
                lambda s: s.split(h, w),
                steps,
            )
            if ok_split:
                in_h = _loop_handle(sched, f"{loop_name}_inner")
                out_h = _loop_handle(sched, f"{loop_name}_outer")
                if in_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({loop_name}.inner)",
                        lambda s: s.simd(in_h),
                        steps,
                    )
                if openmp and out_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"parallel({loop_name}.outer)",
                        lambda s: s.parallel(out_h),
                        steps,
                    )

    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="hint",
            evidence="structural-checked",
            details="full-tile specialization and accumulator hoisting on LIR lowering",
        )
    )
    return sched


def _apply_cpu_tensor_sweep_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    openmp = bool(opts.get("openmp", True))
    raw_parity = opts.get("parity", "even_odd")
    parity = str(raw_parity) if raw_parity is not None else None
    fold_axes = opts.get("fold_axes")
    matrix = opts.get("matrix")
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    # 1. Even/odd parity folding via checked Schedule.fold_symmetric()
    axes_to_try: list[Any] = []
    if parity is None:
        axes_to_try = []
    elif fold_axes is not None:
        if isinstance(fold_axes, Sequence) and not isinstance(fold_axes, str | bytes):
            axes_to_try = list(fold_axes)
        else:
            axes_to_try = [fold_axes]
    elif sched._sums:
        # Auto-discover output axes paired with reductions for parity folding.
        for nm in sched.order:
            h = _loop_handle(sched, nm)
            if h is not None:
                axes_to_try.append(h)

    folded_any = False
    for ax in axes_to_try:
        assert parity is not None
        ax_h = _loop_handle(sched, ax) if isinstance(ax, str) else ax
        if ax_h is None:
            continue
        sched, ok = _try_schedule_step(
            sched,
            f"fold_symmetric({ax_h!r}, parity={parity!r})",
            lambda s, h=ax_h, p=parity: s.fold_symmetric(h, parity=p, matrix=matrix),
            steps,
        )
        if ok:
            folded_any = True
            if fold_axes is None:
                # Auto-fold first valid separable axis unless explicit list given.
                break

    # 2. Cache-resident separable sweep scheduling (X -> Y -> Z order preserved,
    # inner SIMD + outer OpenMP parallel where ISL-legal).
    order = tuple(sched.order)
    if len(order) >= 2 and not folded_any:
        # For non-folded separable sweeps, split innermost axis for SIMD and
        # parallelize outermost independent axis.
        inner_nm = order[-1]
        in_h = _loop_handle(sched, inner_nm)
        w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
        if in_h is not None and inner_nm not in sched.tags:
            sched, ok_sp = _try_schedule_step(
                sched, f"split({inner_nm}, {w})", lambda s, h=in_h: s.split(h, w), steps
            )
            if ok_sp:
                sub_h = _loop_handle(sched, f"{inner_nm}_inner")
                if sub_h is not None:
                    sched, _ = _try_schedule_step(
                        sched,
                        f"simd({inner_nm}.inner)",
                        lambda s, h=sub_h: s.simd(h),
                        steps,
                    )
    elif order:
        inner_nm = order[-1]
        in_h = _loop_handle(sched, inner_nm)
        if in_h is not None and inner_nm not in sched.tags:
            sched, _ = _try_schedule_step(
                sched, f"simd({inner_nm})", lambda s, h=in_h: s.simd(h), steps
            )

    if openmp and sched.order:
        outer_nm = sched.order[0]
        out_h = _loop_handle(sched, outer_nm)
        if out_h is not None and outer_nm not in sched.tags:
            sched, _ = _try_schedule_step(
                sched, f"parallel({outer_nm})", lambda s, h=out_h: s.parallel(h), steps
            )

    steps.append(
        PresetStepRecord(
            step="optimize_lir(fma_hoisting)",
            status="hint",
            evidence="structural-checked",
            details="cache-resident separable sweep + FMA/register hoisting",
        )
    )
    return sched


def _apply_cpu_recurrence_schedule(
    sched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    openmp = bool(opts.get("openmp", True))
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")

    if sched.target != "c":
        sched, _ = _try_schedule_step(
            sched, "retarget('c')", lambda s: s.retarget("c"), steps
        )

    order = tuple(sched.order)
    # Keep carried/sequential recurrence axes intact (register-resident scalar carry),
    # and apply ISL-checked parallel() on the outermost independent loop only.
    if openmp:
        for nm in order:
            h = _loop_handle(sched, nm)
            if h is None or nm in sched.tags:
                continue
            sched, ok = _try_schedule_step(
                sched, f"parallel({nm})", lambda s, lh=h: s.parallel(lh), steps
            )
            if ok:
                break

    # Vectorize an independent inner axis ONLY if ISL certifies zero loop-carried dep.
    if len(order) >= 2:
        inner_nm = order[-1]
        if inner_nm not in sched.tags:
            in_h = _loop_handle(sched, inner_nm)
            if in_h is not None:
                w = _normalize_tile_sizes(tile_size, 1, (vec_w,))[0]
                sched, ok_sp = _try_schedule_step(
                    sched,
                    f"split({inner_nm}, {w})",
                    lambda s, lh=in_h: s.split(lh, w),
                    steps,
                )
                if ok_sp:
                    sub_h = _loop_handle(sched, f"{inner_nm}_inner")
                    if sub_h is not None:
                        sched, _ = _try_schedule_step(
                            sched,
                            f"simd({inner_nm}.inner)",
                            lambda s, lh=sub_h: s.simd(lh),
                            steps,
                        )

    steps.append(
        PresetStepRecord(
            step="optimize_lir(scalar_carry)",
            status="hint",
            evidence="structural-checked",
            details="register-resident scalar-carry recurrence scheduling",
        )
    )
    return sched


def _apply_gpu_schedule(
    sched: Any,
    gpu_target: Literal["opencl", "cuda"],
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    local_size = opts.get("local_size")
    tile_size = opts.get("tile_size")
    if local_size is None and tile_size is not None:
        local_size = tile_size

    if sched.target != gpu_target:
        sched, _ = _try_schedule_step(
            sched,
            f"retarget({gpu_target!r})",
            lambda s: s.retarget(gpu_target),
            steps,
        )

    order = tuple(sched.order)
    if len(order) >= 2:
        h0 = _loop_handle(sched, order[0])
        h1 = _loop_handle(sched, order[1])
        if h0 is not None and h1 is not None:
            ls = (
                _normalize_tile_sizes(local_size, 2, (16, 16))
                if local_size is not None
                else (16, 16)
            )
            sched, _ = _try_schedule_step(
                sched,
                f"parallel_for(({order[0]}, {order[1]}), local_size={ls})",
                lambda s: s.parallel_for((h0, h1), local_size=ls),
                steps,
            )
    elif len(order) == 1:
        h0 = _loop_handle(sched, order[0])
        if h0 is not None:
            ls1 = (
                _normalize_tile_sizes(local_size, 1, (64,))[0]
                if local_size is not None
                else 64
            )
            sched, _ = _try_schedule_step(
                sched,
                f"parallel_for({order[0]}, local_size={ls1})",
                lambda s: s.parallel_for(h0, local_size=ls1),
                steps,
            )

    prefetch_arrays = opts.get("prefetch_arrays") or ()
    if prefetch_arrays:
        steps.append(
            PresetStepRecord(
                step=f"loopy_prefetch({tuple(prefetch_arrays)!r})",
                status="hint",
                evidence="structural-checked",
                details="delegated lazily to LoopyBackend prefetch/__local staging",
            )
        )
    return sched


# ---------------------------------------------------------------------------
# LIRSchedule AST Discovery & Preset Implementations (Zero loopy)
# ---------------------------------------------------------------------------


def _find_lir_gather_and_ragged_loops(kernel: Any) -> dict[str, Any]:
    """Inspect an ``LIRKernel`` AST for outer, ragged, and indirect-gather loops."""
    from loopty.ir.lir import LIRFor, LIRLet, LIRLoad, LIRVar

    info: dict[str, Any] = {
        "outer_loops": [],
        "ragged_loops": [],
        "gathers": [],  # list of (loop_var, array_name)
    }

    def _expr_has_load(expr: Any) -> bool:
        if isinstance(expr, LIRLoad):
            return True
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None and _expr_has_load(sub):
                return True
        for seq_attr in ("args", "indices"):
            for sub in getattr(expr, seq_attr, ()) or ():
                if _expr_has_load(sub):
                    return True
        return False

    def _find_indirect_loads(
        stmts: Sequence[Any], active_loop: str, out: list[tuple[str, str]]
    ) -> None:
        for st in stmts:
            for attr in ("value", "cond", "start", "stop"):
                sub = getattr(st, attr, None)
                if sub is not None:
                    _walk_expr_for_gather(sub, active_loop, out)
            for idx in getattr(st, "indices", ()) or ():
                _walk_expr_for_gather(idx, active_loop, out)
            for blk_attr in ("body", "then_body", "else_body"):
                blk = getattr(st, blk_attr, None)
                if blk:
                    _find_indirect_loads(blk, active_loop, out)

    def _walk_expr_for_gather(
        expr: Any, active_loop: str, out: list[tuple[str, str]]
    ) -> None:
        if isinstance(expr, LIRLoad):
            # Indirect gather: array indexed by a load that references active_loop.
            for idx in expr.indices:
                if isinstance(idx, LIRLoad) and _expr_uses_var(idx, active_loop):
                    pair = (active_loop, expr.buffer)
                    if pair not in out:
                        out.append(pair)
            for idx in expr.indices:
                _walk_expr_for_gather(idx, active_loop, out)
            return
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None:
                _walk_expr_for_gather(sub, active_loop, out)
        for sub in getattr(expr, "args", ()) or ():
            _walk_expr_for_gather(sub, active_loop, out)

    def _expr_uses_var(expr: Any, var: str) -> bool:
        if isinstance(expr, LIRVar):
            return expr.name == var
        for attr in ("left", "right", "operand", "cond", "then_expr", "else_expr"):
            sub = getattr(expr, attr, None)
            if sub is not None and _expr_uses_var(sub, var):
                return True
        for seq_attr in ("args", "indices"):
            for sub in getattr(expr, seq_attr, ()) or ():
                if _expr_uses_var(sub, var):
                    return True
        return False

    def _walk_block(stmts: Sequence[Any], depth: int, let_from_load: set[str]) -> None:
        local_loaded = set(let_from_load)
        for st in stmts:
            if isinstance(st, LIRLet):
                if _expr_has_load(st.value):
                    local_loaded.add(st.name)
            elif isinstance(st, LIRFor):
                if depth == 0:
                    info["outer_loops"].append(st.var)
                start_ragged = (
                    isinstance(st.start, LIRVar) and st.start.name in local_loaded
                ) or _expr_has_load(st.start)
                stop_ragged = (
                    isinstance(st.stop, LIRVar) and st.stop.name in local_loaded
                ) or _expr_has_load(st.stop)
                if start_ragged or stop_ragged:
                    info["ragged_loops"].append(st.var)
                    _find_indirect_loads(st.body, st.var, info["gathers"])
                _walk_block(st.body, depth + 1, local_loaded)
            else:
                for blk_attr in ("body", "then_body", "else_body"):
                    blk = getattr(st, blk_attr, None)
                    if blk:
                        _walk_block(blk, depth + 1, local_loaded)

    _walk_block(kernel.body, 0, set())
    return info


def _make_inner_region_schedule_fn(
    *, vector_width: int = 4, tile_size: int | None = None
) -> Any:
    """Build a checked Schedule callback for ``LIRSchedule.on_region(...)``."""

    def _transform(s: Any) -> Any:
        order = tuple(s.order)
        if len(order) >= 2:
            # Unroll fixed chunk loop and split+vectorize inner dense axis.
            outer_h = _loop_handle(s, order[0])
            inner_h = _loop_handle(s, order[-1])
            cur = s
            if outer_h is not None:
                try:
                    cur = cur.unroll(outer_h)
                except Exception:  # noqa: BLE001
                    pass
            if inner_h is not None:
                w = int(tile_size) if tile_size is not None else int(vector_width)
                try:
                    cur = cur.split(inner_h, w)
                    sub_h = _loop_handle(cur, f"{order[-1]}_inner")
                    if sub_h is not None:
                        cur = cur.vectorize(sub_h, w)
                except Exception:  # noqa: BLE001
                    try:
                        cur = cur.simd(inner_h)
                    except Exception:  # noqa: BLE001
                        pass
            return cur
        if len(order) == 1:
            h = _loop_handle(s, order[0])
            if h is not None:
                w = int(tile_size) if tile_size is not None else int(vector_width)
                try:
                    cur = s.split(h, w)
                    sub_h = _loop_handle(cur, f"{order[0]}_inner")
                    if sub_h is not None:
                        cur = cur.simd(sub_h)
                    return cur
                except Exception:  # noqa: BLE001
                    pass
        return s

    return _transform


def _apply_cpu_ragged_csr_lir(
    lsched: Any,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
) -> Any:
    chunk_size = int(opts.get("chunk_size") or 4)
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")
    openmp = bool(opts.get("openmp", True))
    certify = bool(opts.get("certify", False))
    strict_soundness = opts.get("strict_soundness")
    contract = opts.get("disjoint_contract")

    ast_info = _find_lir_gather_and_ragged_loops(lsched.kernel)

    # 1. stage_gather on indirect gather reads inside ragged loop(s).
    gather_loop = opts.get("gather_loop")
    gather_array = opts.get("gather_array")
    gathers: list[tuple[str, str]]
    if gather_loop and gather_array:
        gathers = [(str(gather_loop), str(gather_array))]
    else:
        gathers = list(ast_info["gathers"])

    for g_loop, g_arr in gathers:
        try:
            lsched = lsched.stage_gather(g_loop, g_arr)
            ev = lsched.history[-1].evidence if lsched.history else "structural-checked"
            steps.append(
                PresetStepRecord(
                    step=f"stage_gather({g_loop!r}, {g_arr!r})",
                    status="applied",
                    evidence=ev,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"stage_gather({g_loop!r}, {g_arr!r})",
                    status="skipped",
                    evidence="structural-checked",
                    details=str(exc),
                )
            )

    # 2. chunk_ragged on ragged loop(s).
    ragged_loop = opts.get("ragged_loop")
    ragged_loops = [str(ragged_loop)] if ragged_loop else list(ast_info["ragged_loops"])
    chunk_region_names: list[str] = []
    for r_loop in ragged_loops:
        reg_name = f"{r_loop}_chunk{chunk_size}"
        try:
            lsched = lsched.chunk_ragged(r_loop, chunk_size, region_name=reg_name)
            ev = lsched.history[-1].evidence if lsched.history else "structural-checked"
            steps.append(
                PresetStepRecord(
                    step=(
                        f"chunk_ragged({r_loop!r}, {chunk_size}, "
                        f"region_name={reg_name!r})"
                    ),
                    status="applied",
                    evidence=ev,
                )
            )
            chunk_region_names.append(reg_name)
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"chunk_ragged({r_loop!r}, {chunk_size})",
                    status="skipped",
                    evidence="structural-checked",
                    details=str(exc),
                )
            )

    # 3. parallelize_disjoint on outer loop when openmp=True.
    if openmp:
        par_loop = opts.get("parallel_loop")
        par_candidates = (
            [str(par_loop)] if par_loop else list(ast_info["outer_loops"][:1])
        )
        for p_loop in par_candidates:
            try:
                lsched = lsched.parallelize_disjoint(p_loop, contract=contract)
                ev = (
                    lsched.history[-1].evidence
                    if lsched.history
                    else "structural-checked"
                )
                steps.append(
                    PresetStepRecord(
                        step=f"parallelize_disjoint({p_loop!r})",
                        status="applied",
                        evidence=ev,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    PresetStepRecord(
                        step=f"parallelize_disjoint({p_loop!r})",
                        status="skipped",
                        evidence="structural-checked",
                        details=str(exc),
                    )
                )

    # 4. on_region inner checked Schedule tile/unroll/vectorize.
    regions = lsched.regions()
    target_regions = [
        r
        for r in regions
        if r.liftable and (not chunk_region_names or r.name in chunk_region_names)
    ]
    if not target_regions:
        target_regions = [r for r in regions if r.liftable]

    inner_fn = _make_inner_region_schedule_fn(
        vector_width=vec_w,
        tile_size=int(tile_size) if isinstance(tile_size, int) else None,
    )
    for reg in target_regions:
        try:
            lsched = lsched.on_region(
                reg.name,
                inner_fn,
                optimize=True,
                certify=certify,
                strict_soundness=strict_soundness,
            )
            ev = lsched.history[-1].evidence if lsched.history else "ISL-decided"
            steps.append(
                PresetStepRecord(
                    step=f"on_region({reg.name!r}, unroll+split+vectorize)",
                    status="applied",
                    evidence=ev,
                )
            )
        except Exception as exc:  # noqa: BLE001
            steps.append(
                PresetStepRecord(
                    step=f"on_region({reg.name!r})",
                    status="skipped",
                    evidence="ISL-decided",
                    details=str(exc),
                )
            )

    # 5. optimize_lir().
    lsched = lsched.optimize_lir()
    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="applied",
            evidence="structural-checked",
        )
    )
    return lsched


def _apply_generic_lir_preset(
    lsched: Any,
    preset_name: str,
    opts: dict[str, Any],
    steps: list[PresetStepRecord],
    *,
    force_openmp: bool | None = None,
) -> Any:
    openmp = bool(opts.get("openmp", True) if force_openmp is None else force_openmp)
    certify = bool(opts.get("certify", False))
    strict_soundness = opts.get("strict_soundness")
    vec_w = int(opts.get("vector_width") or 4)
    tile_size = opts.get("tile_size")
    contract = opts.get("disjoint_contract")

    from loopty.ir.lir import LIRFor, LIRWhile

    # For recurrence preset, hoist loop-invariant pure bindings first.
    if preset_name == "cpu_recurrence":
        for st in lsched.kernel.body:
            if isinstance(st, LIRWhile) and st.name:
                try:
                    lsched = lsched.hoist_invariant(st.name)
                    steps.append(
                        PresetStepRecord(
                            step=f"hoist_invariant({st.name!r})",
                            status="applied",
                            evidence="structural-checked",
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    steps.append(
                        PresetStepRecord(
                            step=f"hoist_invariant({st.name!r})",
                            status="skipped",
                            evidence="structural-checked",
                            details=str(exc),
                        )
                    )
            elif isinstance(st, LIRFor):
                for inner in st.body:
                    if isinstance(inner, LIRFor):
                        try:
                            lsched = lsched.hoist_invariant(inner.var)
                            steps.append(
                                PresetStepRecord(
                                    step=f"hoist_invariant({inner.var!r})",
                                    status="applied",
                                    evidence="structural-checked",
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            steps.append(
                                PresetStepRecord(
                                    step=f"hoist_invariant({inner.var!r})",
                                    status="skipped",
                                    evidence="structural-checked",
                                    details=str(exc),
                                )
                            )

    if openmp:
        for st in lsched.kernel.body:
            if isinstance(st, LIRFor) and not st.parallel:
                try:
                    lsched = lsched.parallelize_disjoint(st.var, contract=contract)
                    ev = (
                        lsched.history[-1].evidence
                        if lsched.history
                        else "structural-checked"
                    )
                    steps.append(
                        PresetStepRecord(
                            step=f"parallelize_disjoint({st.var!r})",
                            status="applied",
                            evidence=ev,
                        )
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    steps.append(
                        PresetStepRecord(
                            step=f"parallelize_disjoint({st.var!r})",
                            status="skipped",
                            evidence="structural-checked",
                            details=str(exc),
                        )
                    )

    if preset_name != "cpu_recurrence":
        inner_fn = _make_inner_region_schedule_fn(
            vector_width=vec_w,
            tile_size=int(tile_size) if isinstance(tile_size, int) else None,
        )
        for reg in lsched.regions():
            if not reg.liftable:
                continue
            try:
                lsched = lsched.on_region(
                    reg.name,
                    inner_fn,
                    optimize=True,
                    certify=certify,
                    strict_soundness=strict_soundness,
                )
                ev = lsched.history[-1].evidence if lsched.history else "ISL-decided"
                steps.append(
                    PresetStepRecord(
                        step=f"on_region({reg.name!r})",
                        status="applied",
                        evidence=ev,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                steps.append(
                    PresetStepRecord(
                        step=f"on_region({reg.name!r})",
                        status="skipped",
                        evidence="ISL-decided",
                        details=str(exc),
                    )
                )

    lsched = lsched.optimize_lir()
    steps.append(
        PresetStepRecord(
            step="optimize_lir()",
            status="applied",
            evidence="structural-checked",
        )
    )
    return lsched


# ---------------------------------------------------------------------------
# Unified Public Entrypoint: apply_preset(target, preset, **overrides)
# ---------------------------------------------------------------------------


def apply_preset(
    target: Any,
    preset: str | TransformPreset,
    **overrides: Any,
) -> Any:
    """Apply a checked :class:`TransformPreset` to a ``Schedule`` or ``LIRSchedule``.

    Also accepts a ``@kernel`` (automatically wrapped in :class:`Schedule`) or
    an :class:`~loopty.ir.lir.LIRKernel` (automatically wrapped in
    :class:`~loopty.ir.lir_schedule.LIRSchedule`).

    Returns the transformed ``Schedule`` or ``LIRSchedule`` with an immutable
    :class:`PresetReport` attached (accessible via ``.preset`` and ``.explain()``).
    """
    spec = get_preset(preset)
    opts: dict[str, Any] = {**dict(spec.default_overrides), **overrides}
    steps: list[PresetStepRecord] = []

    # Normalize raw @kernel -> Schedule or raw LIRKernel -> LIRSchedule.
    if not _is_schedule(target) and not _is_lir_schedule(target):
        from loopty.ir.lir import LIRKernel

        if isinstance(target, LIRKernel):
            from loopty.ir.lir_schedule import LIRSchedule

            target = LIRSchedule(target)
        elif hasattr(target, "term") and callable(target):
            from loopty.schedule.schedule import Schedule

            init_target = (
                spec.target if spec.target in ("c", "opencl", "cuda", "wasm") else "c"
            )
            target = Schedule(
                target,
                target=init_target,
                strict_soundness=opts.get("strict_soundness"),
            )
        else:
            raise TypeError(
                "apply_preset() expects a Schedule, LIRSchedule, @kernel, or "
                f"LIRKernel; got {type(target).__name__}"
            )

    compile_hints: dict[str, Any] = {
        "preset": spec.name,
        "openmp": bool(opts.get("openmp", spec.target != "wasm")),
        "certify": bool(opts.get("certify", False)),
        "verify_readback": opts.get("verify_readback", True),
        "optimize_lir": True,
    }
    if opts.get("strict_soundness") is not None:
        compile_hints["strict_soundness"] = bool(opts["strict_soundness"])

    if _is_lir_schedule(target):
        if spec.name == "cpu_ragged_csr":
            out = _apply_cpu_ragged_csr_lir(target, opts, steps)
            compile_hints["backend"] = "lir"
        elif spec.name in ("cpu_fast", "cpu_tensor_sweep", "cpu_recurrence"):
            out = _apply_generic_lir_preset(target, spec.name, opts, steps)
            compile_hints["backend"] = "lir"
        elif spec.name == "aot_native":
            out = _apply_generic_lir_preset(target, "cpu_fast", opts, steps)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "native",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name == "aot_wasm":
            compile_hints["openmp"] = False
            out = _apply_generic_lir_preset(
                target, "cpu_fast", opts, steps, force_openmp=False
            )
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "wasm",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name in ("gpu_opencl", "gpu_cuda"):
            gpu_tgt = "opencl" if spec.name == "gpu_opencl" else "cuda"
            out = target
            compile_hints.update(
                {
                    "backend": "loopy",
                    "target": gpu_tgt,
                    "openmp": False,
                    "verify_readback": False,
                    "local_size": opts.get("local_size") or opts.get("tile_size"),
                    "prefetch_arrays": tuple(opts.get("prefetch_arrays") or ()),
                }
            )
            steps.append(
                PresetStepRecord(
                    step=f"gpu_outline_target({gpu_tgt!r})",
                    status="hint",
                    evidence="structural-checked",
                    details=(
                        "lazily specializes affine regions via LoopyBackend / "
                        "loopy_outline on compile"
                    ),
                )
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported preset {spec.name!r}")
    else:
        # Schedule path (affine schedules lower through `loopy` with disk-cached C99).
        if spec.name == "cpu_fast":
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_ragged_csr":
            # On a Schedule, apply checked inner split/SIMD + outer parallel.
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_tensor_sweep":
            out = _apply_cpu_tensor_sweep_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_recurrence":
            out = _apply_cpu_recurrence_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name in ("gpu_opencl", "gpu_cuda"):
            gpu_tgt = "opencl" if spec.name == "gpu_opencl" else "cuda"
            out = _apply_gpu_schedule(target, gpu_tgt, opts, steps)
            compile_hints.update(
                {
                    "backend": "loopy",
                    "target": gpu_tgt,
                    "openmp": False,
                    "verify_readback": False,
                    "local_size": opts.get("local_size") or opts.get("tile_size"),
                    "prefetch_arrays": tuple(opts.get("prefetch_arrays") or ()),
                }
            )
        elif spec.name == "aot_native":
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "native",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name == "aot_wasm":
            compile_hints["openmp"] = False
            out = _apply_cpu_fast_schedule(target, opts, steps, force_openmp=False)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "wasm",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported preset {spec.name!r}")

    report = PresetReport(
        preset=spec.name,
        target=spec.target,
        overrides=opts,
        steps=tuple(steps),
        compile_hints=compile_hints,
    )
    return _attach_preset_report(out, report)

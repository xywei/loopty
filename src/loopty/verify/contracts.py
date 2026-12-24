"""Verified declarative performance contracts for Loopty schedules."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ContractReport",
    "ContractViolation",
    "PerformanceContract",
    "PerformanceContractError",
    "assert_isa",
    "assert_max_barriers",
    "assert_min_roofline_fraction",
    "assert_tiled",
    "assert_vector_width",
    "assert_zero_spills",
    "check_contracts",
    "enforce_contracts",
]


@dataclass(frozen=True)
class ContractViolation:
    """One violated performance contract together with its concrete witness."""

    contract_name: str
    kind: str
    expected: str
    actual: str
    witness: str

    def __str__(self) -> str:
        return (
            f"{self.contract_name} [{self.kind}]: expected {self.expected}, "
            f"got {self.actual}. Witness: {self.witness}"
        )


@dataclass(frozen=True)
class PerformanceContract:
    """Declarative performance invariant verified by :func:`check_contracts`."""

    kind: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    predicate: Callable[..., ContractViolation | None] | None = None


@dataclass(frozen=True)
class ContractReport:
    """Aggregate verification result for a sequence of performance contracts."""

    kernel_name: str
    passed: bool
    checked: int
    violations: tuple[ContractViolation, ...]
    details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"ContractReport({self.kernel_name}): {verdict} "
            f"({self.checked - len(self.violations)}/{self.checked} satisfied)"
        ]
        for v in self.violations:
            lines.append(f"  - {v}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


class PerformanceContractError(AssertionError):
    """Raised by :func:`enforce_contracts` when one or more contracts fail."""

    def __init__(self, report: ContractReport) -> None:
        self.report = report
        self.violations = report.violations
        super().__init__(report.summary())


def _axis_name(axis: Any) -> str:
    if isinstance(axis, str):
        return axis.strip()
    binder = getattr(axis, "_binder", None)
    bname = getattr(binder, "name", None)
    if isinstance(bname, str) and bname:
        return bname
    name = getattr(axis, "name", None)
    if isinstance(name, str) and name:
        return name.split(".")[-1]
    raw = str(axis)
    return raw.split(".")[-1]


def assert_tiled(axis: Any, min_factor: int = 2) -> PerformanceContract:
    """Assert that ``axis`` is genuinely tiled/split by at least ``min_factor``."""
    if (
        isinstance(min_factor, bool)
        or not isinstance(min_factor, int)
        or min_factor < 2
    ):
        raise ValueError(f"min_factor must be an integer >= 2, got {min_factor!r}")
    ax = _axis_name(axis)
    return PerformanceContract(
        kind="tiled",
        name=f"assert_tiled({ax!r}, min_factor={min_factor})",
        params={"axis": ax, "min_factor": int(min_factor)},
    )


def assert_vector_width(min_bits: int = 128) -> PerformanceContract:
    """Assert that the schedule/emitted code uses vector width >= ``min_bits``."""
    if isinstance(min_bits, bool) or not isinstance(min_bits, int) or min_bits < 32:
        raise ValueError(f"min_bits must be an integer >= 32, got {min_bits!r}")
    return PerformanceContract(
        kind="vector_width",
        name=f"assert_vector_width(min_bits={min_bits})",
        params={"min_bits": int(min_bits)},
    )


def assert_isa(isa: str) -> PerformanceContract:
    """Assert that the schedule or emitted code lowers onto ``isa``."""
    if not isinstance(isa, str) or not isa.strip():
        raise ValueError(f"isa must be a non-empty string, got {isa!r}")
    key = isa.strip().lower()
    return PerformanceContract(
        kind="isa",
        name=f"assert_isa({key!r})",
        params={"isa": key},
    )


def assert_zero_spills(
    max_private_bytes: int = 256, *, ask_compiler: bool = False
) -> PerformanceContract:
    """Assert zero register spills and private scratch <= ``max_private_bytes``.

    The registers a thread needs are estimated. ``ask_compiler=True`` compiles the
    kernel, without running it, and reads what ``ptxas`` or ``clang`` reports. Its
    report then replaces the estimate. Where there is no compiler the estimate stands,
    and ``report.details["compiler"]`` says so.
    """
    if (
        isinstance(max_private_bytes, bool)
        or not isinstance(max_private_bytes, int)
        or max_private_bytes < 0
    ):
        raise ValueError(
            f"max_private_bytes must be a non-negative int, got {max_private_bytes!r}"
        )
    return PerformanceContract(
        kind="zero_spills",
        name=f"assert_zero_spills(max_private_bytes={max_private_bytes}"
        + ", ask_compiler=True" * bool(ask_compiler)
        + ")",
        params={
            "max_private_bytes": int(max_private_bytes),
            "ask_compiler": bool(ask_compiler),
        },
    )


def assert_max_barriers(max_dynamic_barriers: int) -> PerformanceContract:
    """Assert dynamic work-group barriers <= ``max_dynamic_barriers``."""
    if (
        isinstance(max_dynamic_barriers, bool)
        or not isinstance(max_dynamic_barriers, int)
        or max_dynamic_barriers < 0
    ):
        raise ValueError(
            "max_dynamic_barriers must be a non-negative int, "
            f"got {max_dynamic_barriers!r}"
        )
    return PerformanceContract(
        kind="max_barriers",
        name=f"assert_max_barriers({max_dynamic_barriers})",
        params={"max_dynamic_barriers": int(max_dynamic_barriers)},
    )


def assert_min_roofline_fraction(
    min_fraction: float,
    *,
    profile: Any | None = None,
    shapes: Mapping[str, int] | None = None,
    against: str = "best_pipe",
    allow_mixed_precision: bool = False,
) -> PerformanceContract:
    """Assert scheduled ceiling reaches >= ``min_fraction`` of the roofline."""
    if (
        not isinstance(min_fraction, int | float)
        or not (0.0 <= float(min_fraction) <= 1.0)
    ):
        raise ValueError(
            f"min_fraction must be in [0.0, 1.0], got {min_fraction!r}"
        )
    if against not in ("best_pipe", "emitted_pipe"):
        raise ValueError(
            f"against must be 'best_pipe' or 'emitted_pipe', got {against!r}"
        )
    return PerformanceContract(
        kind="min_roofline_fraction",
        name=(
            f"assert_min_roofline_fraction({float(min_fraction):.2f}, "
            f"against={against!r})"
        ),
        params={
            "min_fraction": float(min_fraction),
            "profile": profile,
            "shapes": dict(shapes) if shapes is not None else None,
            "against": against,
            "allow_mixed_precision": bool(allow_mixed_precision),
        },
    )


def _schedule_steps(sched: Any) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    steps = getattr(sched, "_steps", ()) or ()
    out: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    for item in steps:
        if isinstance(item, tuple) and len(item) == 3:
            out.append((str(item[0]), tuple(item[1]), dict(item[2])))
    return out


def _inspect_tiled_axis(
    sched: Any,
    axis: str,
    min_factor: int,
    *,
    shapes: Mapping[str, int] | None = None,
    code: str | None = None,
) -> tuple[int, str]:
    """Return ``(observed_tile_factor, witness_detail)`` for ``axis``."""
    steps = _schedule_steps(sched)
    best_step_factor = 1
    step_notes: list[str] = []

    for m, a, kw in steps:
        if m == "split" and len(a) >= 2 and isinstance(a[1], int):
            h_ax = _axis_name(a[0])
            if h_ax == axis or h_ax.startswith(f"{axis}_"):
                f = int(a[1])
                best_step_factor = max(best_step_factor, f)
                step_notes.append(f"split({h_ax}, {f})")
        elif m == "tile" and len(a) >= 4:
            for h, f in ((a[0], a[2]), (a[1], a[3])):
                if isinstance(f, int) and _axis_name(h) == axis:
                    best_step_factor = max(best_step_factor, int(f))
                    step_notes.append(f"tile({axis}, {int(f)})")
        elif m == "unroll" and len(a) >= 1 and _axis_name(a[0]) == axis:
            f = kw.get("factor")
            if isinstance(f, int) and f >= 2:
                best_step_factor = max(best_step_factor, f)
                step_notes.append(f"unroll({axis}, factor={f})")
        elif m == "vectorize" and len(a) >= 1 and _axis_name(a[0]) == axis:
            w = a[1] if len(a) >= 2 and isinstance(a[1], int) else kw.get("width")
            if isinstance(w, int) and w >= 2:
                best_step_factor = max(best_step_factor, w)
                step_notes.append(f"vectorize({axis}, width={w})")
        elif m == "tile_waterfall":
            h_ax = _axis_name(a[0]) if a else ""
            widths = kw.get("widths") or (a[1] if len(a) > 1 else ())
            if (not h_ax or h_ax == axis) and isinstance(widths, Sequence) and widths:
                wmax = max(int(w) for w in widths if isinstance(w, int))
                best_step_factor = max(best_step_factor, wmax)
                step_notes.append(f"tile_waterfall({axis}, widths={tuple(widths)})")
        elif m == "mma_tile":
            f = int(kw.get("m", 16))
            best_step_factor = max(best_step_factor, f)
            step_notes.append(f"mma_tile(m={f})")

    # Inspect lowered Loopy IR inames/domains (also catches WaterfallSchedule!)
    ir_factor = 1
    ir_inames: list[str] = []
    if hasattr(sched, "strips"):
        # WaterfallSchedule object directly
        widths = [int(getattr(st, "width", 1)) for st in getattr(sched, "strips", ())]
        if widths:
            ir_factor = max(ir_factor, max(widths))
            step_notes.append(f"WaterfallSchedule(widths={tuple(widths)})")

    if getattr(sched, "buildable", (False, ""))[0]:
        try:
            from loopty.perf.roofline import _fix_isl_set, _isl_dim_extents

            sub = sched.kernel.default_entrypoint
            ir_inames = sorted(sub.inames.keys())
            smap = {str(k): int(v) for k, v in (shapes or {}).items()}
            defaulted: set[str] = set()
            extents: dict[str, int] = {}
            for dom in sub.domains:
                cset = _fix_isl_set(dom, smap, defaulted)
                extents.update(_isl_dim_extents(cset))

            # Look for split inner iname (e.g. i_inner, i_tile_inner, i_0_inner)
            inner_pat = re.compile(rf"^{re.escape(axis)}(?:_\d+)?_inner$")
            outer_pat = re.compile(rf"^{re.escape(axis)}(?:_\d+)?_outer$")
            has_outer = any(outer_pat.match(n) for n in ir_inames)
            for n in ir_inames:
                if inner_pat.match(n):
                    ext = extents.get(n, 0)
                    if ext >= 2:
                        ir_factor = max(ir_factor, ext)
                    elif has_outer and best_step_factor >= 2:
                        ir_factor = max(ir_factor, best_step_factor)
        except Exception:  # noqa: BLE001
            pass

    observed = max(best_step_factor, ir_factor)

    # If emitted code is provided, verify the code did NOT silently fall back
    # to a plain unit-stride un-tiled loop on `axis`!
    if code is not None:
        code_tiled_evidence = False
        # 1. Split inner/outer loop identifiers in code (e.g. i_outer, i_inner)
        if re.search(rf"\b{re.escape(axis)}(?:_\d+)?_(?:outer|inner)\b", code):
            code_tiled_evidence = True
        # 2. Explicit stride >= min_factor on `axis` (e.g. `i += 4`, `i = i + 4`)
        for m_step in re.finditer(
            rf"\b{re.escape(axis)}\s*(?:\+=\s*(\d+)|=\s*{re.escape(axis)}\s*\+\s*(\d+))",
            code,
        ):
            step_val = int(m_step.group(1) or m_step.group(2))
            if step_val >= min_factor:
                code_tiled_evidence = True
                observed = max(observed, step_val)
        # 3. Unrolled row/tile accumulators (`acc0..acc3` or `r0..r3`) or WMMA
        if "wmma::mma_sync" in code or "wgmma.mma_async" in code:
            code_tiled_evidence = True
        # 4. Detect plain unit-stride loop (`++axis` / `axis++` / `axis += 1`)
        plain_loop = re.search(
            rf"for\s*\([^;]*\b{re.escape(axis)}\b[^;]*;[^;]*;\s*"
            rf"(?:\+\+{re.escape(axis)}|{re.escape(axis)}\+\+|{re.escape(axis)}\s*\+=\s*1)\s*\)",
            code,
        )
        if not code_tiled_evidence:
            if plain_loop:
                return (
                    1,
                    f"Emitted code fell back to un-tiled unit-stride loop "
                    f"'{plain_loop.group(0)}' on axis '{axis}' "
                    f"(schedule steps: {step_notes or 'none'})",
                )
            if observed < min_factor:
                return (
                    observed,
                    f"No tiling >= {min_factor} found on axis '{axis}' in IR "
                    f"(inames={ir_inames}) or emitted code",
                )

    if observed < min_factor:
        return (
            observed,
            f"Axis '{axis}' is not tiled by >= {min_factor} "
            f"(observed factor={observed}, steps={step_notes or 'none'}, "
            f"ir_inames={ir_inames})",
        )
    return observed, f"tiled({axis}) factor={observed} via {step_notes or ir_inames}"


def _inspect_vector_width_bits(
    sched: Any,
    *,
    code: str | None = None,
    compiler_stats: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """Detect effective vector width in bits from schedule, code, and stats."""
    bits = 32
    sources: list[str] = []

    if compiler_stats:
        for key in ("vector_width_bits", "simd_width_bits", "vec_bits"):
            val = compiler_stats.get(key)
            if isinstance(val, int) and val > bits:
                bits = val
                sources.append(f"compiler_stats[{key!r}]={val}")

    # Determine base element bits from Term
    elem_bits = 32
    term = getattr(sched, "term", None)
    if term is not None:
        from loopty.ir.term import ArrType
        from loopty.perf.roofline import _dtype_itemsize_and_kind

        sizes = [
            _dtype_itemsize_and_kind(t.dtype)[0] * 8
            for _, t in term.params
            if isinstance(t, ArrType)
        ]
        if sizes:
            elem_bits = max(sizes)
            bits = max(bits, min(sizes))

    # Schedule steps
    for m, a, kw in _schedule_steps(sched):
        if m == "vectorize":
            w = a[1] if len(a) >= 2 and isinstance(a[1], int) else kw.get("width")
            pat = kw.get("pattern")
            if isinstance(w, int) and w >= 2:
                wb = w * elem_bits
                bits = max(bits, wb)
                sources.append(f"vectorize(width={w})->{wb}b")
            elif pat is not None:
                pat_s = str(pat).lower()
                pb = 512 if "avx512" in pat_s else (256 if "avx2" in pat_s else 128)
                bits = max(bits, pb)
                sources.append(f"vectorize(pattern={pat!r})->{pb}b")
            else:
                bits = max(bits, 128)
                sources.append("vectorize()->128b")
        elif m == "simd":
            bits = max(bits, 128)
            sources.append("simd()->128b")
        elif m == "mma_tile":
            bits = max(bits, 128)
            sources.append("mma_tile()->128b")

    # Loopy VectorizeTag
    if getattr(sched, "buildable", (False, ""))[0]:
        try:
            from loopy.kernel.data import VectorizeTag

            from loopty.perf.roofline import _fix_isl_set, _isl_dim_extents

            sub = sched.kernel.default_entrypoint
            exts: dict[str, int] = {}
            smap: dict[str, int] = {}
            defaulted: set[str] = set()
            for dom in sub.domains:
                exts.update(_isl_dim_extents(_fix_isl_set(dom, smap, defaulted)))
            for name, iname in sub.inames.items():
                if any(isinstance(t, VectorizeTag) for t in iname.tags):
                    wb = max(1, exts.get(name, 4)) * elem_bits
                    bits = max(bits, wb)
                    sources.append(f"VectorizeTag({name})->{wb}b")
        except Exception:  # noqa: BLE001
            pass

    # Emitted code inspection
    if code:
        code_checks = (
            (512, ("__m512", "_mm512_", "zmm")),
            (256, ("__m256", "_mm256_", "ymm")),
            (
                128,
                (
                    "v128_t",
                    "wasm_v128",
                    "wasm_f32x4",
                    "wasm_i32x4",
                    "wasm_i16x8",
                    "wasm_i8x16",
                    "float4",
                    "double2",
                    "int4",
                    "float32x4_t",
                    "int32x4_t",
                    "vdotq_",
                    "__m128",
                    "_mm_",
                    "#pragma omp simd",
                    "wmma::mma_sync",
                    "wgmma.mma_async",
                ),
            ),
            (64, ("float2", "half4", "int2")),
        )
        for width_b, tokens in code_checks:
            for tok in tokens:
                if tok in code:
                    bits = max(bits, width_b)
                    sources.append(f"code:{tok}->{width_b}b")
                    break

    detail = (
        ", ".join(sources)
        if sources
        else f"scalar {bits}-bit (no SIMD/vector tags or intrinsics)"
    )
    return bits, detail


_ISA_PATTERNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # isa_key -> (schedule step/tag hints, code substrings)
    "wmma": (
        ("mma_tile",),
        ("wmma::mma_sync", "nvcuda::wmma", "<mma.h>"),
    ),
    "dmma": (
        ("mma_tile",),
        ("8, 8, 4, double", "_loopty_wmma_f64_", "wmma::mma_sync"),
    ),
    "fp64_dmma": (
        ("mma_tile",),
        ("8, 8, 4, double", "_loopty_wmma_f64_", "wmma::mma_sync"),
    ),
    "wgmma": (
        ("mma_tile",),
        ("wgmma.mma_async", "wgmma"),
    ),
    "tensor_core": (
        ("mma_tile",),
        ("wmma::mma_sync", "wgmma.mma_async", "nvcuda::wmma"),
    ),
    "relaxed_dot": (
        ("wasm_relaxed_simd",),
        (
            "wasm_i16x8_relaxed_dot",
            "wasm_i32x4_relaxed_dot",
            "i8x16.relaxed_dot",
            "relaxed_dot",
        ),
    ),
    "wasm_relaxed_simd": (
        ("wasm_relaxed_simd",),
        (
            "wasm_i16x8_relaxed_dot",
            "wasm_i32x4_relaxed_dot",
            "wasm_f32x4_relaxed_madd",
            "relaxed_dot",
        ),
    ),
    "wasm_simd128": (
        ("wasm_simd128",),
        ("wasm_v128", "wasm_f32x4", "wasm_i32x4", "v128_t"),
    ),
    "dp4a": (
        ("cuda_dp4a", "dp4a"),
        ("__dp4a",),
    ),
    "cuda_dp4a": (
        ("cuda_dp4a", "dp4a"),
        ("__dp4a",),
    ),
    "avx2": (
        ("x86_avx2", "avx2"),
        ("_mm256_", "__m256"),
    ),
    "avx512": (
        ("x86_avx512_vnni", "avx512"),
        ("_mm512_", "__m512"),
    ),
    "neon": (
        ("arm_neon", "neon"),
        ("vdotq_", "vfmaq_", "vld1q_", "float32x4_t"),
    ),
    "omp_simd": (
        ("simd", "omp_simd"),
        ("#pragma omp simd",),
    ),
    "shfl_xor": (
        ("warp", "shfl_xor"),
        ("__shfl_xor_sync", "__shfl_down_sync", "sub_group_shuffle_xor"),
    ),
}


def _inspect_isa(
    sched: Any,
    isa: str,
    *,
    code: str | None = None,
    compiler_stats: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Return ``(present, witness_detail)`` for ``isa``."""
    key = isa.strip().lower()
    step_hints, code_tokens = _ISA_PATTERNS.get(key, ((key,), (key,)))

    if compiler_stats:
        stat_isas = compiler_stats.get("isas") or compiler_stats.get("isa")
        if isinstance(stat_isas, str) and key in stat_isas.lower():
            return True, f"compiler_stats['isa']={stat_isas!r}"
        if isinstance(stat_isas, Sequence | set | frozenset):
            lowered = {str(x).lower() for x in stat_isas}
            if key in lowered or any(h in lowered for h in step_hints):
                return True, f"compiler_stats['isas']={sorted(lowered)}"

    # Check schedule steps
    steps = _schedule_steps(sched)
    for m, _a, kw in steps:
        if m in step_hints:
            return True, f"schedule step {m}(...)"
        pat = kw.get("pattern")
        if isinstance(pat, str) and (pat.lower() == key or pat.lower() in step_hints):
            return True, f"schedule step {m}(..., pattern={pat!r})"

    # Check emitted code
    if code:
        for tok in code_tokens:
            if tok in code:
                return True, f"emitted code contains {tok!r}"

    return (
        False,
        f"Neither schedule steps ({[m for m, _, _ in steps]}) nor emitted code "
        f"contain any evidence of ISA '{key}' (expected one of {code_tokens})",
    )


def _ask_compiler(sched: Any) -> tuple[bool, str, str]:
    """Whether the compiler reported, what it said, and the spills if there are any."""
    from loopty.perf.profiler import inspect_compiler_feedback

    said = inspect_compiler_feedback(sched)
    if said.zero_spills is None:
        why = said.failure or "its output names no registers"
        return False, f"no report of {said.compiler}, only the estimate: {why}", ""
    if said.registers is not None:
        used = f"{said.registers} registers, "
        spilled = (
            f"{said.spill_stores_bytes} B of spill stores and "
            f"{said.spill_loads_bytes} B of spill loads"
        )
    else:
        used, spilled = "", f"{said.spills} spills and {said.reloads} reloads"
    return True, f"{said.compiler} reports {used}{spilled}", (
        "" if said.zero_spills else spilled
    )


def check_contracts(
    sched: Any,
    contracts: Sequence[PerformanceContract],
    *,
    profile: Any | None = None,
    shapes: Mapping[str, int] | None = None,
    code: str | None = None,
    compiler_stats: Mapping[str, Any] | None = None,
) -> ContractReport:
    """Verify every contract in ``contracts`` against ``sched`` and return a report."""
    from loopty.perf.cost_model import analyze_schedule
    from loopty.perf.roofline import analyze_roofline, resolve_hardware_profile

    target = getattr(sched, "target", "opencl")
    kname = getattr(getattr(sched, "term", None), "name", type(sched).__name__)
    hw = resolve_hardware_profile(profile, target=target)

    violations: list[ContractViolation] = []
    details: dict[str, Any] = {"profile": hw.name}

    # Lazily cached analyses so multiple contracts don't recompute
    _cache: dict[str, Any] = {}

    def _get_cm() -> Any:
        if "cm" not in _cache:
            _cache["cm"] = analyze_schedule(
                sched, device=hw.cost_model_device, shape_hints=shapes
            )
        return _cache["cm"]

    def _get_roof(
        prof_override: Any = None,
        shapes_override: Any = None,
        allow_mixed_precision: bool = False,
    ) -> Any:
        rk = (
            "roof",
            getattr(prof_override, "name", prof_override),
            tuple(sorted((shapes_override or {}).items())) if shapes_override else None,
            bool(allow_mixed_precision),
        )
        if rk not in _cache:
            _cache[rk] = analyze_roofline(
                sched,
                profile=prof_override if prof_override is not None else hw,
                shapes=shapes_override if shapes_override is not None else shapes,
                code=code,
                allow_mixed_precision=bool(allow_mixed_precision),
            )
        return _cache[rk]

    for c in contracts:
        if c.predicate is not None:
            res = c.predicate(
                sched,
                profile=hw,
                shapes=shapes,
                code=code,
                compiler_stats=compiler_stats,
            )
            if isinstance(res, ContractViolation):
                violations.append(res)
            continue

        if c.kind == "tiled":
            ax = str(c.params["axis"])
            min_f = int(c.params["min_factor"])
            obs, witness = _inspect_tiled_axis(
                sched, ax, min_f, shapes=shapes, code=code
            )
            details.setdefault("tiled", {})[ax] = obs
            if obs < min_f:
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=f"tile factor >= {min_f} on axis '{ax}'",
                        actual=f"factor={obs}",
                        witness=witness,
                    )
                )

        elif c.kind == "vector_width":
            min_bits = int(c.params["min_bits"])
            obs_bits, witness = _inspect_vector_width_bits(
                sched, code=code, compiler_stats=compiler_stats
            )
            details["vector_width_bits"] = obs_bits
            if obs_bits < min_bits:
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=f"vector width >= {min_bits} bits",
                        actual=f"{obs_bits} bits",
                        witness=witness,
                    )
                )

        elif c.kind == "isa":
            isa = str(c.params["isa"])
            ok, witness = _inspect_isa(
                sched, isa, code=code, compiler_stats=compiler_stats
            )
            details.setdefault("isa", {})[isa] = ok
            if not ok:
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=f"ISA '{isa}' present",
                        actual="not detected",
                        witness=witness,
                    )
                )

        elif c.kind == "zero_spills":
            max_priv = int(c.params["max_private_bytes"])
            spill_fail = False
            actual_parts: list[str] = []
            witness_parts: list[str] = []

            if compiler_stats:
                for sk in ("spill_stores", "spill_loads"):
                    sv = compiler_stats.get(sk, 0)
                    if isinstance(sv, int | float) and sv > 0:
                        spill_fail = True
                        actual_parts.append(f"{sk}={sv}")
                        witness_parts.append(f"compiler_stats reported {sk}={sv} > 0")
                for lk in ("lmem_bytes", "stack_frame_bytes", "private_mem_bytes"):
                    lv = compiler_stats.get(lk)
                    if isinstance(lv, int | float) and lv > max_priv:
                        spill_fail = True
                        actual_parts.append(f"{lk}={lv} B")
                        witness_parts.append(
                            f"compiler_stats reported {lk}={lv} B > {max_priv} B"
                        )

            compiler_spoke = bool(compiler_stats) and any(
                key in compiler_stats for key in ("spill_stores", "spill_loads")
            )
            if c.params.get("ask_compiler") and not compiler_spoke:
                compiler_spoke, said, spilled = _ask_compiler(sched)
                details["compiler"] = said
                if spilled:
                    spill_fail = True
                    actual_parts.append(spilled)
                    witness_parts.append(said)

            cm = _get_cm()
            details["private_mem_bytes"] = cm.private_mem_bytes
            details["estimated_registers"] = cm.estimated_registers_per_item
            limit = cm.device.max_registers_per_item
            if (
                not compiler_spoke
                and cm.device.kind == "gpu"
                and cm.estimated_registers_per_item > limit
            ):
                spill_fail = True
                actual_parts.append(
                    f"about {cm.estimated_registers_per_item} registers (an estimate)"
                )
                witness_parts.append(
                    f"a thread needs about {cm.estimated_registers_per_item} registers "
                    f"and has {limit}; this is an estimate, assert_zero_spills("
                    "ask_compiler=True) reads the report of the compiler"
                )
            if cm.private_mem_bytes > max_priv:
                spill_fail = True
                actual_parts.append(f"__private={cm.private_mem_bytes} B")
                witness_parts.append(
                    f"static analyzer found __private={cm.private_mem_bytes} B "
                    f"(est_regs={cm.estimated_registers_per_item}/item) > {max_priv} B"
                )
            dyn_priv_diags = [
                w
                for w in cm.warnings
                if w.code == "DYNAMIC_PRIVATE_ARRAY_INDEX"
            ]
            if dyn_priv_diags:
                spill_fail = True
                details["dynamic_private_array_indices"] = [
                    w.summary for w in dyn_priv_diags
                ]
                for w in dyn_priv_diags:
                    actual_parts.append("dynamic_private_array_index")
                    witness_parts.append(f"{w.summary} ({w.suggestion})")

            if spill_fail:
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=f"0 spills and __private <= {max_priv} B",
                        actual=", ".join(actual_parts),
                        witness="; ".join(witness_parts),
                    )
                )

        elif c.kind == "max_barriers":
            max_b = int(c.params["max_dynamic_barriers"])
            roof = _get_roof()
            dyn_b = roof.littles_law.dynamic_barriers
            details["dynamic_barriers"] = dyn_b
            if dyn_b > max_b:
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=f"dynamic_barriers <= {max_b}",
                        actual=f"dynamic_barriers={dyn_b}",
                        witness=(
                            f"Schedule executes {dyn_b} dynamic work-group barrier(s) "
                            f"({roof.littles_law.barrier_overhead_us:.2f} us) "
                            f"at shapes={roof.resolved_shapes}"
                        ),
                    )
                )

        elif c.kind == "min_roofline_fraction":
            min_frac = float(c.params["min_fraction"])
            against = str(c.params.get("against", "best_pipe"))
            roof = _get_roof(
                prof_override=c.params.get("profile"),
                shapes_override=c.params.get("shapes"),
                allow_mixed_precision=bool(
                    c.params.get("allow_mixed_precision", False)
                ),
            )
            obs_frac = (
                roof.scheduled_ceiling.emitted_roofline_fraction
                if against == "emitted_pipe"
                else roof.scheduled_ceiling.roofline_fraction
            )
            details["roofline_fraction"] = obs_frac
            if obs_frac < min_frac:
                ll_util = 100.0 * roof.littles_law.littles_law_utilization
                violations.append(
                    ContractViolation(
                        contract_name=c.name,
                        kind=c.kind,
                        expected=(
                            f"roofline_fraction >= {100.0 * min_frac:.1f}% "
                            f"({against})"
                        ),
                        actual=f"{100.0 * obs_frac:.1f}%",
                        witness=(
                            f"Bottleneck='{roof.bottleneck}', "
                            f"emitted_pipe='{roof.isa_pipe_ceiling.emitted_pipe}' "
                            f"(gap={roof.isa_pipe_ceiling.pipe_gap_ratio:.1f}x vs "
                            f"'{roof.isa_pipe_ceiling.best_eligible_pipe}'), "
                            f"Little's-Law util={ll_util:.1f}%"
                        ),
                    )
                )
        else:
            raise ValueError(f"unknown PerformanceContract kind: {c.kind!r}")

    return ContractReport(
        kernel_name=kname,
        passed=not violations,
        checked=len(contracts),
        violations=tuple(violations),
        details=details,
    )


def enforce_contracts(
    sched: Any,
    contracts: Sequence[PerformanceContract],
    *,
    profile: Any | None = None,
    shapes: Mapping[str, int] | None = None,
    code: str | None = None,
    compiler_stats: Mapping[str, Any] | None = None,
) -> ContractReport:
    """Verify ``contracts`` and raise PerformanceContractError on any violation."""
    report = check_contracts(
        sched,
        contracts,
        profile=profile,
        shapes=shapes,
        code=code,
        compiler_stats=compiler_stats,
    )
    if not report.passed:
        raise PerformanceContractError(report)
    return report

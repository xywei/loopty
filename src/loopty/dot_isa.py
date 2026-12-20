"""ISA-aware widening integer dot-product IR detection, proofs, and lowering.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``lanky`` so importing :mod:`loopty`
stays lazy.

Provides:
- :class:`DotSpec`: formal value-range, block-length, accumulator-width, and
  ISA specification for a widening integer dot-product block.
- :func:`range_for_type`: infer exact ``(min_val, max_val)`` integer bounds
  from :data:`~loopty.layout.UInt4`, :data:`~loopty.layout.Int4`, ``Fin[k]``,
  and NumPy integer dtypes.
- :func:`check_dot_obligations`: formally verify operand range, intermediate
  ``int16`` non-overflow, and accumulator non-overflow obligations, emitting
  :class:`lanky.ledger.Fact` objects (``DECIDED`` or ``REFUTED`` with concrete
  counterexample witnesses).
- :func:`detect_widening_dots`: walk Loopty :class:`~loopty.term.Term` IR to
  detect exact widening integer dot-product reductions (direct ``int8`` /
  ``Fin[k]`` dots, packed 4-bit split-half nibble dots, and 4-row batched
  dots) without fragile C-source regexes.
- :func:`emit_isa_dot_helper`: emit verified, portable hardware dot-product
  helpers across all supported ISAs:
  - ``"wasm_simd128"`` (``wasm_i32x4_dot_i16x8``)
  - ``"wasm_relaxed_simd"`` (``wasm_i16x8_relaxed_dot_i8x16_i7x16`` /
    ``wasm_i32x4_relaxed_dot_i8x16_i7x16_add``)
  - ``"x86_avx2"`` (``_mm256_maddubs_epi16`` + ``_mm256_madd_epi16`` /
    signed ``_mm256_cvtepi8_epi16`` + ``_mm256_madd_epi16``)
  - ``"x86_avx_vnni"`` (``_mm256_dpbusd_epi32`` with AVX2 fallback)
  - ``"x86_avx512_vnni"`` (``_mm512_dpbusd_epi32`` with AVX-VNNI/AVX2 fallback)
  - ``"arm_neon"`` (``vdotq_s32`` / ``vdotq_u32`` with portable NEON fallback)
  - ``"cuda_dp4a"`` (``__dp4a``)
- :func:`lower_widening_dot`: end-to-end IR detection + obligation checking +
  multi-ISA helper and C lowering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "SUPPORTED_ISAS",
    "DetectedDot",
    "DotSpec",
    "WideningDotLowering",
    "check_dot_obligations",
    "detect_widening_dots",
    "emit_isa_dot_helper",
    "lower_widening_dot",
    "range_for_type",
]

SUPPORTED_ISAS: tuple[str, ...] = (
    "wasm_simd128",
    "wasm_relaxed_simd",
    "x86_avx2",
    "x86_avx_vnni",
    "x86_avx512_vnni",
    "arm_neon",
    "cuda_dp4a",
)

_ISA_ALIASES: dict[str, str] = {
    "wasm": "wasm_simd128",
    "wasm_simd128": "wasm_simd128",
    "wasm_relaxed": "wasm_relaxed_simd",
    "wasm_relaxed_simd": "wasm_relaxed_simd",
    "avx2": "x86_avx2",
    "x86_avx2": "x86_avx2",
    "avx_vnni": "x86_avx_vnni",
    "x86_avx_vnni": "x86_avx_vnni",
    "avx512_vnni": "x86_avx512_vnni",
    "x86_avx512_vnni": "x86_avx512_vnni",
    "neon": "arm_neon",
    "arm_neon": "arm_neon",
    "dp4a": "cuda_dp4a",
    "cuda_dp4a": "cuda_dp4a",
    "cuda": "cuda_dp4a",
}

_U7_REQUIRED_ISAS = frozenset(
    {"wasm_relaxed_simd", "x86_avx_vnni", "x86_avx512_vnni"}
)


def _normalize_isa(isa: str) -> str:
    key = isa.strip().lower()
    if key in _ISA_ALIASES:
        return _ISA_ALIASES[key]
    known = ", ".join(SUPPORTED_ISAS)
    raise ValueError(f"unknown dot ISA {isa!r}; expected one of: {known}")


def range_for_type(dtype_or_range: Any) -> tuple[int, int]:
    """Infer exact integer ``(min_val, max_val)`` bounds from a type or range.

    Supports ``(lo, hi)`` tuples, :class:`~loopty.layout.SubByteDType`
    (:data:`~loopty.layout.UInt4`, :data:`~loopty.layout.Int4`), ``Fin[k]``,
    and NumPy integer dtypes.
    """
    import numpy as np

    if (
        isinstance(dtype_or_range, tuple)
        and len(dtype_or_range) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in dtype_or_range)
    ):
        lo, hi = int(dtype_or_range[0]), int(dtype_or_range[1])
        if lo > hi:
            raise ValueError(f"invalid integer range ({lo}, {hi}): min > max")
        return lo, hi

    if hasattr(dtype_or_range, "min_val") and hasattr(dtype_or_range, "max_val"):
        lo = int(dtype_or_range.min_val)
        hi = int(dtype_or_range.max_val)
        return lo, hi

    # Fin[k] from loopty.idx or lanky.prelude
    bound = getattr(dtype_or_range, "bound", None)
    if isinstance(bound, int) and not isinstance(bound, bool) and bound > 0:
        return 0, bound - 1

    try:
        dt = np.dtype(dtype_or_range)
    except TypeError as exc:
        raise TypeError(
            f"cannot infer integer range from {dtype_or_range!r}"
        ) from exc
    if dt.kind not in ("i", "u"):
        raise TypeError(
            f"widening dot requires an integer dtype, got {dt}"
        )
    info = np.iinfo(dt)
    return int(info.min), int(info.max)


@dataclass(frozen=True)
class DotSpec:
    """Formal specification of a widening integer dot-product block."""

    lhs_range: tuple[int, int]
    rhs_range: tuple[int, int]
    block_len: int
    acc_bits: int = 32
    isa: str = "wasm_simd128"
    packed_nibble: bool = False
    nibble_bias: int = 0
    batch_rows: int = 1
    relaxed_dot_mode: str = "auto"
    pair_fold_factor: int | None = None
    name: str = "dot"

    def __post_init__(self) -> None:
        norm_isa = _normalize_isa(self.isa)
        object.__setattr__(self, "isa", norm_isa)
        lo_l, hi_l = range_for_type(self.lhs_range)
        lo_r, hi_r = range_for_type(self.rhs_range)
        object.__setattr__(self, "lhs_range", (lo_l, hi_l))
        object.__setattr__(self, "rhs_range", (lo_r, hi_r))
        if self.block_len <= 0:
            raise ValueError(f"block_len must be positive, got {self.block_len}")
        if self.acc_bits not in (16, 32, 64):
            raise ValueError(
                f"acc_bits must be 16, 32, or 64, got {self.acc_bits}"
            )
        if self.relaxed_dot_mode not in ("auto", "i16x8", "i32x4"):
            raise ValueError(
                f"relaxed_dot_mode must be 'auto', 'i16x8', or 'i32x4', "
                f"got {self.relaxed_dot_mode!r}"
            )
        if self.batch_rows <= 0:
            raise ValueError(f"batch_rows must be positive, got {self.batch_rows}")

    @classmethod
    def from_types(
        cls,
        lhs_type: Any,
        rhs_type: Any,
        block_len: int,
        *,
        acc_bits: int = 32,
        isa: str = "wasm_simd128",
        packed_nibble: bool = False,
        nibble_bias: int = 0,
        batch_rows: int = 1,
        relaxed_dot_mode: str = "auto",
        pair_fold_factor: int | None = None,
        name: str = "dot",
    ) -> DotSpec:
        """Build a :class:`DotSpec` by inferring ranges from Loopty/NumPy types."""
        return cls(
            lhs_range=range_for_type(lhs_type),
            rhs_range=range_for_type(rhs_type),
            block_len=block_len,
            acc_bits=acc_bits,
            isa=isa,
            packed_nibble=packed_nibble,
            nibble_bias=nibble_bias,
            batch_rows=batch_rows,
            relaxed_dot_mode=relaxed_dot_mode,
            pair_fold_factor=pair_fold_factor,
            name=name,
        )

    def effective_relaxed_mode(self) -> str:
        """Resolve ``'auto'`` into ``'i16x8'`` (B<=32) or ``'i32x4'`` (B>=64)."""
        if self.relaxed_dot_mode != "auto":
            return self.relaxed_dot_mode
        return "i16x8" if self.block_len <= 32 else "i32x4"

    def uses_i16_intermediate(self) -> bool:
        """True when the selected ISA/mode accumulates pairwise sums in ``int16``."""
        if self.isa == "wasm_relaxed_simd":
            return self.effective_relaxed_mode() == "i16x8"
        if self.isa == "x86_avx2":
            # AVX2 uses vpmaddubsw (signed int16 intermediate) when rhs is unsigned;
            # signed rhs uses cvtepi8_epi16 + vpmaddwd (direct int32 accumulation).
            return self.rhs_range[0] >= 0
        return False

    def effective_pair_fold(self) -> int:
        """Number of 2-element pairs accumulated in each ``int16`` lane."""
        if self.pair_fold_factor is not None:
            return max(1, int(self.pair_fold_factor))
        if self.isa == "wasm_relaxed_simd" and self.effective_relaxed_mode() == "i16x8":
            if self.batch_rows >= 4:
                return 8  # 4-row hsum4_i16x8 folds 8 pairs = 16 products in int16
            if self.block_len >= 32:
                return 2  # p0 + p1 folds 2 pairs = 4 products in int16
            return 1
        return 1


# {{{ Formal range & non-overflow obligation checker


def _worst_product_extremes(
    lhs_range: tuple[int, int],
    rhs_range: tuple[int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``((max_prod, a_max, b_max), (min_prod, a_min, b_min))``."""
    l0, l1 = lhs_range
    r0, r1 = rhs_range
    corners = [(l1, r1), (l0, r0), (l1, r0), (l0, r1)]
    best_max = max(corners, key=lambda ab: ab[0] * ab[1])
    best_min = min(corners, key=lambda ab: ab[0] * ab[1])
    return (
        (best_max[0] * best_max[1], best_max[0], best_max[1]),
        (best_min[0] * best_min[1], best_min[0], best_min[1]),
    )


def check_dot_obligations(spec: DotSpec) -> tuple[Any, ...]:
    """Formally check operand-range & non-overflow obligations for ``spec``.

    Returns a tuple of :class:`lanky.ledger.Fact` objects, each either
    ``Status.DECIDED`` (formally proved by exact interval arithmetic) or
    ``Status.REFUTED`` with a concrete counterexample witness in
    ``fact.provenance["witness"]``.
    """
    from lanky.ledger import Fact, Status, fact_id

    lhs_min, lhs_max = spec.lhs_range
    rhs_min, rhs_max = spec.rhs_range
    max_abs_lhs = max(abs(lhs_min), abs(lhs_max))
    max_abs_rhs = max(abs(rhs_min), abs(rhs_max))
    owner = spec.name
    facts: list[Any] = []

    # 1. Operand width & 7-bit unsigned RHS obligation
    if spec.isa in _U7_REQUIRED_ISAS:
        u7_ok = 0 <= rhs_min and rhs_max <= 127
        lhs_i8_ok = -128 <= lhs_min and lhs_max <= 127
        if u7_ok and lhs_i8_ok:
            facts.append(
                Fact(
                    id=fact_id(
                        "dot-range", owner, detail=f"{spec.isa}:i7x16_range"
                    ),
                    kind="dot-range",
                    statement=(
                        f"{owner} ({spec.isa}): rhs in [{rhs_min}, {rhs_max}] "
                        f"subset of [0, 127] (7-bit unsigned) and "
                        f"lhs in [{lhs_min}, {lhs_max}] subset of [-128, 127]"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "u7_rhs_range",
                        "isa": spec.isa,
                        "lhs_range": [lhs_min, lhs_max],
                        "rhs_range": [rhs_min, rhs_max],
                    },
                    owner=owner,
                )
            )
        else:
            witness: dict[str, int] = {}
            if rhs_min < 0:
                witness["rhs"] = -1 if rhs_min <= -1 <= rhs_max else rhs_min
                reason = (
                    f"rhs range [{rhs_min}, {rhs_max}] contains negative value "
                    f"rhs = {witness['rhs']} (required [0, 127])"
                )
            elif rhs_max > 127:
                witness["rhs"] = 128 if rhs_min <= 128 <= rhs_max else rhs_max
                reason = (
                    f"rhs range [{rhs_min}, {rhs_max}] exceeds 127 at "
                    f"rhs = {witness['rhs']} (required [0, 127])"
                )
            elif lhs_min < -128:
                witness["lhs"] = lhs_min
                reason = f"lhs = {lhs_min} is below int8 minimum -128"
            else:
                witness["lhs"] = lhs_max
                reason = f"lhs = {lhs_max} exceeds int8 maximum 127"
            facts.append(
                Fact(
                    id=fact_id(
                        "dot-range", owner, detail=f"{spec.isa}:i7x16_range"
                    ),
                    kind="dot-range",
                    statement=(
                        f"{owner} ({spec.isa}): 7-bit unsigned rhs range "
                        f"obligation violated: {reason}"
                    ),
                    term=None,
                    status=Status.REFUTED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "u7_rhs_range",
                        "isa": spec.isa,
                        "lhs_range": [lhs_min, lhs_max],
                        "rhs_range": [rhs_min, rhs_max],
                        "witness": witness,
                        "reason": reason,
                    },
                    owner=owner,
                )
            )
    else:
        # 8-bit operand width check for wasm_simd128 / x86_avx2 / arm_neon / cuda_dp4a
        lhs_ok = -128 <= lhs_min and lhs_max <= 127
        if spec.isa in ("wasm_simd128", "x86_avx2"):
            rhs_ok = (-128 <= rhs_min and rhs_max <= 127) or (
                0 <= rhs_min and rhs_max <= 255
            )
            rhs_desc = "[-128, 127] or [0, 255]"
        else:
            rhs_ok = (-128 <= rhs_min and rhs_max <= 127) or (
                0 <= lhs_min and lhs_max <= 255 and 0 <= rhs_min and rhs_max <= 255
            )
            lhs_ok = lhs_ok or (
                0 <= lhs_min and lhs_max <= 255 and 0 <= rhs_min and rhs_max <= 255
            )
            rhs_desc = "[-128, 127]"
        if lhs_ok and rhs_ok:
            facts.append(
                Fact(
                    id=fact_id("dot-range", owner, detail=f"{spec.isa}:operand_range"),
                    kind="dot-range",
                    statement=(
                        f"{owner} ({spec.isa}): operands lhs in "
                        f"[{lhs_min}, {lhs_max}], rhs in [{rhs_min}, {rhs_max}] "
                        "fit 8-bit widening dot lanes"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "operand_width_8bit",
                        "isa": spec.isa,
                        "lhs_range": [lhs_min, lhs_max],
                        "rhs_range": [rhs_min, rhs_max],
                    },
                    owner=owner,
                )
            )
        else:
            witness = {}
            if not lhs_ok:
                witness["lhs"] = lhs_min if lhs_min < -128 else lhs_max
                reason = f"lhs = {witness['lhs']} outside 8-bit lane range"
            else:
                witness["rhs"] = rhs_min if rhs_min < -128 else rhs_max
                reason = f"rhs = {witness['rhs']} outside {rhs_desc}"
            facts.append(
                Fact(
                    id=fact_id("dot-range", owner, detail=f"{spec.isa}:operand_range"),
                    kind="dot-range",
                    statement=(
                        f"{owner} ({spec.isa}): 8-bit operand width violated: {reason}"
                    ),
                    term=None,
                    status=Status.REFUTED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "operand_width_8bit",
                        "isa": spec.isa,
                        "lhs_range": [lhs_min, lhs_max],
                        "rhs_range": [rhs_min, rhs_max],
                        "witness": witness,
                        "reason": reason,
                    },
                    owner=owner,
                )
            )

    # 2. Intermediate int16 non-overflow obligation (Wasm i16x8 / AVX2 vpmaddubsw)
    if spec.uses_i16_intermediate():
        # AVX2 only uses vpmaddubsw (which saturates at int16) when rhs is unsigned;
        # if rhs is signed on x86_avx2 and pair_fold_factor was not explicitly set,
        # we still check the vpmaddubsw int16 bound so callers see whether
        # vpmaddubsw is safe vs requiring signed widen-to-i16 fallback.
        fold = spec.effective_pair_fold()
        n_products = 2 * fold
        max_pair_sum = n_products * max_abs_lhs * max_abs_rhs
        (max_p, a_hi, b_hi), (min_p, a_lo, b_lo) = _worst_product_extremes(
            spec.lhs_range, spec.rhs_range
        )
        worst_pos_i16 = n_products * max_p
        worst_neg_i16 = n_products * min_p
        i16_ok = (
            max_pair_sum <= 32767
            and worst_pos_i16 <= 32767
            and worst_neg_i16 >= -32768
        )
        if i16_ok:
            facts.append(
                Fact(
                    id=fact_id(
                        "dot-overflow", owner, detail=f"{spec.isa}:i16_no_overflow"
                    ),
                    kind="dot-overflow",
                    statement=(
                        f"{owner} ({spec.isa}): intermediate int16 sum bounded by "
                        f"{n_products} * {max_abs_lhs} * {max_abs_rhs} = "
                        f"{max_pair_sum} <= 32767 (no int16 overflow)"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "i16_no_overflow",
                        "isa": spec.isa,
                        "pair_fold_factor": fold,
                        "products_per_i16": n_products,
                        "max_pair_sum": max_pair_sum,
                        "limit": 32767,
                    },
                    owner=owner,
                )
            )
        else:
            # Prefer positive witness (e.g. a=127, b=127) whenever it overflows int16,
            # otherwise report the exact overflowing corner witness.
            if (
                lhs_max > 0
                and rhs_max > 0
                and n_products * lhs_max * rhs_max > 32767
            ):
                wa, wb = lhs_max, rhs_max
                wsum = n_products * wa * wb
            elif worst_pos_i16 > 32767:
                wa, wb, wsum = a_hi, b_hi, worst_pos_i16
            else:
                wa, wb, wsum = a_lo, b_lo, worst_neg_i16
            facts.append(
                Fact(
                    id=fact_id(
                        "dot-overflow", owner, detail=f"{spec.isa}:i16_no_overflow"
                    ),
                    kind="dot-overflow",
                    statement=(
                        f"{owner} ({spec.isa}): intermediate int16 overflows at "
                        f"a = {wa}, b = {wb} ({n_products} * {wa} * {wb} = {wsum}, "
                        f"outside [-32768, 32767])"
                    ),
                    term=None,
                    status=Status.REFUTED,
                    decided_by="interval_arithmetic",
                    provenance={
                        "obligation": "i16_no_overflow",
                        "isa": spec.isa,
                        "pair_fold_factor": fold,
                        "products_per_i16": n_products,
                        "max_pair_sum": max_pair_sum,
                        "limit": 32767,
                        "witness": {"a": wa, "b": wb, "sum": wsum},
                    },
                    owner=owner,
                )
            )

    # 3. Accumulator int32/acc_bits non-overflow obligation
    acc_max = (1 << (spec.acc_bits - 1)) - 1
    acc_min = -(1 << (spec.acc_bits - 1))
    max_acc_abs = spec.block_len * max_abs_lhs * max_abs_rhs
    (max_p, a_hi, b_hi), (min_p, a_lo, b_lo) = _worst_product_extremes(
        spec.lhs_range, spec.rhs_range
    )
    worst_pos = spec.block_len * max_p
    worst_neg = spec.block_len * min_p
    acc_ok = worst_pos <= acc_max and worst_neg >= acc_min
    if acc_ok:
        facts.append(
            Fact(
                id=fact_id(
                    "dot-overflow",
                    owner,
                    detail=f"{spec.isa}:acc_i{spec.acc_bits}_no_overflow",
                ),
                kind="dot-overflow",
                statement=(
                    f"{owner} ({spec.isa}): int{spec.acc_bits} accumulator bounded by "
                    f"{spec.block_len} * {max_abs_lhs} * {max_abs_rhs} = "
                    f"{max_acc_abs} <= {acc_max} (no overflow)"
                ),
                term=None,
                status=Status.DECIDED,
                decided_by="interval_arithmetic",
                provenance={
                    "obligation": f"acc_i{spec.acc_bits}_no_overflow",
                    "isa": spec.isa,
                    "block_len": spec.block_len,
                    "acc_bits": spec.acc_bits,
                    "max_abs_sum": max_acc_abs,
                    "limit": acc_max,
                },
                owner=owner,
            )
        )
    else:
        if worst_pos > acc_max:
            wa, wb, wsum = a_hi, b_hi, worst_pos
        else:
            wa, wb, wsum = a_lo, b_lo, worst_neg
        facts.append(
            Fact(
                id=fact_id(
                    "dot-overflow",
                    owner,
                    detail=f"{spec.isa}:acc_i{spec.acc_bits}_no_overflow",
                ),
                kind="dot-overflow",
                statement=(
                    f"{owner} ({spec.isa}): int{spec.acc_bits} accumulator overflows "
                    f"at a = {wa}, b = {wb} ({spec.block_len} * {wa} * {wb} = {wsum}, "
                    f"outside [{acc_min}, {acc_max}])"
                ),
                term=None,
                status=Status.REFUTED,
                decided_by="interval_arithmetic",
                provenance={
                    "obligation": f"acc_i{spec.acc_bits}_no_overflow",
                    "isa": spec.isa,
                    "block_len": spec.block_len,
                    "acc_bits": spec.acc_bits,
                    "max_abs_sum": max_acc_abs,
                    "limit": acc_max,
                    "witness": {"a": wa, "b": wb, "sum": wsum},
                },
                owner=owner,
            )
        )

    return tuple(facts)


def _assert_obligations_decided(spec: DotSpec) -> tuple[Any, ...]:
    """Run :func:`check_dot_obligations` and raise ValueError on any REFUTED fact."""
    from lanky.ledger import Status

    facts = check_dot_obligations(spec)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    if refuted:
        details = "; ".join(
            f"{f.statement} (witness={f.provenance.get('witness')})"
            for f in refuted
        )
        raise ValueError(f"dot lowering obligation(s) refuted: {details}")
    return facts


# }}}


# {{{ IR-level widening dot detection on Loopty Term / Schedule


@dataclass(frozen=True)
class DetectedDot:
    """A widening integer dot-product reduction detected in Loopty Term IR."""

    stmt_id: str
    reduction_iname: str
    lhs_array: str
    rhs_array: str
    spec: DotSpec
    outer_inames: tuple[str, ...] = ()
    batch_iname: str | None = None
    lhs_indices: tuple[Any, ...] = ()
    rhs_indices: tuple[Any, ...] = ()


def _int_const(expr: Any) -> int | None:
    import numpy as np

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int | np.integer):
        return int(expr)
    return None


def _const_acc_bits(expr: Any) -> int | None:
    import numpy as np

    if isinstance(expr, np.integer):
        return int(expr.dtype.itemsize * 8)
    return None


def _isl_iname_extent(domain: Any, iname: str) -> int | None:
    import islpy as isl

    if domain is None:
        return None
    try:
        names = list(domain.get_var_names(isl.dim_type.set))
        if iname not in names:
            return None
        dim = names.index(iname)
        lo_v = domain.dim_min_val(dim)
        hi_v = domain.dim_max_val(dim)
        if lo_v.is_int() and hi_v.is_int():
            lo = int(lo_v.to_python())
            hi = int(hi_v.to_python())
            if hi >= lo:
                return hi - lo + 1
    except Exception:  # noqa: BLE001
        return None
    return None


def _linear_offset_in(expr: Any, var_name: str) -> int | None:
    """If ``expr == var_name + c`` (with integer ``c``), return ``c`` else ``None``."""
    import pymbolic.primitives as prim
    from lanky.terms import Add, Var

    if isinstance(expr, prim.Variable | Var) and expr.name == var_name:
        return 0
    if isinstance(expr, prim.Sum | Add):
        found_var = False
        offset = 0
        for child in expr.children:
            c = _int_const(child)
            if c is not None:
                offset += c
            elif (
                isinstance(child, prim.Variable | Var)
                and child.name == var_name
                and not found_var
            ):
                found_var = True
            else:
                return None
        return offset if found_var else None
    return None


@dataclass(frozen=True)
class _ParsedFactor:
    array: str
    indices: tuple[Any, ...]
    k_offset: int
    value_range: tuple[int, int]
    nibble_kind: str | None  # None | "lo" | "hi"
    bias: int
    acc_bits: int | None


def _unwrap_factor(
    expr: Any,
    k_name: str,
    array_types: dict[str, Any],
) -> _ParsedFactor | None:
    """Parse a dot-product factor (widened subscript or nibble extract + bias)."""
    import pymbolic.primitives as prim
    from lanky.terms import Add, Var

    bias = 0
    acc_bits: int | None = None
    cur = expr

    # Peel widening additive biases like (np.int32(0) + x[k]) or (np.int16(-8) + ...)
    while isinstance(cur, Add | prim.Sum):
        non_const: list[Any] = []
        for ch in cur.children:
            c = _int_const(ch)
            if c is not None:
                bias += c
                cb = _const_acc_bits(ch)
                if cb is not None:
                    acc_bits = max(acc_bits or 0, cb)
            else:
                non_const.append(ch)
        if len(non_const) != 1:
            return None
        cur = non_const[0]

    nibble_kind: str | None = None
    nibble_range: tuple[int, int] | None = None

    # Check bit_and(w[...], 15) / rshift(w[...], 4) or bitwise operators
    if isinstance(cur, prim.Call):
        fn = getattr(cur.function, "name", "")
        params = getattr(cur, "parameters", ())
        if fn == "bit_and" and len(params) == 2:
            mask = _int_const(params[1])
            if mask is not None and mask >= 0:
                cur = params[0]
                nibble_range = (0, mask)
                if mask == 15:
                    nibble_kind = "lo"
        elif fn == "rshift" and len(params) == 2:
            shift = _int_const(params[1])
            if shift == 4:
                cur = params[0]
                nibble_range = (0, 15)
                nibble_kind = "hi"
    elif isinstance(cur, prim.BitwiseAnd) and len(cur.children) == 2:
        c0, c1 = _int_const(cur.children[0]), _int_const(cur.children[1])
        if c1 is not None and c1 >= 0:
            cur = cur.children[0]
            nibble_range = (0, c1)
            if c1 == 15:
                nibble_kind = "lo"
        elif c0 is not None and c0 >= 0:
            cur = cur.children[1]
            nibble_range = (0, c0)
            if c0 == 15:
                nibble_kind = "lo"
    elif isinstance(cur, prim.RightShift):
        shift = _int_const(cur.shift)
        if shift == 4:
            cur = cur.shiftee
            nibble_range = (0, 15)
            nibble_kind = "hi"

    if not isinstance(cur, prim.Subscript):
        return None
    if not isinstance(cur.aggregate, prim.Variable | Var):
        return None
    arr_name = cur.aggregate.name
    arr_type = array_types.get(arr_name)
    if arr_type is None:
        return None

    raw_idx = cur.index
    indices = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    if not indices:
        return None

    # Verify unit-stride linear access along k on the innermost axis
    k_offset = _linear_offset_in(indices[-1], k_name)
    if k_offset is None:
        return None

    if nibble_range is not None:
        lo, hi = nibble_range
    else:
        try:
            lo, hi = range_for_type(arr_type.dtype)
        except TypeError:
            return None

    return _ParsedFactor(
        array=arr_name,
        indices=indices,
        k_offset=k_offset,
        value_range=(lo + bias, hi + bias),
        nibble_kind=nibble_kind,
        bias=bias,
        acc_bits=acc_bits,
    )


def _parse_product_pair(
    node: Any,
    k_name: str,
    array_types: dict[str, Any],
) -> tuple[_ParsedFactor, _ParsedFactor] | None:
    import pymbolic.primitives as prim
    from lanky.terms import Product

    if not isinstance(node, Product | prim.Product):
        return None
    if len(node.children) != 2:
        return None
    f0 = _unwrap_factor(node.children[0], k_name, array_types)
    f1 = _unwrap_factor(node.children[1], k_name, array_types)
    if f0 is None or f1 is None:
        return None
    return f0, f1


def _detect_batch_row_iname(
    stmt: Any,
    lhs_indices: tuple[Any, ...],
    rhs_indices: tuple[Any, ...],
) -> tuple[int, str | None]:
    """Detect a 4-row batched outer loop (extent 4 indexing one operand only)."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    def _var_names(idx_tuple: tuple[Any, ...]) -> set[str]:
        out: set[str] = set()
        for it in idx_tuple:
            if isinstance(it, prim.Variable | Var):
                out.add(it.name)
        return out

    lhs_vars = _var_names(lhs_indices)
    rhs_vars = _var_names(rhs_indices)
    for iname in reversed(getattr(stmt, "inames", ())):
        ext = _isl_iname_extent(stmt.domain, iname)
        if ext == 4 and ((iname in rhs_vars) ^ (iname in lhs_vars)):
            return 4, iname
    return 1, None


def _collect_term_reductions(expr: Any) -> list[Any]:
    """Collect all :class:`~loopty.term.Reduction` nodes inside a Term expr."""
    import numpy as np
    import pymbolic.primitives as prim

    from loopty.term import Reduction

    found: list[Any] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes | np.number):
            continue
        if isinstance(cur, Reduction):
            found.append(cur)
            stack.append(cur.body)
            continue
        if hasattr(cur, "children"):
            stack.extend(cur.children)
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.If):
            stack.append(cur.then)
            stack.append(cur.else_)
    return found


def detect_widening_dots(
    source: Any,
    *,
    isa: str = "wasm_simd128",
) -> tuple[DetectedDot, ...]:
    """Walk a Loopty ``Term``, ``Kernel``, or ``Schedule`` to detect widening dots.

    Detects:
    1. Direct integer widening dot reductions (``int8 × int8``, ``int8 × Fin[k]``,
       ``int8 × UInt4``, etc.).
    2. Packed 4-bit split-half nibble dot reductions (``(w & 15) * x[k] +
       (w >> 4) * x[k + B/2]`` with optional ``-8`` bias for ``Int4``).
    3. 4-row batched dot patterns (when an enclosing extent-4 loop indexes one
       operand while broadcasting the activation vector).
    """
    import pymbolic.primitives as prim
    from lanky.terms import Add

    norm_isa = _normalize_isa(isa)
    term = getattr(source, "term", source)
    if not hasattr(term, "stmts") or not hasattr(term, "array_types"):
        raise TypeError(
            "detect_widening_dots expects a Schedule, Kernel, or Term, "
            f"got {type(source).__name__}"
        )

    from loopty.tcb_gate import verify_template_domain_contract

    verify_template_domain_contract(
        source,
        template_name=f"dot_isa:{norm_isa}",
        supported_masks=("dense",),
        allow_guards=False,
    )

    array_types = dict(term.array_types)
    detected: list[DetectedDot] = []

    for stmt in term.stmts:
        assignee_arr = getattr(getattr(stmt, "assignee", None), "array", None)
        assignee_type = array_types.get(assignee_arr) if assignee_arr else None
        default_acc_bits = 32
        if assignee_type is not None:
            try:
                import numpy as np

                dt = np.dtype(assignee_type.dtype)
                if dt.kind in ("i", "u") and dt.itemsize * 8 in (16, 32, 64):
                    default_acc_bits = int(dt.itemsize * 8)
            except TypeError:
                pass

        for red in _collect_term_reductions(stmt.expr):
            if red.op != "sum" or len(red.inames) != 1:
                continue
            k_name = red.inames[0]
            trip = _isl_iname_extent(red.domain, k_name)
            if trip is None or trip <= 0:
                continue

            # Case 1: Direct product a[..., k] * b[..., k]
            direct = _parse_product_pair(red.body, k_name, array_types)
            if direct is not None:
                f0, f1 = direct
                # Canonical order: if exactly one operand is non-negative [0, 127],
                # place it as rhs so u7/vpdpbusd/relaxed-dot obligations align.
                r0_u7 = 0 <= f0.value_range[0] and f0.value_range[1] <= 127
                r1_u7 = 0 <= f1.value_range[0] and f1.value_range[1] <= 127
                lhs_f, rhs_f = (f1, f0) if (r0_u7 and not r1_u7) else (f0, f1)
                acc_bits = max(
                    default_acc_bits,
                    lhs_f.acc_bits or 0,
                    rhs_f.acc_bits or 0,
                )
                if acc_bits not in (16, 32, 64):
                    acc_bits = 32
                batch_rows, batch_iname = _detect_batch_row_iname(
                    stmt, lhs_f.indices, rhs_f.indices
                )
                spec = DotSpec(
                    lhs_range=lhs_f.value_range,
                    rhs_range=rhs_f.value_range,
                    block_len=trip,
                    acc_bits=acc_bits,
                    isa=norm_isa,
                    packed_nibble=False,
                    nibble_bias=0,
                    batch_rows=batch_rows,
                    name=f"{term.name}_{stmt.id}",
                )
                detected.append(
                    DetectedDot(
                        stmt_id=stmt.id,
                        reduction_iname=k_name,
                        lhs_array=lhs_f.array,
                        rhs_array=rhs_f.array,
                        spec=spec,
                        outer_inames=tuple(stmt.inames),
                        batch_iname=batch_iname,
                        lhs_indices=lhs_f.indices,
                        rhs_indices=rhs_f.indices,
                    )
                )
                continue

            # Case 2: Split-half 4-bit nibble pair sum:
            # (w & 15 [+ bias]) * x[k] + (w >> 4 [+ bias]) * x[k + trip]
            if isinstance(red.body, Add | prim.Sum) and len(red.body.children) == 2:
                p0 = _parse_product_pair(red.body.children[0], k_name, array_types)
                p1 = _parse_product_pair(red.body.children[1], k_name, array_types)
                if p0 is None or p1 is None:
                    continue

                def _split_nibble_pair(
                    pair: tuple[_ParsedFactor, _ParsedFactor],
                ) -> tuple[_ParsedFactor, _ParsedFactor] | None:
                    if pair[0].nibble_kind is not None and pair[1].nibble_kind is None:
                        return pair[0], pair[1]
                    if pair[1].nibble_kind is not None and pair[0].nibble_kind is None:
                        return pair[1], pair[0]
                    return None

                s0 = _split_nibble_pair(p0)
                s1 = _split_nibble_pair(p1)
                if s0 is None or s1 is None:
                    continue
                w0, x0 = s0
                w1, x1 = s1
                if {w0.nibble_kind, w1.nibble_kind} != {"lo", "hi"}:
                    continue
                if w0.nibble_kind == "hi":
                    w0, x0, w1, x1 = w1, x1, w0, x0
                if w0.array != w1.array or x0.array != x1.array:
                    continue
                if w0.k_offset != w1.k_offset:
                    continue
                if x1.k_offset - x0.k_offset != trip:
                    continue
                if w0.bias != w1.bias:
                    continue

                acc_bits = max(
                    default_acc_bits,
                    w0.acc_bits or 0,
                    x0.acc_bits or 0,
                )
                if acc_bits not in (16, 32, 64):
                    acc_bits = 32
                batch_rows, batch_iname = _detect_batch_row_iname(
                    stmt, x0.indices, w0.indices
                )
                spec = DotSpec(
                    lhs_range=x0.value_range,
                    rhs_range=w0.value_range,
                    block_len=2 * trip,
                    acc_bits=acc_bits,
                    isa=norm_isa,
                    packed_nibble=True,
                    nibble_bias=w0.bias,
                    batch_rows=batch_rows,
                    name=f"{term.name}_{stmt.id}",
                )
                detected.append(
                    DetectedDot(
                        stmt_id=stmt.id,
                        reduction_iname=k_name,
                        lhs_array=x0.array,
                        rhs_array=w0.array,
                        spec=spec,
                        outer_inames=tuple(stmt.inames),
                        batch_iname=batch_iname,
                        lhs_indices=x0.indices,
                        rhs_indices=w0.indices,
                    )
                )

    return tuple(detected)


# }}}


# {{{ Multi-ISA hardware dot-product helper codegen


def _default_helper_name(spec: DotSpec) -> str:
    isa_tag = spec.isa.replace("x86_", "")
    if spec.packed_nibble:
        kind = "q4_i8" if spec.nibble_bias == -8 else "u4_i8"
    elif spec.rhs_range[0] >= 0 and spec.rhs_range[1] <= 127:
        kind = "i8_u7"
    else:
        kind = "i8_i8"
    return f"loopty_{isa_tag}_dot_{kind}_{spec.block_len}"


def _emit_wasm_simd128(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        if b == 32 and spec.nibble_bias == -8:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t eight = wasm_i8x16_splat(8);
  v128_t wb = wasm_v128_load(wq);
  v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
  v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
  v128_t d0 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_i8x16(wl), wasm_i16x8_load8x8(xq));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_i8x16(wl), wasm_i16x8_load8x8(xq + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_i8x16(wh), wasm_i16x8_load8x8(xq + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_i8x16(wh), wasm_i16x8_load8x8(xq + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 32 and spec.nibble_bias == 0:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wb = wasm_v128_load(wq);
  v128_t wl = wasm_v128_and(wb, mask);
  v128_t wh = wasm_u8x16_shr(wb, 4);
  v128_t d0 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_u8x16(wl), wasm_i16x8_load8x8(xq));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_u8x16(wl), wasm_i16x8_load8x8(xq + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_u8x16(wh), wasm_i16x8_load8x8(xq + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_u8x16(wh), wasm_i16x8_load8x8(xq + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 64 and spec.nibble_bias == 0:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wa = wasm_v128_load(wq);
  v128_t wb = wasm_v128_load(wq + 16);
  v128_t wal = wasm_v128_and(wa, mask);
  v128_t wah = wasm_u8x16_shr(wa, 4);
  v128_t wbl = wasm_v128_and(wb, mask);
  v128_t wbh = wasm_u8x16_shr(wb, 4);
  v128_t d0 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_u8x16(wal), wasm_i16x8_load8x8(xq)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wal), wasm_i16x8_load8x8(xq + 8)));
  v128_t d1 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wbl), wasm_i16x8_load8x8(xq + 16)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wbl), wasm_i16x8_load8x8(xq + 24)));
  v128_t d2 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wah), wasm_i16x8_load8x8(xq + 32)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wah), wasm_i16x8_load8x8(xq + 40)));
  v128_t d3 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wbh), wasm_i16x8_load8x8(xq + 48)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wbh), wasm_i16x8_load8x8(xq + 56)));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        ext_lo = (
            "wasm_i16x8_extend_low_i8x16"
            if spec.nibble_bias < 0
            else "wasm_i16x8_extend_low_u8x16"
        )
        ext_hi = (
            "wasm_i16x8_extend_high_i8x16"
            if spec.nibble_bias < 0
            else "wasm_i16x8_extend_high_u8x16"
        )
        bias_op = (
            f"v128_t bias = wasm_i8x16_splat({-spec.nibble_bias});\n"
            if spec.nibble_bias < 0
            else ""
        )
        sub_l = (
            "wasm_i8x16_sub(wasm_v128_and(wb, mask), bias)"
            if spec.nibble_bias < 0
            else "wasm_v128_and(wb, mask)"
        )
        sub_h = (
            "wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), bias)"
            if spec.nibble_bias < 0
            else "wasm_u8x16_shr(wb, 4)"
        )
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  {bias_op}v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    v128_t wb = wasm_v128_load(wq + k);
    v128_t wl = {sub_l};
    v128_t wh = {sub_h};
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_lo}(wl), wasm_i16x8_load8x8(xq + k)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_hi}(wl), wasm_i16x8_load8x8(xq + k + 8)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_lo}(wh), wasm_i16x8_load8x8(xq + {half} + k)));
    acc = wasm_i32x4_add(
        acc,
        wasm_i32x4_dot_i16x8({ext_hi}(wh), wasm_i16x8_load8x8(xq + {half} + k + 8)));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct int8 x int8 (or int8 x u8)
    rhs_u8 = spec.rhs_range[0] >= 0 and spec.rhs_range[1] > 127
    rhs_ctype = "uint8_t" if rhs_u8 else "int8_t"
    rhs_load = "wasm_u16x8_load8x8" if rhs_u8 else "wasm_i16x8_load8x8"
    if b == 32 and not rhs_u8:
        return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  v128_t d0 = wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(a), wasm_i16x8_load8x8(b));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 8), wasm_i16x8_load8x8(b + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 16), wasm_i16x8_load8x8(b + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 24), wasm_i16x8_load8x8(b + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, {rhs_ctype} const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 8 <= {b}; k += 8) {{
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(a + k), {rhs_load}(b + k)));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_wasm_relaxed_simd(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    mode = spec.effective_relaxed_mode()
    if spec.packed_nibble:
        half = b // 2
        if b == 32 and mode == "i16x8":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wb = wasm_v128_load(wq);
  v128_t p0 = wasm_i16x8_relaxed_dot_i8x16_i7x16(
      wasm_v128_load(xq), wasm_v128_and(wb, mask));
  v128_t p1 = wasm_i16x8_relaxed_dot_i8x16_i7x16(
      wasm_v128_load(xq + 16), wasm_u8x16_shr(wb, 4));
  v128_t s = wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(p0, p1));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 32 and mode == "i32x4":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t wb = wasm_v128_load(wq);
  v128_t s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 16),
      wasm_u8x16_shr(wb, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
          wasm_v128_load(xq), wasm_v128_and(wb, mask), zero));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 64 and mode == "i32x4":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t wa = wasm_v128_load(wq);
  v128_t wb = wasm_v128_load(wq + 16);
  v128_t s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq), wasm_v128_and(wa, mask), zero);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 16), wasm_v128_and(wb, mask), s);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 32), wasm_u8x16_shr(wa, 4), s);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 48), wasm_u8x16_shr(wb, 4), s);
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    v128_t wb = wasm_v128_load(wq + k);
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(xq + k), wasm_v128_and(wb, mask), acc);
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(xq + {half} + k), wasm_u8x16_shr(wb, 4), acc);
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct int8 x u7
    if mode == "i16x8":
        return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    v128_t p = wasm_i16x8_relaxed_dot_i8x16_i7x16(
        wasm_v128_load(a + k), wasm_v128_load(b + k));
    acc = wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(p));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(a + k), wasm_v128_load(b + k), acc);
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


_AVX2_HSUM_HELPER = """\
static inline int32_t loopty_avx2_hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}"""


def _emit_x86_avx2(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        if spec.nibble_bias == 0:
            return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m128i bias = _mm_set1_epi8({-spec.nibble_bias});
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_sub_epi8(_mm_and_si128(wb, mask), bias);
    __m128i wh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(wb, 4), mask), bias);
    __m256i wl16 = _mm256_cvtepi8_epi16(wl);
    __m256i xl16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(xq + k)));
    __m256i wh16 = _mm256_cvtepi8_epi16(wh);
    __m256i xh16 = _mm256_cvtepi8_epi16(
        _mm_loadu_si128((__m128i const *)(xq + {half} + k)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wl16, xl16));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wh16, xh16));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct dot: unsigned rhs -> _mm256_maddubs_epi16 + _mm256_madd_epi16;
    # signed rhs -> _mm256_cvtepi8_epi16 + _mm256_madd_epi16.
    if spec.rhs_range[0] >= 0:
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
    __m256i p16 = _mm256_maddubs_epi16(bv, av);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    __m256i av = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(a + k)));
    __m256i bv = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(b + k)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(av, bv));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_x86_avx_vnni(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
  __m256i ones = _mm256_set1_epi16(1);
#endif
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    acc = _mm256_dpbusd_epi32(acc, w32, x32);
#else
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#endif
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  __m256i acc = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
  __m256i ones = _mm256_set1_epi16(1);
#endif
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    acc = _mm256_dpbusd_epi32(acc, bv, av);
#else
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bv, av), ones));
#endif
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_x86_avx512_vnni(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  __m256i mask = _mm256_set1_epi8(0x0f);
  __m512i acc = _mm512_setzero_si512();
  int32_t k = 0;
  for (; k + 32 <= {half}; k += 32) {{
    __m256i wb = _mm256_loadu_si256((__m256i const *)(wq + k));
    __m256i wl = _mm256_and_si256(wb, mask);
    __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask);
    __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(wl), wh, 1);
    __m256i xl = _mm256_loadu_si256((__m256i const *)(xq + k));
    __m256i xh = _mm256_loadu_si256((__m256i const *)(xq + {half} + k));
    __m512i x64 = _mm512_inserti64x4(_mm512_castsi256_si512(xl), xh, 1);
    acc = _mm512_dpbusd_epi32(acc, w64, x64);
  }}
  int32_t total = _mm512_reduce_add_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
#else
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
#endif
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
#if defined(__AVX512VNNI__)
  __m512i acc = _mm512_setzero_si512();
  int32_t k = 0;
  for (; k + 64 <= {b}; k += 64) {{
    __m512i av = _mm512_loadu_si512((__m512i const *)(a + k));
    __m512i bv = _mm512_loadu_si512((__m512i const *)(b + k));
    acc = _mm512_dpbusd_epi32(acc, bv, av);
  }}
  int32_t total = _mm512_reduce_add_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
#else
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bv, av), ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
#endif
}}"""


def _emit_arm_neon(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        bias_decl = (
            f"  int8x16_t bias = vdupq_n_s8({-spec.nibble_bias});\n"
            if spec.nibble_bias < 0
            else ""
        )
        wl_expr = (
            "vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wb, mask)), bias)"
            if spec.nibble_bias < 0
            else "vreinterpretq_s8_u8(vandq_u8(wb, mask))"
        )
        wh_expr = (
            "vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wb, 4)), bias)"
            if spec.nibble_bias < 0
            else "vreinterpretq_s8_u8(vshrq_n_u8(wb, 4))"
        )
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  uint8x16_t mask = vdupq_n_u8(0x0f);
{bias_decl}  int32x4_t acc = vdupq_n_s32(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    uint8x16_t wb = vld1q_u8(wq + k);
    int8x16_t wl = {wl_expr};
    int8x16_t wh = {wh_expr};
    int8x16_t xl = vld1q_s8(xq + k);
    int8x16_t xh = vld1q_s8(xq + {half} + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, wl, xl);
    acc = vdotq_s32(acc, wh, xh);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wl), vget_low_s8(xl)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(wl), vget_high_s8(xl)));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wh), vget_low_s8(xh)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(wh), vget_high_s8(xh)));
#endif
  }}
  int32_t total = vaddvq_s32(acc);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    both_unsigned = spec.lhs_range[0] >= 0 and spec.rhs_range[0] >= 0
    if both_unsigned:
        return f"""\
static inline uint32_t {fn_name}(
    uint8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  uint32x4_t acc = vdupq_n_u32(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    uint8x16_t av = vld1q_u8(a + k);
    uint8x16_t bv = vld1q_u8(b + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_u32(acc, av, bv);
#else
    acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(av), vget_low_u8(bv)));
    acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(av), vget_high_u8(bv)));
#endif
  }}
  uint32_t total = vaddvq_u32(acc);
  for (; k < {b}; ++k) {{
    total += (uint32_t)a[k] * (uint32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  int32x4_t acc = vdupq_n_s32(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    int8x16_t av = vld1q_s8(a + k);
    int8x16_t bv = vld1q_s8(b + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, av, bv);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(av), vget_low_s8(bv)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(av), vget_high_s8(bv)));
#endif
  }}
  int32_t total = vaddvq_s32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_cuda_dp4a(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        sub_bias = (
            "    lo4 = (int32_t)((uint32_t)lo4 - 0x08080808u);\n"
            "    hi4 = (int32_t)((uint32_t)hi4 - 0x08080808u);\n"
            if spec.nibble_bias == -8
            else ""
        )
        return f"""\
__device__ __forceinline__ int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  int32_t acc = 0;
  int32_t k = 0;
  for (; k + 4 <= {half}; k += 4) {{
    uint32_t w4;
    int32_t xl4, xh4;
    memcpy(&w4, wq + k, 4);
    memcpy(&xl4, xq + k, 4);
    memcpy(&xh4, xq + {half} + k, 4);
    int32_t lo4 = (int32_t)(w4 & 0x0f0f0f0fu);
    int32_t hi4 = (int32_t)((w4 >> 4) & 0x0f0f0f0fu);
{sub_bias}    acc = __dp4a(lo4, xl4, acc);
    acc = __dp4a(hi4, xh4, acc);
  }}
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    acc += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return acc;
}}"""
    return f"""\
__device__ __forceinline__ int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  int32_t acc = 0;
  int32_t k = 0;
  for (; k + 4 <= {b}; k += 4) {{
    int32_t a4, b4;
    memcpy(&a4, a + k, 4);
    memcpy(&b4, b + k, 4);
    acc = __dp4a(a4, b4, acc);
  }}
  for (; k < {b}; ++k) {{
    acc += (int32_t)a[k] * (int32_t)b[k];
  }}
  return acc;
}}"""


def emit_isa_dot_helper(
    spec: DotSpec,
    *,
    fn_name: str | None = None,
    verify: bool = True,
    include_headers: bool = False,
) -> str:
    """Emit a verified hardware dot-product helper function for ``spec``.

    When ``verify=True`` (default), formally checks :func:`check_dot_obligations`
    and refuses code generation with a concrete counterexample if any obligation
    is ``REFUTED``.
    """
    if verify:
        _assert_obligations_decided(spec)

    name = fn_name or _default_helper_name(spec)
    emitters = {
        "wasm_simd128": _emit_wasm_simd128,
        "wasm_relaxed_simd": _emit_wasm_relaxed_simd,
        "x86_avx2": _emit_x86_avx2,
        "x86_avx_vnni": _emit_x86_avx_vnni,
        "x86_avx512_vnni": _emit_x86_avx512_vnni,
        "arm_neon": _emit_arm_neon,
        "cuda_dp4a": _emit_cuda_dp4a,
    }
    body = emitters[spec.isa](spec, name)
    if not include_headers:
        return body

    headers = {
        "wasm_simd128": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "wasm_relaxed_simd": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "x86_avx2": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx512_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "arm_neon": "#include <stdint.h>\n#include <arm_neon.h>\n\n",
        "cuda_dp4a": "#include <stdint.h>\n#include <string.h>\n\n",
    }
    return headers[spec.isa] + body


# }}}


# {{{ End-to-end widening dot lowering


@dataclass(frozen=True)
class WideningDotLowering:
    """Result of IR-level widening dot detection, verification, and ISA codegen."""

    isa: str
    dots: tuple[DetectedDot, ...]
    facts: tuple[Any, ...]
    helper_code: str
    helper_names: tuple[str, ...]
    verified: bool


def _default_isa_for_source(source: Any) -> str:
    target = getattr(source, "target", None)
    if target == "wasm":
        return "wasm_simd128"
    if target == "cuda":
        return "cuda_dp4a"
    return "x86_avx2"


def lower_widening_dot(
    source: Any,
    *,
    isa: str = "auto",
    verify: bool = True,
    include_headers: bool = True,
    relaxed_dot_mode: str = "auto",
) -> WideningDotLowering:
    """Detect widening dot reductions in ``source``, prove obligations, emit ISA code.

    Parameters
    ----------
    source:
        A :class:`~loopty.schedule.Schedule`, :class:`~loopty.kernel.Kernel`,
        or :class:`~loopty.term.Term`.
    isa:
        Target ISA (``"auto"``, ``"wasm_simd128"``, ``"wasm_relaxed_simd"``,
        ``"x86_avx2"``, ``"x86_avx_vnni"``, ``"x86_avx512_vnni"``,
        ``"arm_neon"``, ``"cuda_dp4a"``).
    verify:
        When ``True`` (default), checks every :func:`check_dot_obligations`
        proof and raises :class:`ValueError` with a concrete witness on any
        ``REFUTED`` obligation.
    include_headers:
        Prepend the ISA header include (``<wasm_simd128.h>``, ``<immintrin.h>``,
        ``<arm_neon.h>``, etc.) once at the top of ``helper_code``.
    relaxed_dot_mode:
        ``"auto"``, ``"i16x8"``, or ``"i32x4"`` (applies to
        ``isa="wasm_relaxed_simd"``).
    """
    from lanky.ledger import Status

    from loopty.tcb_gate import verify_template_domain_contract

    eff_isa = (
        _default_isa_for_source(source) if isa == "auto" else _normalize_isa(isa)
    )
    verify_template_domain_contract(
        source,
        template_name=f"dot_isa:{eff_isa}",
        supported_masks=("dense",),
        allow_guards=False,
    )
    dots = detect_widening_dots(source, isa=eff_isa)
    if relaxed_dot_mode != "auto":
        dots = tuple(
            replace(d, spec=replace(d.spec, relaxed_dot_mode=relaxed_dot_mode))
            for d in dots
        )

    all_facts: list[Any] = []
    helper_blocks: list[str] = []
    helper_names: list[str] = []
    seen_helpers: set[str] = set()
    emitted_avx2_hsum = False

    for dot in dots:
        facts = check_dot_obligations(dot.spec)
        all_facts.extend(facts)
        if verify:
            refuted = [f for f in facts if f.status is Status.REFUTED]
            if refuted:
                details = "; ".join(
                    f"{f.statement} (witness={f.provenance.get('witness')})"
                    for f in refuted
                )
                raise ValueError(f"dot lowering obligation(s) refuted: {details}")

        hname = _default_helper_name(dot.spec)
        if hname not in seen_helpers:
            seen_helpers.add(hname)
            helper_names.append(hname)
            code = emit_isa_dot_helper(
                dot.spec, fn_name=hname, verify=False, include_headers=False
            )
            # Deduplicate shared AVX2 horizontal sum helper across multiple helpers
            if eff_isa in ("x86_avx2", "x86_avx_vnni", "x86_avx512_vnni"):
                if emitted_avx2_hsum and _AVX2_HSUM_HELPER in code:
                    code = code.replace(_AVX2_HSUM_HELPER + "\n", "")
                elif _AVX2_HSUM_HELPER in code:
                    emitted_avx2_hsum = True
            helper_blocks.append(code)

    headers = {
        "wasm_simd128": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "wasm_relaxed_simd": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "x86_avx2": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx512_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "arm_neon": "#include <stdint.h>\n#include <arm_neon.h>\n\n",
        "cuda_dp4a": "#include <stdint.h>\n#include <string.h>\n\n",
    }
    prefix = headers[eff_isa] if (include_headers and helper_blocks) else ""
    helper_code = prefix + "\n\n".join(helper_blocks) if helper_blocks else ""
    verified = all(f.status is Status.DECIDED for f in all_facts)

    return WideningDotLowering(
        isa=eff_isa,
        dots=dots,
        facts=tuple(all_facts),
        helper_code=helper_code,
        helper_names=tuple(helper_names),
        verified=verified,
    )


# }}}

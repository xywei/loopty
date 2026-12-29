"""Widening integer dot-product ISA specifications and overflow/range obligations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    """Infer exact integer ``(min_val, max_val)`` bounds from a type or range."""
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

    # Fin[k] from loopty.ir.idx or lanky.prelude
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


def longest_sum(
    lhs_range: tuple[int, int], rhs_range: tuple[int, int], acc_bits: int = 32
) -> int:
    """The most products whose sum fits ``acc_bits`` for all numbers of the ranges."""
    (most, _a, _b), (least, _c, _d) = _worst_product_extremes(lhs_range, rhs_range)
    top = 1 << (acc_bits - 1)
    fits = [(top - 1) // most] if most > 0 else []
    fits += [top // -least] if least < 0 else []
    if not fits:
        raise ValueError("a sum of zeros has no longest one")
    return min(fits)


def check_dot_obligations(spec: DotSpec) -> tuple[Any, ...]:
    """Formally check operand-range & non-overflow obligations for ``spec``."""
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


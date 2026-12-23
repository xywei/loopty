"""Formal verification primitives for GPU hardware layouts and async TMA rings.

Pure-Python decision procedures (zero dependencies beyond :mod:`lanky.ledger`):
1. CuTe-style XOR shared-memory swizzles (:class:`SwizzleSpec`,
   :func:`check_swizzle_bijection`, :func:`analyze_bank_conflicts`,
   :func:`recommend_swizzle`).
2. Warp/warpgroup MMA fragment partitions (:class:`FragmentLayout`,
   :func:`verify_mma_fragment_partition`, :func:`lane_coords`, :func:`owner_of`).
3. Warp-specialized async TMA / ``mbarrier`` circular ring protocols
   (:class:`WarpGroupRingSpec`, :func:`verify_tma_ring_protocol`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, NamedTuple

from lanky.ledger import Fact, Status, fact_id

__all__ = [
    "DECIDED_BY",
    "DMMA_M8N8K4_F64",
    "MMA_LAYOUTS",
    "MMA_M16N8K16_F16",
    "WGMMA_M64N64K16_F16",
    "WGMMA_M64N128K16_F16",
    "BankConflictReport",
    "FragmentLayout",
    "FragmentPartitionProof",
    "RingProtocolProof",
    "SwizzleProof",
    "SwizzleSpec",
    "WarpGroupRingSpec",
    "analyze_bank_conflicts",
    "check_swizzle_bijection",
    "dmma_m8n8k4_f64",
    "lane_coords",
    "mma_m16n8k16_f16",
    "owner_of",
    "recommend_swizzle",
    "verify_mma_fragment_partition",
    "verify_tma_ring_protocol",
    "wgmma_m64n64k16_f16",
    "wgmma_m64n128k16_f16",
]

DECIDED_BY = "hw-layout"


def _validate_int(value: int, *, name: str, min_val: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_val:
        kind = "positive" if min_val == 1 else "non-negative"
        raise ValueError(f"{name} must be {kind}, got {value}")
    return value


def _validate_nonneg_int(value: int, *, name: str) -> int:
    return _validate_int(value, name=name, min_val=0)


def _validate_pos_int(value: int, *, name: str) -> int:
    return _validate_int(value, name=name, min_val=1)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _log2_exact(n: int, *, name: str) -> int:
    _validate_pos_int(n, name=name)
    if not _is_power_of_two(n):
        raise ValueError(f"{name} must be a positive power of two, got {n}")
    return n.bit_length() - 1


def _make_fact(
    kind: str,
    owner: str,
    detail: str,
    statement: str,
    ok: bool,
    provenance: dict[str, Any],
    *,
    label: str = "",
    refuted_extra: dict[str, Any] | None = None,
) -> Fact:
    prov = {"trust_class": "decision-procedure", **provenance}
    if label:
        prov["label"] = label
    if not ok and refuted_extra:
        prov.update(refuted_extra)
    return Fact(
        id=fact_id(kind, owner, detail=detail),
        kind=kind,
        statement=statement,
        term=None,
        status=Status.DECIDED if ok else Status.REFUTED,
        decided_by=DECIDED_BY,
        provenance=prov,
        owner=owner,
    )


# {{{ 1. CuTe-style XOR shared-memory swizzle verification


@dataclass(frozen=True)
class SwizzleSpec:
    """CuTe-style bit-XOR swizzle: ``addr ^ (((addr >> shift) & mask) << base)``."""

    bits: int
    base: int
    shift: int

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.bits, name="bits")
        _validate_nonneg_int(self.base, name="base")
        _validate_nonneg_int(self.shift, name="shift")

    @property
    def mask(self) -> int:
        return (1 << self.bits) - 1

    @property
    def is_identity(self) -> bool:
        return self.bits == 0

    @property
    def is_self_inverse(self) -> bool:
        return self.bits == 0 or abs(self.shift - self.base) >= self.bits

    def apply(self, addr: int) -> int:
        _validate_nonneg_int(addr, name="addr")
        return addr ^ (((addr >> self.shift) & self.mask) << self.base)

    def __call__(self, addr: int) -> int:
        return self.apply(addr)

    @property
    def label(self) -> str:
        return f"Swizzle(bits={self.bits}, base={self.base}, shift={self.shift})"


@dataclass(frozen=True)
class SwizzleProof:
    """Result of :func:`check_swizzle_bijection`."""

    spec: SwizzleSpec
    domain_size: int | None
    is_bijection: bool
    is_involution: bool
    witness: dict[str, Any] | None
    fact: Fact


def _find_non_involution_witness(
    spec: SwizzleSpec, domain_size: int | None
) -> int | None:
    if spec.is_self_inverse:
        return None
    if spec.shift == spec.base:
        x = 1 << spec.base
        return x if (domain_size is None or x < domain_size) else None
    if spec.shift > spec.base:
        x = 1 << (2 * spec.shift - spec.base)
    else:
        x = 1 << spec.shift
        if spec.apply(spec.apply(x)) == x:
            x = 1 << spec.base
    if spec.apply(spec.apply(x)) != x and (domain_size is None or x < domain_size):
        return x
    if domain_size is not None:
        limit = min(domain_size, 1 << (max(spec.base, spec.shift) + spec.bits + 1))
        for cand in range(limit):
            if spec.apply(spec.apply(cand)) != cand:
                return cand
    return None


def _check_finite_closure(spec: SwizzleSpec, domain_size: int) -> dict[str, Any] | None:
    if spec.bits == 0 or domain_size <= (1 << spec.shift):
        return None
    block = 1 << (spec.base + spec.bits)
    rem = domain_size % block
    if rem == 0:
        return None
    base_q = domain_size - rem

    if spec.shift >= spec.base + spec.bits:
        delta = ((base_q >> spec.shift) & spec.mask) << spec.base
        if delta == 0:
            return None
        period = 1 << delta.bit_length()
        if rem % period == 0:
            return None
        r = (rem ^ delta) if (rem ^ delta) < rem else (rem // period) * period
        x = base_q + r
        return {
            "kind": "out_of_domain",
            "x": x,
            "swizzled": spec.apply(x),
            "domain_size": domain_size,
        }

    for x in range(base_q, domain_size):
        y = spec.apply(x)
        if y >= domain_size:
            return {
                "kind": "out_of_domain",
                "x": x,
                "swizzled": y,
                "domain_size": domain_size,
            }
    return None


def check_swizzle_bijection(
    spec: SwizzleSpec,
    domain_size: int | None = None,
    *,
    name: str = "",
) -> SwizzleProof:
    """Prove or refute that ``spec`` is a bijection (and check self-inversion)."""
    if not isinstance(spec, SwizzleSpec):
        raise TypeError(f"spec must be a SwizzleSpec, got {type(spec).__name__}")
    if domain_size is not None:
        _validate_pos_int(domain_size, name="domain_size")

    witness: dict[str, Any] | None = None
    if spec.bits == 0:
        is_bijection = is_involution = True
        proof_method = "identity"
    elif spec.shift == spec.base:
        if domain_size is not None and domain_size <= (1 << spec.base):
            is_bijection = is_involution = True
            proof_method = "degenerate-identity-on-domain"
        else:
            x0, x1 = 0, 1 << spec.base
            is_bijection = is_involution = False
            proof_method = "collision"
            witness = {
                "kind": "collision",
                "x0": x0,
                "x1": x1,
                "swizzled": spec.apply(x0),
                "reason": (
                    f"shift == base == {spec.base} with bits={spec.bits} > 0 zeroes "
                    f"bitfield [{spec.base}, {spec.base + spec.bits}); "
                    f"swizzle({x0}) == swizzle({x1}) == {spec.apply(x0)}"
                ),
            }
    elif domain_size is None:
        is_bijection = True
        is_involution = spec.is_self_inverse
        proof_method = (
            "disjoint-bitfield-involution"
            if is_involution
            else "unit-triangular-f2-automorphism"
        )
    else:
        escape = _check_finite_closure(spec, domain_size)
        if escape is not None:
            is_bijection = is_involution = False
            proof_method = "finite-domain-escape"
            witness = {
                **escape,
                "reason": (
                    f"swizzle({escape['x']}) = {escape['swizzled']} >= "
                    f"domain_size={domain_size} escapes [0, {domain_size})"
                ),
            }
        else:
            is_bijection = True
            is_involution = _find_non_involution_witness(spec, domain_size) is None
            proof_method = (
                "disjoint-bitfield-involution"
                if spec.is_self_inverse
                else "finite-domain-bijection"
            )

    owner = name or spec.label
    dom_str = "N" if domain_size is None else f"[0, {domain_size})"
    fact = _make_fact(
        "swizzle-bijection",
        owner,
        f"B={spec.bits}:M={spec.base}:S={spec.shift}:dom={domain_size}",
        f"{spec.label} is a bijection on {dom_str}",
        is_bijection,
        {
            "bits": spec.bits,
            "base": spec.base,
            "shift": spec.shift,
            "domain_size": domain_size,
            "is_bijection": is_bijection,
            "is_involution": is_involution,
            "proof_method": proof_method,
        },
        label=name,
        refuted_extra={
            "witness": witness,
            "counterexample": witness,
            "reason": witness["reason"] if witness else "not a bijection",
        },
    )
    return SwizzleProof(
        spec=spec,
        domain_size=domain_size,
        is_bijection=is_bijection,
        is_involution=is_involution,
        witness=witness,
        fact=fact,
    )


@dataclass(frozen=True)
class BankConflictReport:
    """Exact shared-memory bank-conflict analysis report."""

    spec: SwizzleSpec
    rows: int
    cols: int
    elem_bytes: int
    access_pattern: str
    n_banks: int
    bank_bytes: int
    max_ways: int
    conflict_free: bool
    transactions_checked: int
    witness: tuple[int, int, int] | None
    witness_detail: dict[str, Any] | None
    fact: Fact


def _record_wave_conflicts(
    lane_words: list[tuple[int, int, tuple[int, ...]]],
    *,
    n_banks: int,
    tx_meta: dict[str, Any],
) -> tuple[int, tuple[int, int, int] | None, dict[str, Any] | None]:
    bank_words: dict[int, dict[int, tuple[int, int]]] = {}
    for lane_id, raw_addr, words in lane_words:
        for word in words:
            seen = bank_words.setdefault(word % n_banks, {})
            if word not in seen:
                seen[word] = (lane_id, raw_addr)

    max_ways = 1
    worst_witness: tuple[int, int, int] | None = None
    worst_detail: dict[str, Any] | None = None
    for bank in sorted(bank_words):
        words_map = bank_words[bank]
        ways = len(words_map)
        if ways > max_ways:
            max_ways = ways
            items = sorted(words_map.items(), key=lambda kv: (kv[1][0], kv[0]))
            (word_a, (lane_a, addr_a)), (word_b, (lane_b, addr_b)) = items[0], items[1]
            worst_witness = (lane_a, lane_b, bank)
            worst_detail = {
                **tx_meta,
                "lane_a": lane_a,
                "lane_b": lane_b,
                "bank": bank,
                "word_a": word_a,
                "word_b": word_b,
                "addr_a": addr_a,
                "addr_b": addr_b,
                "ways": ways,
            }
    return max_ways, worst_witness, worst_detail


def analyze_bank_conflicts(
    spec: SwizzleSpec,
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    access_pattern: str = "row",
    n_banks: int = 32,
    bank_bytes: int = 4,
    warp_size: int = 32,
    name: str = "",
) -> BankConflictReport:
    """Compute exact worst-case shared-memory bank-conflict ways for a 2D tile."""
    if not isinstance(spec, SwizzleSpec):
        raise TypeError(f"spec must be a SwizzleSpec, got {type(spec).__name__}")
    for nm, val in (
        ("rows", rows),
        ("cols", cols),
        ("elem_bytes", elem_bytes),
        ("n_banks", n_banks),
        ("bank_bytes", bank_bytes),
        ("warp_size", warp_size),
    ):
        _validate_pos_int(val, name=nm)
    if access_pattern not in ("row", "col", "ldmatrix_x4"):
        raise ValueError(
            f"access_pattern must be 'row', 'col', or 'ldmatrix_x4', "
            f"got {access_pattern!r}"
        )

    bank_period = n_banks * bank_bytes
    row_bytes = cols * elem_bytes

    def _words_for_span(raw_addr: int, span_bytes: int) -> tuple[int, ...]:
        step = min(span_bytes, bank_bytes)
        words: list[int] = []
        seen: set[int] = set()
        for off in range(0, span_bytes, step):
            w = spec.apply(raw_addr + off) // bank_bytes
            if w not in seen:
                seen.add(w)
                words.append(w)
        return tuple(words)

    if access_pattern == "ldmatrix_x4":
        span_bytes = 16
        if row_bytes < span_bytes or row_bytes % span_bytes != 0:
            raise ValueError(
                f"ldmatrix_x4 requires row_bytes = cols * elem_bytes ({row_bytes}) "
                f"to be a positive multiple of {span_bytes}"
            )
        if span_bytes % bank_bytes != 0:
            raise ValueError(
                "ldmatrix_x4 requires 16 % bank_bytes == 0, "
                f"got bank_bytes={bank_bytes}"
            )
        lanes_per_wave = max(1, min(8, bank_period // span_bytes))
        waves = [
            (
                [
                    (lane, (r0 + lane) * row_bytes + chunk * span_bytes)
                    for lane in range(min(lanes_per_wave, rows - r0))
                ],
                {"pattern": "ldmatrix_x4", "row_start": r0, "chunk_16b": chunk},
            )
            for chunk in range(row_bytes // span_bytes)
            for r0 in range(0, rows, lanes_per_wave)
        ]
    else:
        span_bytes = elem_bytes
        lanes_per_wave = max(1, min(warp_size, bank_period // elem_bytes))
        if access_pattern == "row":
            waves = [
                (
                    [
                        (lane, (r * cols + c0 + lane) * elem_bytes)
                        for lane in range(min(lanes_per_wave, cols - c0))
                    ],
                    {"pattern": "row", "row": r, "col_start": c0},
                )
                for r in range(rows)
                for c0 in range(0, cols, lanes_per_wave)
            ]
        else:
            waves = [
                (
                    [
                        (lane, ((r0 + lane) * cols + c) * elem_bytes)
                        for lane in range(min(lanes_per_wave, rows - r0))
                    ],
                    {"pattern": "col", "row_start": r0, "col": c},
                )
                for c in range(cols)
                for r0 in range(0, rows, lanes_per_wave)
            ]

    max_ways = 1
    best_witness: tuple[int, int, int] | None = None
    best_detail: dict[str, Any] | None = None
    for lane_addrs, tx_meta in waves:
        lane_words = [
            (ln, raw, _words_for_span(raw, span_bytes)) for ln, raw in lane_addrs
        ]
        w_ways, w_wit, w_det = _record_wave_conflicts(
            lane_words, n_banks=n_banks, tx_meta=tx_meta
        )
        if w_ways > max_ways:
            max_ways, best_witness, best_detail = w_ways, w_wit, w_det

    conflict_free = max_ways == 1
    refuted_extra = None
    if not conflict_free:
        assert best_witness is not None and best_detail is not None
        lane_a, lane_b, bank = best_witness
        refuted_extra = {
            "witness": best_witness,
            "counterexample": best_detail,
            "reason": (
                f"{max_ways}-way bank conflict on bank {bank} between lanes "
                f"{lane_a} and {lane_b} under {access_pattern} access"
            ),
        }

    fact = _make_fact(
        "bank-conflict-free",
        name or f"{spec.label}:{access_pattern}",
        f"B={spec.bits}:M={spec.base}:S={spec.shift}:{rows}x{cols}x{elem_bytes}B:{access_pattern}",
        (
            f"{spec.label} is bank-conflict-free for {rows}x{cols} "
            f"({elem_bytes}B) {access_pattern} access ({n_banks}x{bank_bytes}B banks)"
        ),
        conflict_free,
        {
            "bits": spec.bits,
            "base": spec.base,
            "shift": spec.shift,
            "rows": rows,
            "cols": cols,
            "elem_bytes": elem_bytes,
            "access_pattern": access_pattern,
            "n_banks": n_banks,
            "bank_bytes": bank_bytes,
            "max_ways": max_ways,
            "transactions_checked": len(waves),
        },
        label=name,
        refuted_extra=refuted_extra,
    )
    return BankConflictReport(
        spec=spec,
        rows=rows,
        cols=cols,
        elem_bytes=elem_bytes,
        access_pattern=access_pattern,
        n_banks=n_banks,
        bank_bytes=bank_bytes,
        max_ways=max_ways,
        conflict_free=conflict_free,
        transactions_checked=len(waves),
        witness=best_witness,
        witness_detail=best_detail,
        fact=fact,
    )


def recommend_swizzle(
    cols: int,
    elem_bytes: int,
    *,
    n_banks: int = 32,
    bank_bytes: int = 4,
    vector_bytes: int | None = None,
) -> SwizzleSpec:
    """Compute the canonical conflict-free :class:`SwizzleSpec` for a row-major tile."""
    for nm, val in (
        ("cols", cols),
        ("elem_bytes", elem_bytes),
        ("n_banks", n_banks),
        ("bank_bytes", bank_bytes),
    ):
        _validate_pos_int(val, name=nm)

    bank_period = n_banks * bank_bytes
    period_log2 = _log2_exact(bank_period, name="n_banks * bank_bytes")
    row_bytes = cols * elem_bytes
    row_log2 = _log2_exact(row_bytes, name="cols * elem_bytes")

    if vector_bytes is not None:
        atom_bytes = vector_bytes
        _log2_exact(atom_bytes, name="vector_bytes")
        if atom_bytes < elem_bytes:
            raise ValueError(
                f"vector_bytes ({atom_bytes}) must be >= elem_bytes ({elem_bytes})"
            )
    elif elem_bytes <= 2:
        atom_bytes = min(16, row_bytes, bank_period)
    else:
        atom_bytes = max(elem_bytes, bank_bytes)

    if atom_bytes > bank_period:
        raise ValueError(
            f"atom_bytes ({atom_bytes}) must not exceed bank period ({bank_period})"
        )
    if atom_bytes > row_bytes:
        raise ValueError(
            f"atom_bytes ({atom_bytes}) must not exceed row_bytes ({row_bytes})"
        )

    base = _log2_exact(atom_bytes, name="atom_bytes")
    return SwizzleSpec(
        bits=max(0, min(row_log2, period_log2) - base),
        base=base,
        shift=max(period_log2, row_log2),
    )


# }}}


# {{{ 2. Warp & warpgroup MMA fragment-layout partition verification


@dataclass(frozen=True)
class FragmentLayout:
    """Exact warp or warpgroup MMA register-fragment coordinate partition."""

    name: str
    instruction: str
    m: int
    n: int
    k: int
    n_lanes: int
    n_warps: int
    regs_per_lane: int
    d_coords: tuple[tuple[tuple[int, int], ...], ...]
    a_coords: tuple[tuple[tuple[int, int], ...], ...] | None = None
    b_coords: tuple[tuple[tuple[int, int], ...], ...] | None = None
    dtype_in: str = "f16"
    dtype_acc: str = "f32"
    reg_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("FragmentLayout.name must be non-empty")
        for nm in ("m", "n", "k", "n_lanes", "n_warps", "regs_per_lane", "reg_bits"):
            _validate_pos_int(getattr(self, nm), name=nm)


def _quad_a_coords(
    row_base: int, group_id: int, tid: int
) -> tuple[tuple[int, int], ...]:
    r0, r1, c0 = row_base + group_id, row_base + group_id + 8, 2 * tid
    return (
        (r0, c0),
        (r0, c0 + 1),
        (r1, c0),
        (r1, c0 + 1),
        (r0, c0 + 8),
        (r0, c0 + 9),
        (r1, c0 + 8),
        (r1, c0 + 9),
    )


def _build_mma_m16n8k16_f16() -> FragmentLayout:
    d_coords, a_coords, b_coords = [], [], []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        d_coords.append(
            ((g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1))
        )
        a_coords.append(_quad_a_coords(0, g, t))
        b_coords.append(((2 * t, g), (2 * t + 1, g), (2 * t + 8, g), (2 * t + 9, g)))
    return FragmentLayout(
        name="mma_m16n8k16_f16",
        instruction="mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        m=16,
        n=8,
        k=16,
        n_lanes=32,
        n_warps=1,
        regs_per_lane=4,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=tuple(b_coords),
    )


def _build_dmma_m8n8k4_f64() -> FragmentLayout:
    d_coords, a_coords, b_coords = [], [], []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        d_coords.append(((g, 2 * t), (g, 2 * t + 1)))
        a_coords.append(((g, t),))
        b_coords.append(((t, g),))
    return FragmentLayout(
        name="dmma_m8n8k4_f64",
        instruction="mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64",
        m=8,
        n=8,
        k=4,
        n_lanes=32,
        n_warps=1,
        regs_per_lane=2,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=tuple(b_coords),
        dtype_in="f64",
        dtype_acc="f64",
        reg_bits=64,
    )


def _build_wgmma_m64nNk16_f16(n: int) -> FragmentLayout:
    if n <= 0 or n % 8 != 0:
        raise ValueError(f"WGMMA N must be a positive multiple of 8, got {n}")
    n_groups = n // 8
    d_coords, a_coords = [], []
    for lane in range(128):
        row_base = (lane >> 5) * 16
        g, t = (lane & 31) >> 2, lane & 3
        d_coords.append(
            tuple(
                coord
                for grp in range(n_groups)
                for coord in (
                    (row_base + g, grp * 8 + 2 * t),
                    (row_base + g, grp * 8 + 2 * t + 1),
                    (row_base + g + 8, grp * 8 + 2 * t),
                    (row_base + g + 8, grp * 8 + 2 * t + 1),
                )
            )
        )
        a_coords.append(_quad_a_coords(row_base, g, t))
    return FragmentLayout(
        name=f"wgmma_m64n{n}k16_f16",
        instruction=f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16",
        m=64,
        n=n,
        k=16,
        n_lanes=128,
        n_warps=4,
        regs_per_lane=4 * n_groups,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=None,
    )


mma_m16n8k16_f16: FragmentLayout = _build_mma_m16n8k16_f16()
MMA_M16N8K16_F16: FragmentLayout = mma_m16n8k16_f16
dmma_m8n8k4_f64: FragmentLayout = _build_dmma_m8n8k4_f64()
DMMA_M8N8K4_F64: FragmentLayout = dmma_m8n8k4_f64
wgmma_m64n64k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(64)
WGMMA_M64N64K16_F16: FragmentLayout = wgmma_m64n64k16_f16
wgmma_m64n128k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(128)
WGMMA_M64N128K16_F16: FragmentLayout = wgmma_m64n128k16_f16

MMA_LAYOUTS: dict[str, FragmentLayout] = {
    layout.name: layout
    for layout in (
        mma_m16n8k16_f16,
        dmma_m8n8k4_f64,
        wgmma_m64n64k16_f16,
        wgmma_m64n128k16_f16,
    )
}


def _operand_table(
    layout: FragmentLayout, operand: str
) -> tuple[tuple[tuple[int, int], ...], int, int]:
    key = operand.upper()
    if key == "D":
        return layout.d_coords, layout.m, layout.n
    if key == "A":
        if layout.a_coords is None:
            raise ValueError(
                f"{layout.name} has no register-resident operand A fragment"
            )
        return layout.a_coords, layout.m, layout.k
    if key == "B":
        if layout.b_coords is None:
            raise ValueError(
                f"{layout.name} has no register-resident operand B fragment"
            )
        return layout.b_coords, layout.k, layout.n
    raise ValueError(f"operand must be 'D', 'A', or 'B', got {operand!r}")


def lane_coords(
    layout: FragmentLayout, lane_id: int, *, operand: str = "D"
) -> tuple[tuple[int, int], ...]:
    """Return the exact tuple of ``(row, col)`` coordinates owned by ``lane_id``."""
    if isinstance(lane_id, bool) or not isinstance(lane_id, int):
        raise TypeError(f"lane_id must be an int, got {type(lane_id).__name__}")
    table, _, _ = _operand_table(layout, operand)
    if not (0 <= lane_id < len(table)):
        raise IndexError(
            f"lane_id {lane_id} out of range [0, {len(table)}) for {layout.name}"
        )
    return table[lane_id]


def owner_of(
    layout: FragmentLayout, row: int, col: int, *, operand: str = "D"
) -> tuple[int, int]:
    """Return the unique ``(lane_id, reg_idx)`` owning ``(row, col)`` in ``layout``."""
    table, dim0, dim1 = _operand_table(layout, operand)
    op = operand.upper()
    if not (0 <= row < dim0 and 0 <= col < dim1):
        raise IndexError(
            f"coordinate ({row}, {col}) out of bounds for {layout.name}.{op} "
            f"of shape ({dim0}, {dim1})"
        )
    matches = [
        (lane_id, reg_idx)
        for lane_id, regs in enumerate(table)
        for reg_idx, coord in enumerate(regs)
        if coord == (row, col)
    ]
    if not matches:
        raise ValueError(
            f"coordinate ({row}, {col}) is not owned by any lane in {layout.name}.{op}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"coordinate ({row}, {col}) has duplicate owners {matches} "
            f"in {layout.name}.{op}"
        )
    return matches[0]


@dataclass(frozen=True)
class FragmentPartitionProof:
    """Result of :func:`verify_mma_fragment_partition`."""

    layout: FragmentLayout
    is_bijection: bool
    duplicates: tuple[dict[str, Any], ...]
    missing_cells: tuple[tuple[int, int], ...]
    out_of_bounds: tuple[dict[str, Any], ...]
    operand_errors: dict[str, dict[str, Any]]
    cta_tiling_valid: bool | None
    acc_elems_per_thread: int
    acc_regs_32b_per_thread: int
    fact: Fact


def _verify_grid_bijection(
    table: tuple[tuple[tuple[int, int], ...], ...],
    *,
    expected_lanes: int,
    dim0: int,
    dim1: int,
    expected_regs: int | None = None,
) -> tuple[
    list[dict[str, Any]], list[tuple[int, int]], list[dict[str, Any]], list[str]
]:
    duplicates: list[dict[str, Any]] = []
    out_of_bounds: list[dict[str, Any]] = []
    shape_errors: list[str] = []
    if len(table) != expected_lanes:
        shape_errors.append(f"expected {expected_lanes} lanes, found {len(table)}")

    owners: dict[tuple[int, int], tuple[int, int]] = {}
    for lane_id, regs in enumerate(table):
        if expected_regs is not None and len(regs) != expected_regs:
            shape_errors.append(
                f"lane {lane_id} has {len(regs)} entries, expected {expected_regs}"
            )
        for reg_idx, (r, c) in enumerate(regs):
            if not (0 <= r < dim0 and 0 <= c < dim1):
                out_of_bounds.append(
                    {
                        "lane": lane_id,
                        "reg": reg_idx,
                        "coord": (r, c),
                        "shape": (dim0, dim1),
                    }
                )
            elif (r, c) in owners:
                prev = owners[(r, c)]
                duplicates.append(
                    {
                        "coord": (r, c),
                        "first_owner": {"lane": prev[0], "reg": prev[1]},
                        "duplicate_owner": {"lane": lane_id, "reg": reg_idx},
                    }
                )
            else:
                owners[(r, c)] = (lane_id, reg_idx)

    missing = [(r, c) for r in range(dim0) for c in range(dim1) if (r, c) not in owners]
    return duplicates, missing, out_of_bounds, shape_errors


def verify_mma_fragment_partition(
    layout: FragmentLayout,
    *,
    cta_m: int | None = None,
    cta_n: int | None = None,
    cta_k: int | None = None,
    n_warps: int | None = None,
    check_operands: bool = True,
    name: str = "",
) -> FragmentPartitionProof:
    """Exhaustively prove or refute MMA/WGMMA fragment partition bijectivity."""
    if not isinstance(layout, FragmentLayout):
        raise TypeError(f"layout must be a FragmentLayout, got {type(layout).__name__}")

    d_dups, d_missing, d_oob, d_shape_errs = _verify_grid_bijection(
        layout.d_coords,
        expected_lanes=layout.n_lanes,
        dim0=layout.m,
        dim1=layout.n,
        expected_regs=layout.regs_per_lane,
    )
    operand_errors: dict[str, dict[str, Any]] = {}
    if d_shape_errs:
        operand_errors["D"] = {"shape_errors": d_shape_errs}

    if check_operands:
        for op_name, tbl, d0, d1 in (
            ("A", layout.a_coords, layout.m, layout.k),
            ("B", layout.b_coords, layout.k, layout.n),
        ):
            if tbl is not None:
                dups, miss, oob, errs = _verify_grid_bijection(
                    tbl, expected_lanes=layout.n_lanes, dim0=d0, dim1=d1
                )
                if dups or miss or oob or errs:
                    operand_errors[op_name] = {
                        "duplicates": dups,
                        "missing_cells": miss,
                        "out_of_bounds": oob,
                        "shape_errors": errs,
                    }

    cta_errors: list[str] = []
    cta_tiling_valid: bool | None = None
    tiles_per_group = 1
    if any(p is not None for p in (cta_m, cta_n, cta_k, n_warps)):
        eff_m = layout.m if cta_m is None else _validate_pos_int(cta_m, name="cta_m")
        eff_n = layout.n if cta_n is None else _validate_pos_int(cta_n, name="cta_n")
        eff_k = layout.k if cta_k is None else _validate_pos_int(cta_k, name="cta_k")
        eff_w = (
            layout.n_warps
            if n_warps is None
            else _validate_pos_int(n_warps, name="n_warps")
        )
        for nm, val, div_nm, div in (
            ("cta_m", eff_m, "layout.m", layout.m),
            ("cta_n", eff_n, "layout.n", layout.n),
            ("cta_k", eff_k, "layout.k", layout.k),
            ("n_warps", eff_w, "layout.n_warps", layout.n_warps),
        ):
            if val % div != 0:
                cta_errors.append(f"{nm}={val} is not divisible by {div_nm}={div}")
        if not cta_errors:
            m_tiles, n_tiles_mn = eff_m // layout.m, eff_n // layout.n
            total_mn_tiles = m_tiles * n_tiles_mn
            n_groups = eff_w // layout.n_warps
            if total_mn_tiles < n_groups or total_mn_tiles % n_groups != 0:
                cta_errors.append(
                    f"CTA has {total_mn_tiles} MMA tiles ({m_tiles}x{n_tiles_mn}) "
                    f"which cannot be evenly partitioned across {n_groups} "
                    f"warp/warpgroup unit(s) ({eff_w} warps)"
                )
            else:
                tiles_per_group = total_mn_tiles // n_groups
        cta_tiling_valid = not cta_errors

    acc_elems_per_thread = tiles_per_group * layout.regs_per_lane
    acc_regs_32b_per_thread = acc_elems_per_thread * ((layout.reg_bits + 31) // 32)
    d_bijection = not (d_dups or d_missing or d_oob or d_shape_errs)
    is_bijection = d_bijection and not operand_errors
    overall_ok = is_bijection and (cta_tiling_valid is not False)

    refuted_extra = None
    if not overall_ok:
        reasons: list[str] = []
        if d_dups:
            reasons.append(
                f"{len(d_dups)} duplicate cell(s) in D (first: {d_dups[0]['coord']})"
            )
        if d_missing:
            reasons.append(
                f"{len(d_missing)} uncovered cell(s) in D (first: {d_missing[0]})"
            )
        if d_oob:
            reasons.append(
                f"{len(d_oob)} out-of-bounds cell(s) in D (first: {d_oob[0]['coord']})"
            )
        if operand_errors:
            reasons.append(f"operand fragment error(s) in {sorted(operand_errors)}")
        reasons.extend(cta_errors)
        witness = {
            "duplicates": d_dups,
            "missing_cells": d_missing,
            "out_of_bounds": d_oob,
            "operand_errors": operand_errors,
            "cta_errors": cta_errors,
        }
        refuted_extra = {
            "witness": witness,
            "counterexample": witness,
            "reason": "; ".join(reasons),
        }

    detail = f"{layout.name}:{layout.m}x{layout.n}x{layout.k}"
    if cta_tiling_valid is not None:
        detail += f":cta={cta_m}x{cta_n}x{cta_k}:w={n_warps}"
    fact = _make_fact(
        "mma-fragment-partition",
        name or layout.name,
        detail,
        (
            f"{layout.name} ({layout.instruction}) bijectively partitions "
            f"[0, {layout.m}) x [0, {layout.n}) across {layout.n_lanes} lanes "
            f"({acc_elems_per_thread} acc elems / "
            f"{acc_regs_32b_per_thread} 32b regs per thread)"
        ),
        overall_ok,
        {
            "layout": layout.name,
            "instruction": layout.instruction,
            "m": layout.m,
            "n": layout.n,
            "k": layout.k,
            "n_lanes": layout.n_lanes,
            "n_warps": layout.n_warps,
            "regs_per_lane": layout.regs_per_lane,
            "acc_elems_per_thread": acc_elems_per_thread,
            "acc_regs_32b_per_thread": acc_regs_32b_per_thread,
            "d_bijection": d_bijection,
            "cta_tiling_valid": cta_tiling_valid,
        },
        label=name,
        refuted_extra=refuted_extra,
    )
    return FragmentPartitionProof(
        layout=layout,
        is_bijection=is_bijection,
        duplicates=tuple(d_dups),
        missing_cells=tuple(d_missing),
        out_of_bounds=tuple(d_oob),
        operand_errors=operand_errors,
        cta_tiling_valid=cta_tiling_valid,
        acc_elems_per_thread=acc_elems_per_thread,
        acc_regs_32b_per_thread=acc_regs_32b_per_thread,
        fact=fact,
    )


# }}}


# {{{ 3. Warp-specialized async TMA / mbarrier circular ring protocol verifier


@dataclass(frozen=True)
class WarpGroupRingSpec:
    """Spec of an ``S``-stage Hopper TMA + ``mbarrier`` + WGMMA ring pipeline."""

    stages: int
    producer_warps: int = 4
    consumer_warps: int = 8
    pending: int = 0
    n_tiles: int | None = None
    softmax_overlap: bool = False
    producer_init_phase: int = 1
    consumer_init_phase: int = 0
    release_policy: str = "retired"
    flip_phase_on_wrap: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        _validate_pos_int(self.stages, name="stages")
        _validate_pos_int(self.producer_warps, name="producer_warps")
        _validate_pos_int(self.consumer_warps, name="consumer_warps")
        _validate_nonneg_int(self.pending, name="pending")
        if self.n_tiles is not None:
            _validate_pos_int(self.n_tiles, name="n_tiles")
        if self.producer_init_phase not in (0, 1):
            raise ValueError(
                f"producer_init_phase must be 0 or 1, got {self.producer_init_phase}"
            )
        if self.consumer_init_phase not in (0, 1):
            raise ValueError(
                f"consumer_init_phase must be 0 or 1, got {self.consumer_init_phase}"
            )
        if self.release_policy not in ("retired", "current"):
            raise ValueError(
                "release_policy must be 'retired' or 'current', "
                f"got {self.release_policy!r}"
            )


@dataclass(frozen=True)
class RingProtocolProof:
    """Result of :func:`verify_tma_ring_protocol`."""

    spec: WarpGroupRingSpec
    n_tiles: int
    safe: bool
    race_free: bool
    deadlock_free: bool
    phase_parity_valid: bool
    states_explored: int
    transitions_explored: int
    violation_kind: str | None
    counterexample: tuple[str, ...] | None
    violation_detail: dict[str, Any] | None
    fact: Fact


class _RingState(NamedTuple):
    prod_step: int
    prod_phase: int
    prod_ready: bool
    cons_step: int
    cons_phase: int
    cons_pc: int  # 0=wait_full, 1=issue_wgmma, 2=wait_group, 3=release
    released_count: int
    softmax_done: int
    full_phase: tuple[int, ...]
    empty_phase: tuple[int, ...]
    tma_tile: tuple[int, ...]
    stage_tile: tuple[int, ...]
    inflight: tuple[tuple[int, int], ...]


def _set_idx(seq: tuple[int, ...], idx: int, val: int) -> tuple[int, ...]:
    lst = list(seq)
    lst[idx] = val
    return tuple(lst)


def _reconstruct_trace(
    parent: dict[_RingState, tuple[_RingState | None, str | None]],
    state: _RingState,
    final_action: str | None = None,
) -> tuple[str, ...]:
    steps: list[str] = [final_action] if final_action is not None else []
    cur: _RingState | None = state
    while cur is not None:
        prev, action = parent[cur]
        if action is not None:
            steps.append(action)
        cur = prev
    steps.reverse()
    return tuple(steps)


def verify_tma_ring_protocol(
    spec: WarpGroupRingSpec, *, max_states: int = 200_000
) -> RingProtocolProof:
    """Verify an async Hopper TMA / ``mbarrier`` / WGMMA circular ring via exact BFS."""
    if not isinstance(spec, WarpGroupRingSpec):
        raise TypeError(f"spec must be a WarpGroupRingSpec, got {type(spec).__name__}")
    _validate_pos_int(max_states, name="max_states")

    s_count = spec.stages
    n_tiles = spec.n_tiles if spec.n_tiles is not None else max(2 * s_count + 2, 4)

    init_state = _RingState(
        prod_step=0,
        prod_phase=spec.producer_init_phase,
        prod_ready=False,
        cons_step=0,
        cons_phase=spec.consumer_init_phase,
        cons_pc=0,
        released_count=0,
        softmax_done=0,
        full_phase=(0,) * s_count,
        empty_phase=(0,) * s_count,
        tma_tile=(-1,) * s_count,
        stage_tile=(-1,) * s_count,
        inflight=(),
    )

    def _is_terminal(st: _RingState) -> bool:
        return (
            st.prod_step == n_tiles
            and st.cons_step == n_tiles
            and st.cons_pc == 0
            and st.released_count == n_tiles
            and ((not spec.softmax_overlap) or st.softmax_done == n_tiles)
            and all(t == -1 for t in st.tma_tile)
            and not st.inflight
        )

    def _check_phase_parity(st: _RingState) -> dict[str, Any] | None:
        exp_p = spec.producer_init_phase ^ ((st.prod_step // s_count) & 1)
        if st.prod_phase != exp_p:
            return {
                "role": "producer",
                "step": st.prod_step,
                "actual_phase": st.prod_phase,
                "expected_phase": exp_p,
            }
        exp_c = spec.consumer_init_phase ^ ((st.cons_step // s_count) & 1)
        if st.cons_phase != exp_c:
            return {
                "role": "consumer",
                "step": st.cons_step,
                "actual_phase": st.cons_phase,
                "expected_phase": exp_c,
            }
        if _is_terminal(st):
            for idx in range(s_count):
                tiles_on_stage = (
                    (n_tiles - 1 - idx) // s_count + 1 if idx < n_tiles else 0
                )
                expected_bar = tiles_on_stage & 1
                if (
                    st.full_phase[idx] != expected_bar
                    or st.empty_phase[idx] != expected_bar
                ):
                    return {
                        "role": "terminal_barrier",
                        "stage": idx,
                        "full_phase": st.full_phase[idx],
                        "empty_phase": st.empty_phase[idx],
                        "expected_phase": expected_bar,
                    }
        return None

    parent: dict[_RingState, tuple[_RingState | None, str | None]] = {
        init_state: (None, None)
    }
    adj: dict[_RingState, list[_RingState]] = {init_state: []}
    queue: deque[_RingState] = deque([init_state])
    terminal_states: list[_RingState] = []

    transitions_explored = 0
    violation_kind: str | None = None
    violation_detail: dict[str, Any] | None = None
    counterexample: tuple[str, ...] | None = None

    def _fail(
        kind: str, detail: dict[str, Any], st: _RingState, action: str | None = None
    ) -> None:
        nonlocal violation_kind, violation_detail, counterexample
        violation_kind = kind
        violation_detail = detail
        counterexample = _reconstruct_trace(parent, st, action)

    while queue:
        st = queue.popleft()
        if len(parent) > max_states:
            raise RuntimeError(
                f"state-space limit max_states={max_states} exceeded for "
                f"stages={s_count}, n_tiles={n_tiles}, pending={spec.pending}"
            )
        parity_err = _check_phase_parity(st)
        if parity_err is not None:
            _fail("PHASE_PARITY", parity_err, st)
            break
        if _is_terminal(st):
            terminal_states.append(st)
            continue

        next_edges: list[tuple[str, _RingState]] = []

        # 1. Producer: mbarrier_wait(empty[p_stage], prod_phase)
        if st.prod_step < n_tiles and not st.prod_ready:
            p_stg = st.prod_step % s_count
            if st.empty_phase[p_stg] != st.prod_phase:
                next_edges.append(
                    (
                        f"prod:mbarrier_wait(empty[{p_stg}], phase={st.prod_phase}) "
                        f"[tile={st.prod_step}]",
                        st._replace(prod_ready=True),
                    )
                )

        # 2. Producer: tma_load(p_stage) + mbarrier_arrive_tx(full[p_stage])
        if st.prod_step < n_tiles and st.prod_ready:
            p_stg = st.prod_step % s_count
            act = f"prod:tma_load(stage={p_stg}, tile={st.prod_step})"
            if st.tma_tile[p_stg] != -1:
                _fail(
                    "WAW",
                    {
                        "stage": p_stg,
                        "new_tile": st.prod_step,
                        "active_tma_tile": st.tma_tile[p_stg],
                        "reason": (
                            f"WAW race on stage {p_stg}: producer issued TMA for tile "
                            f"{st.prod_step} while TMA for tile {st.tma_tile[p_stg]} "
                            "is still active"
                        ),
                    },
                    st,
                    act,
                )
                break
            reading_tiles = [t for (t, stg) in st.inflight if stg == p_stg]
            if reading_tiles:
                _fail(
                    "WAR",
                    {
                        "stage": p_stg,
                        "producer_tile": st.prod_step,
                        "inflight_reader_tiles": reading_tiles,
                        "reason": (
                            f"WAR race on stage {p_stg}: producer issued tma_load for "
                            f"tile {st.prod_step} while in-flight WGMMA still reads "
                            f"tile(s) {reading_tiles}"
                        ),
                    },
                    st,
                    act,
                )
                break
            if st.stage_tile[p_stg] != -1 and st.stage_tile[p_stg] >= st.cons_step:
                _fail(
                    "WAR",
                    {
                        "stage": p_stg,
                        "producer_tile": st.prod_step,
                        "unconsumed_tile": st.stage_tile[p_stg],
                        "cons_step": st.cons_step,
                        "reason": (
                            f"WAR race on stage {p_stg}: producer overwrote unconsumed "
                            f"tile {st.stage_tile[p_stg]} with tile {st.prod_step}"
                        ),
                    },
                    st,
                    act,
                )
                break
            nxt_p = st.prod_step + 1
            nxt_phase = (
                st.prod_phase ^ 1
                if (spec.flip_phase_on_wrap and nxt_p % s_count == 0)
                else st.prod_phase
            )
            next_edges.append(
                (
                    act,
                    st._replace(
                        prod_step=nxt_p,
                        prod_phase=nxt_phase,
                        prod_ready=False,
                        tma_tile=_set_idx(st.tma_tile, p_stg, st.prod_step),
                    ),
                )
            )

        # 3. Async TMA transaction completion -> flips full[stage]
        for stg in range(s_count):
            if st.tma_tile[stg] != -1:
                loaded = st.tma_tile[stg]
                flipped = st.full_phase[stg] ^ 1
                next_edges.append(
                    (
                        f"tma:arrive_tx_complete(stage={stg}, tile={loaded}) "
                        f"-> full[{stg}]={flipped}",
                        st._replace(
                            full_phase=_set_idx(st.full_phase, stg, flipped),
                            tma_tile=_set_idx(st.tma_tile, stg, -1),
                            stage_tile=_set_idx(st.stage_tile, stg, loaded),
                        ),
                    )
                )

        # 4. Consumer: mbarrier_wait(full[c_stage], cons_phase)
        if st.cons_step < n_tiles and st.cons_pc == 0:
            c_stg = st.cons_step % s_count
            if st.full_phase[c_stg] != st.cons_phase:
                next_edges.append(
                    (
                        f"cons:mbarrier_wait(full[{c_stg}], phase={st.cons_phase}) "
                        f"[tile={st.cons_step}]",
                        st._replace(cons_pc=1),
                    )
                )

        # 5. Consumer: wgmma_async(c_stage)
        if st.cons_step < n_tiles and st.cons_pc == 1:
            c_stg = st.cons_step % s_count
            act = f"cons:wgmma_async(stage={c_stg}, tile={st.cons_step})"
            if st.tma_tile[c_stg] != -1:
                _fail(
                    "RAW",
                    {
                        "stage": c_stg,
                        "consumer_tile": st.cons_step,
                        "active_tma_tile": st.tma_tile[c_stg],
                        "reason": (
                            f"RAW race on stage {c_stg}: consumer issued wgmma_async "
                            f"for tile {st.cons_step} while TMA write for tile "
                            f"{st.tma_tile[c_stg]} is in flight"
                        ),
                    },
                    st,
                    act,
                )
                break
            if st.stage_tile[c_stg] != st.cons_step:
                _fail(
                    "RAW",
                    {
                        "stage": c_stg,
                        "consumer_tile": st.cons_step,
                        "observed_stage_tile": st.stage_tile[c_stg],
                        "reason": (
                            f"RAW race on stage {c_stg}: consumer read tile "
                            f"{st.cons_step} but stage holds tile "
                            f"{st.stage_tile[c_stg]}"
                        ),
                    },
                    st,
                    act,
                )
                break
            next_edges.append(
                (
                    act,
                    st._replace(
                        cons_pc=2, inflight=(*st.inflight, (st.cons_step, c_stg))
                    ),
                )
            )

        # 6. Consumer: wgmma_wait_group(pending) (+ optional softmax overlap)
        if st.cons_step < n_tiles and st.cons_pc == 2:
            n_retire = max(0, len(st.inflight) - spec.pending)
            retired, remaining = st.inflight[:n_retire], st.inflight[n_retire:]
            new_sm = st.softmax_done + (len(retired) if spec.softmax_overlap else 0)
            sm_note = (
                f"+softmax_overlap(tiles={[t for (t, _) in retired]})"
                if (spec.softmax_overlap and retired)
                else ""
            )
            next_edges.append(
                (
                    f"cons:wgmma_wait_group({spec.pending}){sm_note} "
                    f"[inflight={len(remaining)}]",
                    st._replace(cons_pc=3, softmax_done=new_sm, inflight=remaining),
                )
            )

        # 7. Consumer: mbarrier_arrive(empty[...]) and advance
        if st.cons_step < n_tiles and st.cons_pc == 3:
            new_empty = list(st.empty_phase)
            if spec.release_policy == "current":
                rel_stg = st.cons_step % s_count
                new_empty[rel_stg] ^= 1
                new_released = st.released_count + 1
                act = (
                    f"cons:mbarrier_arrive(empty[{rel_stg}]) "
                    f"[policy=current, tile={st.cons_step}]"
                )
            else:
                new_released = (st.cons_step + 1) - len(st.inflight)
                rel_stages = []
                for tile_id in range(st.released_count, new_released):
                    rel_stg = tile_id % s_count
                    new_empty[rel_stg] ^= 1
                    rel_stages.append(rel_stg)
                act = (
                    f"cons:mbarrier_arrive(empty{rel_stages}) [policy=retired]"
                    if rel_stages
                    else (
                        f"cons:advance_no_release "
                        f"[tile={st.cons_step}, inflight={len(st.inflight)}]"
                    )
                )
            nxt_c = st.cons_step + 1
            nxt_c_phase = (
                st.cons_phase ^ 1
                if (spec.flip_phase_on_wrap and nxt_c % s_count == 0)
                else st.cons_phase
            )
            next_edges.append(
                (
                    act,
                    st._replace(
                        cons_step=nxt_c,
                        cons_phase=nxt_c_phase,
                        cons_pc=0,
                        released_count=new_released,
                        empty_phase=tuple(new_empty),
                    ),
                )
            )

        # 8. Consumer epilogue: drain remaining in-flight WGMMA groups and softmax
        if (
            st.cons_step == n_tiles
            and st.cons_pc == 0
            and (
                st.inflight
                or st.released_count < n_tiles
                or (spec.softmax_overlap and st.softmax_done < n_tiles)
            )
        ):
            new_empty = list(st.empty_phase)
            for tile_id in range(st.released_count, n_tiles):
                new_empty[tile_id % s_count] ^= 1
            next_edges.append(
                (
                    f"cons:epilogue_wait_group(0) [drained={len(st.inflight)}]",
                    st._replace(
                        released_count=n_tiles,
                        softmax_done=n_tiles
                        if spec.softmax_overlap
                        else st.softmax_done,
                        empty_phase=tuple(new_empty),
                        inflight=(),
                    ),
                )
            )

        if not next_edges:
            p_stg_opt = st.prod_step % s_count if st.prod_step < n_tiles else None
            c_stg_opt = st.cons_step % s_count if st.cons_step < n_tiles else None
            _fail(
                "DEADLOCK",
                {
                    "prod_step": st.prod_step,
                    "prod_phase": st.prod_phase,
                    "prod_waiting_stage": p_stg_opt,
                    "cons_step": st.cons_step,
                    "cons_phase": st.cons_phase,
                    "cons_waiting_stage": c_stg_opt,
                    "inflight_wgmma": list(st.inflight),
                    "full_phase": list(st.full_phase),
                    "empty_phase": list(st.empty_phase),
                    "reason": (
                        f"deadlock at prod_step={st.prod_step}/{n_tiles} "
                        f"(phase={st.prod_phase}, stage={p_stg_opt}), "
                        f"cons_step={st.cons_step}/{n_tiles} "
                        f"(phase={st.cons_phase}, stage={c_stg_opt}), "
                        f"inflight={len(st.inflight)}"
                    ),
                },
                st,
            )
            break

        for act, nxt in next_edges:
            transitions_explored += 1
            adj[st].append(nxt)
            if nxt not in parent:
                parent[nxt] = (st, act)
                adj[nxt] = []
                queue.append(nxt)

    # Backwards reachability check for livelock.
    if violation_kind is None:
        rev_adj: dict[_RingState, list[_RingState]] = {s: [] for s in adj}
        for src, dsts in adj.items():
            for dst in dsts:
                rev_adj[dst].append(src)
        can_terminate: set[_RingState] = set(terminal_states)
        rqueue: deque[_RingState] = deque(terminal_states)
        while rqueue:
            for pred in rev_adj[rqueue.popleft()]:
                if pred not in can_terminate:
                    can_terminate.add(pred)
                    rqueue.append(pred)
        if len(can_terminate) != len(adj):
            for st in parent:
                if st not in can_terminate:
                    _fail(
                        "LIVELOCK",
                        {
                            "prod_step": st.prod_step,
                            "cons_step": st.cons_step,
                            "reason": (
                                f"reachable state at prod_step={st.prod_step}, "
                                f"cons_step={st.cons_step} cannot reach "
                                "clean termination"
                            ),
                        },
                        st,
                    )
                    break

    race_free = violation_kind not in ("WAR", "RAW", "WAW")
    deadlock_free = violation_kind not in ("DEADLOCK", "LIVELOCK")
    phase_parity_valid = violation_kind != "PHASE_PARITY"
    safe = violation_kind is None

    fact = _make_fact(
        "tma-ring-safety",
        spec.name
        or (
            f"tma_ring_S{s_count}_P{spec.pending}"
            f"_pw{spec.producer_warps}_cw{spec.consumer_warps}"
        ),
        (
            f"S={s_count}:P={spec.pending}:N={n_tiles}:pin={spec.producer_init_phase}:"
            f"cin={spec.consumer_init_phase}:rel={spec.release_policy}:"
            f"sm={int(spec.softmax_overlap)}:flip={int(spec.flip_phase_on_wrap)}"
        ),
        (
            f"{s_count}-stage TMA/mbarrier/WGMMA ring (pending={spec.pending}, "
            f"producer_warps={spec.producer_warps}, "
            f"consumer_warps={spec.consumer_warps}, "
            f"softmax_overlap={spec.softmax_overlap}) is race-free, deadlock-free, "
            f"and phase-parity-exact over {n_tiles} tiles"
        ),
        safe,
        {
            "stages": s_count,
            "n_tiles": n_tiles,
            "producer_warps": spec.producer_warps,
            "consumer_warps": spec.consumer_warps,
            "pending": spec.pending,
            "softmax_overlap": spec.softmax_overlap,
            "producer_init_phase": spec.producer_init_phase,
            "consumer_init_phase": spec.consumer_init_phase,
            "release_policy": spec.release_policy,
            "flip_phase_on_wrap": spec.flip_phase_on_wrap,
            "states_explored": len(parent),
            "transitions_explored": transitions_explored,
            "race_free": race_free,
            "deadlock_free": deadlock_free,
            "phase_parity_valid": phase_parity_valid,
        },
        label=spec.name,
        refuted_extra=(
            {
                "violation_kind": violation_kind,
                "counterexample": list(counterexample) if counterexample else [],
                "witness": violation_detail,
                "reason": (
                    violation_detail.get("reason", str(violation_kind))
                    if violation_detail
                    else str(violation_kind)
                ),
            }
            if not safe
            else None
        ),
    )
    return RingProtocolProof(
        spec=spec,
        n_tiles=n_tiles,
        safe=safe,
        race_free=race_free,
        deadlock_free=deadlock_free,
        phase_parity_valid=phase_parity_valid,
        states_explored=len(parent),
        transitions_explored=transitions_explored,
        violation_kind=violation_kind,
        counterexample=counterexample,
        violation_detail=violation_detail,
        fact=fact,
    )


# }}}

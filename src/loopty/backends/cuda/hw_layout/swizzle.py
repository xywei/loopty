"""CuTe-style XOR shared-memory swizzle bijection and bank-conflict analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lanky.ledger import Fact

from .common import (
    _log2_exact,
    _make_fact,
    _validate_nonneg_int,
    _validate_pos_int,
)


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



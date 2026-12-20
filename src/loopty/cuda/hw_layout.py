"""Formal verification primitives for GPU hardware layouts and async TMA rings.

This module provides exact, pure-Python decision procedures (zero external
dependencies beyond :mod:`lanky.ledger`) for verifying low-level SOTA GPU
kernel invariants used in FlashAttention-2/3 and multi-warp FP64 ``dmma``
kernels:

1. **CuTe-style XOR shared-memory swizzles** (:class:`SwizzleSpec`,
   :func:`check_swizzle_bijection`, :func:`analyze_bank_conflicts`,
   :func:`recommend_swizzle`): proves bijectivity and self-inversion
   (involution) of ``swizzle(addr) = addr ^ (((addr >> shift) & mask) << base)``
   and computes exact worst-case shared-memory bank-conflict way counts across
   row loads, transposed column loads, and 16-byte ``ldmatrix.x4`` loads,
   emitting :class:`~lanky.ledger.Fact` records of kinds ``"swizzle-bijection"``
   and ``"bank-conflict-free"``.
2. **Warp and warpgroup MMA fragment partitions** (:class:`FragmentLayout`,
   :func:`verify_mma_fragment_partition`, :func:`lane_coords`,
   :func:`owner_of`): exact canonical PTX lane-to-coordinate mappings for
   ``mma_m16n8k16_f16``, ``dmma_m8n8k4_f64``, ``wgmma_m64n64k16_f16``, and
   ``wgmma_m64n128k16_f16``, exhaustive bijection proofs over ``[0, M) x [0, N)``
   and operand fragments, and multi-warp CTA tiling / register-count checks,
   emitting facts of kind ``"mma-fragment-partition"``.
3. **Warp-specialized async TMA / ``mbarrier`` circular ring protocols**
   (:class:`WarpGroupRingSpec`, :func:`verify_tma_ring_protocol`): exact
   bounded finite-state BFS exploration of ``S``-stage producer/consumer
   pipelines with asynchronous TMA transactions, ``mbarrier`` parity phases,
   in-flight ``wgmma.mma_async`` queues, ``wgmma.wait_group(pending)``, and
   optional online-softmax overlap. Proves freedom from WAR/RAW/WAW data races,
   freedom from deadlocks/livelocks, and exact phase-bit parity, or produces a
   minimal BFS counterexample trace, emitting facts of kind ``"tma-ring-safety"``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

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

#: Oracle name recorded on facts decided or refuted by this module.
DECIDED_BY = "hw-layout"


# {{{ integer validation helpers


def _validate_nonneg_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_pos_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _log2_exact(n: int, *, name: str) -> int:
    _validate_pos_int(n, name=name)
    if not _is_power_of_two(n):
        raise ValueError(f"{name} must be a positive power of two, got {n}")
    return n.bit_length() - 1


# }}}


# {{{ 1. CuTe-style XOR shared-memory swizzle verification


@dataclass(frozen=True)
class SwizzleSpec:
    """CuTe-style bit-XOR shared-memory swizzle specification.

    Represents the address permutation::

        swizzle(addr) = addr ^ (((addr >> shift) & ((1 << bits) - 1)) << base)

    where:

    - ``bits`` (:math:`B`) is the width of the XOR mask in bits.
    - ``base`` (:math:`M`) is the destination bit offset (e.g. ``4`` for 16-byte
      ``ldmatrix`` / Hopper ``WGMMA`` atoms, ``3`` for 8-byte FP64 atoms,
      ``2`` for 4-byte FP32 bank words).
    - ``shift`` is the absolute source bit offset from which the ``bits``-wide
      selector is extracted (for standard 128B/64B/32B CuTe swizzles with
      ``row_bytes <= 128``, ``shift == 7`` corresponds to CuTe's relative shift
      ``S = shift - base``).
    """

    bits: int
    base: int
    shift: int

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.bits, name="bits")
        _validate_nonneg_int(self.base, name="base")
        _validate_nonneg_int(self.shift, name="shift")

    @property
    def mask(self) -> int:
        """Bitmask ``(1 << bits) - 1`` applied after right-shifting by ``shift``."""
        return (1 << self.bits) - 1

    @property
    def is_identity(self) -> bool:
        """Whether this swizzle leaves every address unchanged (``bits == 0``)."""
        return self.bits == 0

    @property
    def is_self_inverse(self) -> bool:
        """Whether ``swizzle(swizzle(addr)) == addr`` for every non-negative ``addr``.

        Holds iff ``bits == 0`` or the source bitfield ``[shift, shift + bits)``
        and destination bitfield ``[base, base + bits)`` are disjoint
        (``abs(shift - base) >= bits``, in particular ``shift >= base + bits``).
        """
        return self.bits == 0 or abs(self.shift - self.base) >= self.bits

    def apply(self, addr: int) -> int:
        """Apply the XOR swizzle to a non-negative address ``addr``."""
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
    """Return a concrete ``x`` with ``swizzle(swizzle(x)) != x`` when non-involutive."""
    if spec.is_self_inverse:
        return None
    # If shift == base (bits > 0), x = 1 << base maps to 0 and swizzle(0) = 0 != x.
    if spec.shift == spec.base:
        x = 1 << spec.base
        if domain_size is None or x < domain_size:
            return x
        return None
    # Overlapping strictly triangular map: 0 < |shift - base| < bits.
    # For shift > base, choosing a bit in [shift, base + bits) flips a lower bit
    # that also lies in [shift, shift + bits), or choosing bit `shift + (shift - base)`
    # triggers a 2-step cascade.
    if spec.shift > spec.base:
        d = spec.shift - spec.base
        # Source bit `shift + d` flips dest bit `base + d = shift`, which is in
        # the source range, so applying swizzle twice leaves bit `base` flipped.
        x = 1 << (spec.shift + d)
    else:
        d = spec.base - spec.shift
        x = 1 << spec.shift
        if spec.apply(spec.apply(x)) == x:
            x = 1 << (spec.shift + d)
    if spec.apply(spec.apply(x)) != x and (domain_size is None or x < domain_size):
        return x
    # Fallback bounded search for finite domains.
    if domain_size is not None:
        limit = min(domain_size, 1 << (max(spec.base, spec.shift) + spec.bits + 1))
        for cand in range(limit):
            if spec.apply(spec.apply(cand)) != cand:
                return cand
    return None


def _check_finite_closure(spec: SwizzleSpec, domain_size: int) -> dict[str, Any] | None:
    """Return witness if ``spec([0, domain_size))`` escapes ``[0, domain_size)``.

    Assumes ``spec`` is globally injective on non-negative integers.
    """
    if spec.bits == 0 or domain_size <= (1 << spec.shift):
        return None

    block = 1 << (spec.base + spec.bits)
    rem = domain_size % block
    if rem == 0:
        return None

    base_q = domain_size - rem

    if spec.shift >= spec.base + spec.bits:
        # Source bits are constant across the entire tail [base_q, domain_size).
        delta = ((base_q >> spec.shift) & spec.mask) << spec.base
        if delta == 0:
            return None
        period = 1 << delta.bit_length()
        if rem % period == 0:
            return None
        # Construct exact O(1) witness r in [0, rem) with (r ^ delta) >= rem.
        if (rem ^ delta) < rem:
            r = rem ^ delta
        else:
            r = (rem // period) * period
        x = base_q + r
        y = spec.apply(x)
        return {
            "kind": "out_of_domain",
            "x": x,
            "swizzled": y,
            "domain_size": domain_size,
        }

    # General overlapping injective case: scan the tail [base_q, domain_size).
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
    """Prove or refute that ``spec`` is a bijection (and check self-inversion).

    For ``domain_size is None``, checks global bijectivity on :math:`\\mathbb{N}`
    (and on every power-of-two domain ``[0, 2**k)`` with ``k >= base + bits``).
    For a concrete ``domain_size = N``, proves exact bijectivity on ``[0, N)``.

    Mathematical criterion:

    - When ``bits == 0``: identity map, always a bijection and involution.
    - When ``bits > 0`` and ``shift != base``: the map is a unit triangular
      :math:`\\mathbb{F}_2`-linear automorphism, hence globally bijective on
      :math:`\\mathbb{N}`. It is an involution (self-inverse) iff
      ``abs(shift - base) >= bits`` (in particular ``shift >= base + bits``).
      On a finite domain ``[0, N)``, it is a bijection iff it maps ``[0, N)``
      into ``[0, N)`` (automatic whenever ``N % (1 << (base + bits)) == 0``).
    - When ``bits > 0`` and ``shift == base``: XORs the bitfield with itself,
      zeroing bits ``[base, base + bits)``, which collides ``0`` and
      ``1 << base`` whenever ``domain_size is None`` or ``domain_size > (1 << base)``.

    Emits a :class:`~lanky.ledger.Fact` of kind ``"swizzle-bijection"``.
    """
    if not isinstance(spec, SwizzleSpec):
        raise TypeError(f"spec must be a SwizzleSpec, got {type(spec).__name__}")
    if domain_size is not None:
        _validate_pos_int(domain_size, name="domain_size")

    owner = name or spec.label
    dom_str = "N" if domain_size is None else f"[0, {domain_size})"
    detail = f"B={spec.bits}:M={spec.base}:S={spec.shift}:dom={domain_size}"
    fid = fact_id("swizzle-bijection", owner, detail=detail)
    statement = f"{spec.label} is a bijection on {dom_str}"

    witness: dict[str, Any] | None = None
    is_bijection: bool
    is_involution: bool
    proof_method: str

    if spec.bits == 0:
        is_bijection = True
        is_involution = True
        proof_method = "identity"
    elif spec.shift == spec.base:
        if domain_size is not None and domain_size <= (1 << spec.base):
            # On [0, N) with N <= 2**base, source bits are always 0 -> identity.
            is_bijection = True
            is_involution = True
            proof_method = "degenerate-identity-on-domain"
        else:
            x0 = 0
            x1 = 1 << spec.base
            is_bijection = False
            is_involution = False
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
    else:
        # Globally bijective unit-triangular F_2-linear map.
        if domain_size is None:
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
                is_bijection = False
                is_involution = False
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
                non_inv = _find_non_involution_witness(spec, domain_size)
                is_involution = non_inv is None
                proof_method = (
                    "disjoint-bitfield-involution"
                    if spec.is_self_inverse
                    else "finite-domain-bijection"
                )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
        "bits": spec.bits,
        "base": spec.base,
        "shift": spec.shift,
        "domain_size": domain_size,
        "is_bijection": is_bijection,
        "is_involution": is_involution,
        "proof_method": proof_method,
    }
    if name:
        provenance["label"] = name

    if is_bijection:
        status = Status.DECIDED
    else:
        status = Status.REFUTED
        provenance["witness"] = witness
        provenance["counterexample"] = witness
        provenance["reason"] = witness["reason"] if witness else "not a bijection"

    fact = Fact(
        id=fid,
        kind="swizzle-bijection",
        statement=statement,
        term=None,
        status=status,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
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
    """Evaluate exact bank-conflict way count for a single shared-memory wave.

    ``lane_words`` contains ``(lane_id, raw_byte_addr, (word_addr, ...))`` for
    every active lane in the wave. Two lanes accessing the **same** 4-byte word
    in a bank broadcast without conflict; accessing **distinct** words in the
    same bank creates a bank conflict whose way count equals the number of
    distinct words accessed in that bank.
    """
    # Map bank -> {word_addr: (first_lane, first_raw_addr)}
    bank_words: dict[int, dict[int, tuple[int, int]]] = {}
    for lane_id, raw_addr, words in lane_words:
        for word in words:
            bank = word % n_banks
            seen = bank_words.setdefault(bank, {})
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
    """Compute exact worst-case shared-memory bank-conflict ways for a 2D tile.

    Models a row-major shared-memory tile of shape ``(rows, cols)`` with
    ``elem_bytes`` per element and byte address
    ``addr(r, c) = (r * cols + c) * elem_bytes`` mapped through ``spec``.

    Supported ``access_pattern`` values:

    - ``"row"``: contiguous row loads across every row ``r`` and warp wave.
    - ``"col"``: transposed column loads across every column ``c`` and warp wave.
    - ``"ldmatrix_x4"``: 16-byte (128-bit) per-lane row-chunk loads across 8-lane
      128-byte wave phases (matching ``ldmatrix.sync.aligned.m8n8.x4`` and
      Hopper ``WGMMA`` core matrices).

    Emits a :class:`~lanky.ledger.Fact` of kind ``"bank-conflict-free"`` with
    status ``Status.DECIDED`` when ``max_ways == 1`` and ``Status.REFUTED``
    (carrying the exact ``(lane_a, lane_b, bank)`` witness) when ``max_ways > 1``.
    """
    if not isinstance(spec, SwizzleSpec):
        raise TypeError(f"spec must be a SwizzleSpec, got {type(spec).__name__}")
    _validate_pos_int(rows, name="rows")
    _validate_pos_int(cols, name="cols")
    _validate_pos_int(elem_bytes, name="elem_bytes")
    _validate_pos_int(n_banks, name="n_banks")
    _validate_pos_int(bank_bytes, name="bank_bytes")
    _validate_pos_int(warp_size, name="warp_size")
    if access_pattern not in ("row", "col", "ldmatrix_x4"):
        raise ValueError(
            f"access_pattern must be 'row', 'col', or 'ldmatrix_x4', "
            f"got {access_pattern!r}"
        )

    bank_period = n_banks * bank_bytes
    row_bytes = cols * elem_bytes

    max_ways = 1
    best_witness: tuple[int, int, int] | None = None
    best_detail: dict[str, Any] | None = None
    tx_count = 0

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

    def _update(
        wave_ways: int,
        wave_witness: tuple[int, int, int] | None,
        wave_detail: dict[str, Any] | None,
    ) -> None:
        nonlocal max_ways, best_witness, best_detail
        if wave_ways > max_ways:
            max_ways = wave_ways
            best_witness = wave_witness
            best_detail = wave_detail

    if access_pattern == "row":
        lanes_per_wave = max(1, min(warp_size, bank_period // elem_bytes))
        for r in range(rows):
            for c0 in range(0, cols, lanes_per_wave):
                count = min(lanes_per_wave, cols - c0)
                lane_words: list[tuple[int, int, tuple[int, ...]]] = []
                for lane in range(count):
                    raw = (r * cols + (c0 + lane)) * elem_bytes
                    lane_words.append((lane, raw, _words_for_span(raw, elem_bytes)))
                tx_count += 1
                w_ways, w_wit, w_det = _record_wave_conflicts(
                    lane_words,
                    n_banks=n_banks,
                    tx_meta={"pattern": "row", "row": r, "col_start": c0},
                )
                _update(w_ways, w_wit, w_det)

    elif access_pattern == "col":
        lanes_per_wave = max(1, min(warp_size, bank_period // elem_bytes))
        for c in range(cols):
            for r0 in range(0, rows, lanes_per_wave):
                count = min(lanes_per_wave, rows - r0)
                lane_words = []
                for lane in range(count):
                    raw = ((r0 + lane) * cols + c) * elem_bytes
                    lane_words.append((lane, raw, _words_for_span(raw, elem_bytes)))
                tx_count += 1
                w_ways, w_wit, w_det = _record_wave_conflicts(
                    lane_words,
                    n_banks=n_banks,
                    tx_meta={"pattern": "col", "row_start": r0, "col": c},
                )
                _update(w_ways, w_wit, w_det)

    else:  # access_pattern == "ldmatrix_x4"
        vec_bytes = 16
        if row_bytes < vec_bytes or row_bytes % vec_bytes != 0:
            raise ValueError(
                f"ldmatrix_x4 requires row_bytes = cols * elem_bytes ({row_bytes}) "
                f"to be a positive multiple of {vec_bytes}"
            )
        if vec_bytes % bank_bytes != 0:
            raise ValueError(
                f"ldmatrix_x4 requires 16 % bank_bytes == 0, "
                f"got bank_bytes={bank_bytes}"
            )
        lanes_per_wave = max(1, min(8, bank_period // vec_bytes))
        n_chunks = row_bytes // vec_bytes
        for chunk in range(n_chunks):
            for r0 in range(0, rows, lanes_per_wave):
                count = min(lanes_per_wave, rows - r0)
                lane_words = []
                for lane in range(count):
                    raw = (r0 + lane) * row_bytes + chunk * vec_bytes
                    lane_words.append((lane, raw, _words_for_span(raw, vec_bytes)))
                tx_count += 1
                w_ways, w_wit, w_det = _record_wave_conflicts(
                    lane_words,
                    n_banks=n_banks,
                    tx_meta={
                        "pattern": "ldmatrix_x4",
                        "row_start": r0,
                        "chunk_16b": chunk,
                    },
                )
                _update(w_ways, w_wit, w_det)

    conflict_free = max_ways == 1
    owner = name or f"{spec.label}:{access_pattern}"
    detail = (
        f"B={spec.bits}:M={spec.base}:S={spec.shift}:"
        f"{rows}x{cols}x{elem_bytes}B:{access_pattern}"
    )
    fid = fact_id("bank-conflict-free", owner, detail=detail)
    statement = (
        f"{spec.label} is bank-conflict-free for {rows}x{cols} "
        f"({elem_bytes}B) {access_pattern} access ({n_banks}x{bank_bytes}B banks)"
    )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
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
        "transactions_checked": tx_count,
    }
    if name:
        provenance["label"] = name

    if conflict_free:
        status = Status.DECIDED
    else:
        status = Status.REFUTED
        assert best_witness is not None and best_detail is not None
        lane_a, lane_b, bank = best_witness
        reason = (
            f"{max_ways}-way bank conflict on bank {bank} between lanes "
            f"{lane_a} and {lane_b} under {access_pattern} access"
        )
        provenance.update(
            {
                "witness": best_witness,
                "counterexample": best_detail,
                "reason": reason,
            }
        )

    fact = Fact(
        id=fid,
        kind="bank-conflict-free",
        statement=statement,
        term=None,
        status=status,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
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
        transactions_checked=tx_count,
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
    """Compute the canonical conflict-free :class:`SwizzleSpec` for a row-major tile.

    Canonical defaults:

    - For 8-bit / 16-bit elements (``elem_bytes <= 2``, e.g. FP8/FP16/BF16),
      uses a 16-byte vector atom (``base = 4``) matching CuTe / ``ldmatrix`` /
      Hopper ``WGMMA`` 32B, 64B, and 128B swizzles:
      - ``cols=16, elem_bytes=2`` (32B row)  -> ``SwizzleSpec(bits=1, base=4, shift=7)``
      - ``cols=32, elem_bytes=2`` (64B row)  -> ``SwizzleSpec(bits=2, base=4, shift=7)``
      - ``cols=64, elem_bytes=2`` (128B row) -> ``SwizzleSpec(bits=3, base=4, shift=7)``
      - ``cols=128, elem_bytes=2`` (256B row) -> ``SwizzleSpec(3, 4, 8)``
    - For FP32 (``elem_bytes == 4``), uses ``base = 2`` (4-byte bank word) so
      32-lane row and transposed column loads are both 1-way conflict-free.
    - For FP64 (``elem_bytes == 8``), uses ``base = 3`` (8-byte FP64 atom) so
      16-lane-per-phase FP64 row and transposed column loads are both 1-way
      conflict-free:
      - ``cols=16, elem_bytes=8`` (128B row) -> ``SwizzleSpec(bits=4, base=3, shift=7)``
      - ``cols=32, elem_bytes=8`` (256B row) -> ``SwizzleSpec(bits=4, base=3, shift=8)``
      - ``cols=64, elem_bytes=8`` (512B row) -> ``SwizzleSpec(bits=4, base=3, shift=9)``

    Pass ``vector_bytes`` explicitly to override the atom granularity (e.g.
    ``vector_bytes=4`` for scalar FP16 column loads or ``vector_bytes=16`` for
    ``float4`` FP32 loads).
    """
    _validate_pos_int(cols, name="cols")
    _validate_pos_int(elem_bytes, name="elem_bytes")
    _validate_pos_int(n_banks, name="n_banks")
    _validate_pos_int(bank_bytes, name="bank_bytes")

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
    effective_span_log2 = min(row_log2, period_log2)
    bits = max(0, effective_span_log2 - base)
    shift = max(period_log2, row_log2)
    return SwizzleSpec(bits=bits, base=base, shift=shift)


# }}}


# {{{ 2. Warp & warpgroup MMA fragment-layout partition verification


@dataclass(frozen=True)
class FragmentLayout:
    """Exact warp or warpgroup MMA register-fragment coordinate partition.

    Attributes:
        name: Canonical layout identifier (e.g. ``"mma_m16n8k16_f16"``).
        instruction: Exact PTX MMA / WGMMA instruction mnemonic.
        m: Tile M dimension.
        n: Tile N dimension.
        k: Tile K dimension.
        n_lanes: Participating lane count (``32`` for warp MMA, ``128`` for
            Hopper 4-warp WGMMA).
        n_warps: Participating warp count (``1`` for warp MMA, ``4`` for WGMMA).
        regs_per_lane: Number of accumulator elements owned per lane.
        d_coords: ``d_coords[lane][reg] == (row, col)`` for accumulator ``D``.
        a_coords: Optional ``a_coords[lane][elem] == (m_idx, k_idx)`` for
            register operand ``A``.
        b_coords: Optional ``b_coords[lane][elem] == (k_idx, n_idx)`` for
            register operand ``B`` (``None`` for Hopper WGMMA where ``B`` is
            read from shared memory).
        dtype_in: Input operand type string (e.g. ``"f16"``, ``"f64"``).
        dtype_acc: Accumulator type string (e.g. ``"f32"``, ``"f64"``).
        reg_bits: Bit width of one accumulator element (``32`` for FP32,
            ``64`` for FP64).
    """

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
        _validate_pos_int(self.m, name="m")
        _validate_pos_int(self.n, name="n")
        _validate_pos_int(self.k, name="k")
        _validate_pos_int(self.n_lanes, name="n_lanes")
        _validate_pos_int(self.n_warps, name="n_warps")
        _validate_pos_int(self.regs_per_lane, name="regs_per_lane")
        _validate_pos_int(self.reg_bits, name="reg_bits")


def _build_mma_m16n8k16_f16() -> FragmentLayout:
    """PTX ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` (32 lanes)."""
    d_coords: list[tuple[tuple[int, int], ...]] = []
    a_coords: list[tuple[tuple[int, int], ...]] = []
    b_coords: list[tuple[tuple[int, int], ...]] = []
    for lane in range(32):
        group_id = lane >> 2
        tid = lane & 3
        d_coords.append(
            (
                (group_id, 2 * tid),
                (group_id, 2 * tid + 1),
                (group_id + 8, 2 * tid),
                (group_id + 8, 2 * tid + 1),
            )
        )
        # 4 x f16x2 registers = 8 FP16 elements per lane
        a_coords.append(
            (
                (group_id, 2 * tid),
                (group_id, 2 * tid + 1),
                (group_id + 8, 2 * tid),
                (group_id + 8, 2 * tid + 1),
                (group_id, 2 * tid + 8),
                (group_id, 2 * tid + 9),
                (group_id + 8, 2 * tid + 8),
                (group_id + 8, 2 * tid + 9),
            )
        )
        # 2 x f16x2 registers = 4 FP16 elements per lane (k, n)
        b_coords.append(
            (
                (2 * tid, group_id),
                (2 * tid + 1, group_id),
                (2 * tid + 8, group_id),
                (2 * tid + 9, group_id),
            )
        )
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
        dtype_in="f16",
        dtype_acc="f32",
        reg_bits=32,
    )


def _build_dmma_m8n8k4_f64() -> FragmentLayout:
    """PTX ``mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64`` (32 lanes)."""
    d_coords: list[tuple[tuple[int, int], ...]] = []
    a_coords: list[tuple[tuple[int, int], ...]] = []
    b_coords: list[tuple[tuple[int, int], ...]] = []
    for lane in range(32):
        group_id = lane >> 2
        tid = lane & 3
        d_coords.append(
            (
                (group_id, 2 * tid),
                (group_id, 2 * tid + 1),
            )
        )
        a_coords.append(((group_id, tid),))
        b_coords.append(((tid, group_id),))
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
    """Hopper PTX ``wgmma.mma_async.sync.aligned.m64n{N}k16.f32.f16.f16`` (128L)."""
    if n <= 0 or n % 8 != 0:
        raise ValueError(f"WGMMA N must be a positive multiple of 8, got {n}")
    n_groups = n // 8
    d_coords: list[tuple[tuple[int, int], ...]] = []
    a_coords: list[tuple[tuple[int, int], ...]] = []
    for lane in range(128):
        warp_id = lane >> 5
        lane_in_warp = lane & 31
        group_id = lane_in_warp >> 2
        tid = lane_in_warp & 3
        row_base = warp_id * 16

        lane_d: list[tuple[int, int]] = []
        for g in range(n_groups):
            col_base = g * 8
            lane_d.extend(
                (
                    (row_base + group_id, col_base + 2 * tid),
                    (row_base + group_id, col_base + 2 * tid + 1),
                    (row_base + group_id + 8, col_base + 2 * tid),
                    (row_base + group_id + 8, col_base + 2 * tid + 1),
                )
            )
        d_coords.append(tuple(lane_d))

        # RS-mode A fragment: each warp holds its 16x16 horizontal slice.
        a_coords.append(
            (
                (row_base + group_id, 2 * tid),
                (row_base + group_id, 2 * tid + 1),
                (row_base + group_id + 8, 2 * tid),
                (row_base + group_id + 8, 2 * tid + 1),
                (row_base + group_id, 2 * tid + 8),
                (row_base + group_id, 2 * tid + 9),
                (row_base + group_id + 8, 2 * tid + 8),
                (row_base + group_id + 8, 2 * tid + 9),
            )
        )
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
        dtype_in="f16",
        dtype_acc="f32",
        reg_bits=32,
    )


#: Canonical 32-lane Ampere/Hopper FP16->FP32 ``mma.m16n8k16`` fragment layout.
mma_m16n8k16_f16: FragmentLayout = _build_mma_m16n8k16_f16()
MMA_M16N8K16_F16: FragmentLayout = mma_m16n8k16_f16

#: Canonical 32-lane Ampere/Hopper FP64 ``mma.m8n8k4`` fragment layout.
dmma_m8n8k4_f64: FragmentLayout = _build_dmma_m8n8k4_f64()
DMMA_M8N8K4_F64: FragmentLayout = dmma_m8n8k4_f64

#: Canonical 128-lane Hopper 4-warp ``wgmma.m64n64k16`` fragment layout.
wgmma_m64n64k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(64)
WGMMA_M64N64K16_F16: FragmentLayout = wgmma_m64n64k16_f16

#: Canonical 128-lane Hopper 4-warp ``wgmma.m64n128k16`` fragment layout.
wgmma_m64n128k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(128)
WGMMA_M64N128K16_F16: FragmentLayout = wgmma_m64n128k16_f16

#: Lookup map of all built-in MMA/WGMMA fragment layouts by canonical name.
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
    layout: FragmentLayout,
    operand: str,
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
    layout: FragmentLayout,
    lane_id: int,
    *,
    operand: str = "D",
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
    layout: FragmentLayout,
    row: int,
    col: int,
    *,
    operand: str = "D",
) -> tuple[int, int]:
    """Return the unique ``(lane_id, reg_idx)`` owning ``(row, col)`` in ``layout``."""
    table, dim0, dim1 = _operand_table(layout, operand)
    if not (0 <= row < dim0 and 0 <= col < dim1):
        raise IndexError(
            f"coordinate ({row}, {col}) out of bounds for "
            f"{layout.name}.{operand.upper()} "
            f"of shape ({dim0}, {dim1})"
        )
    matches: list[tuple[int, int]] = []
    for lane_id, regs in enumerate(table):
        for reg_idx, coord in enumerate(regs):
            if coord == (row, col):
                matches.append((lane_id, reg_idx))
    if not matches:
        raise ValueError(
            f"coordinate ({row}, {col}) is not owned by any lane in "
            f"{layout.name}.{operand.upper()}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"coordinate ({row}, {col}) has duplicate owners {matches} in "
            f"{layout.name}.{operand.upper()}"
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
    list[dict[str, Any]],
    list[tuple[int, int]],
    list[dict[str, Any]],
    list[str],
]:
    """Check that ``table`` bijectively partitions ``[0, dim0) x [0, dim1)``."""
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
        for reg_idx, coord in enumerate(regs):
            r, c = coord
            if not (0 <= r < dim0 and 0 <= c < dim1):
                out_of_bounds.append(
                    {
                        "lane": lane_id,
                        "reg": reg_idx,
                        "coord": (r, c),
                        "shape": (dim0, dim1),
                    }
                )
                continue
            prev = owners.get((r, c))
            if prev is not None:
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
    """Exhaustively prove or refute MMA/WGMMA fragment partition bijectivity.

    Verifies:

    1. Every ``(m, n)`` cell in ``[0, M) x [0, N)`` is owned by **exact 1**
       ``(lane, reg)`` pair in ``layout.d_coords`` (0 duplicates, 0 uncovered
       cells, all coordinates in-bounds, exact lane and register counts).
    2. When ``check_operands=True``, performs the same exact bijection proof on
       ``layout.a_coords`` (``[0, M) x [0, K)``) and ``layout.b_coords``
       (``[0, K) x [0, N)``) whenever present.
    3. When any CTA tiling parameter (``cta_m``, ``cta_n``, ``cta_k``,
       ``n_warps``) is supplied, verifies clean divisibility by
       ``(layout.m, layout.n, layout.k, layout.n_warps)``, uniform MMA tile
       distribution across warp/warpgroup units, and computes exact per-thread
       accumulator element and 32-bit register counts.

    Emits a :class:`~lanky.ledger.Fact` of kind ``"mma-fragment-partition"``.
    """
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
        if layout.a_coords is not None:
            a_dups, a_miss, a_oob, a_errs = _verify_grid_bijection(
                layout.a_coords,
                expected_lanes=layout.n_lanes,
                dim0=layout.m,
                dim1=layout.k,
            )
            if a_dups or a_miss or a_oob or a_errs:
                operand_errors["A"] = {
                    "duplicates": a_dups,
                    "missing_cells": a_miss,
                    "out_of_bounds": a_oob,
                    "shape_errors": a_errs,
                }
        if layout.b_coords is not None:
            b_dups, b_miss, b_oob, b_errs = _verify_grid_bijection(
                layout.b_coords,
                expected_lanes=layout.n_lanes,
                dim0=layout.k,
                dim1=layout.n,
            )
            if b_dups or b_miss or b_oob or b_errs:
                operand_errors["B"] = {
                    "duplicates": b_dups,
                    "missing_cells": b_miss,
                    "out_of_bounds": b_oob,
                    "shape_errors": b_errs,
                }

    # Optional multi-warp CTA tiling check.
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

        if eff_m % layout.m != 0:
            cta_errors.append(f"cta_m={eff_m} is not divisible by layout.m={layout.m}")
        if eff_n % layout.n != 0:
            cta_errors.append(f"cta_n={eff_n} is not divisible by layout.n={layout.n}")
        if eff_k % layout.k != 0:
            cta_errors.append(f"cta_k={eff_k} is not divisible by layout.k={layout.k}")
        if eff_w % layout.n_warps != 0:
            cta_errors.append(
                f"n_warps={eff_w} is not divisible by layout.n_warps={layout.n_warps}"
            )

        if not cta_errors:
            m_tiles = eff_m // layout.m
            n_tiles_mn = eff_n // layout.n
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
    all_operands_ok = not operand_errors
    is_bijection = d_bijection and all_operands_ok
    overall_ok = is_bijection and (cta_tiling_valid is not False)

    owner = name or layout.name
    detail = f"{layout.name}:{layout.m}x{layout.n}x{layout.k}"
    if cta_tiling_valid is not None:
        detail += f":cta={cta_m}x{cta_n}x{cta_k}:w={n_warps}"
    fid = fact_id("mma-fragment-partition", owner, detail=detail)
    statement = (
        f"{layout.name} ({layout.instruction}) bijectively partitions "
        f"[0, {layout.m}) x [0, {layout.n}) across {layout.n_lanes} lanes "
        f"({acc_elems_per_thread} acc elems / "
        f"{acc_regs_32b_per_thread} 32b regs per thread)"
    )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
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
    }
    if name:
        provenance["label"] = name

    if overall_ok:
        status = Status.DECIDED
    else:
        status = Status.REFUTED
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
        if cta_errors:
            reasons.extend(cta_errors)
        witness = {
            "duplicates": d_dups,
            "missing_cells": d_missing,
            "out_of_bounds": d_oob,
            "operand_errors": operand_errors,
            "cta_errors": cta_errors,
        }
        provenance.update(
            {
                "witness": witness,
                "counterexample": witness,
                "reason": "; ".join(reasons),
            }
        )

    fact = Fact(
        id=fid,
        kind="mma-fragment-partition",
        statement=statement,
        term=None,
        status=status,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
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
    """Specification of an ``S``-stage Hopper TMA + ``mbarrier`` + WGMMA ring pipeline.

    Attributes:
        stages: Number of circular shared-memory pipeline stages ``S`` (``>= 1``;
            typically ``S >= 2`` for asynchronous overlap).
        producer_warps: Number of producer warps issuing ``tma_load`` and
            ``mbarrier_arrive_tx``.
        consumer_warps: Number of consumer warps (typically 4 or 8 for 1 or 2
            Hopper warpgroups) issuing ``wgmma_async`` and ``mbarrier_arrive``.
        pending: In-flight WGMMA depth ``N`` passed to
            ``wgmma.wait_group.sync.aligned N`` (``>= 0``).
        n_tiles: Number of tiles to stream in the bounded exploration. Defaults
            to ``max(2 * stages + 2, 4)`` so at least two complete ring
            wrap-arounds and both parity phases are verified.
        softmax_overlap: Whether consumer warps overlap online softmax /
            rescaling of the previously retired tile with the current tile's
            in-flight WGMMA (FlashAttention-3 ping-pong / overlap schedule).
        producer_init_phase: Initial parity phase for producer's
            ``mbarrier_wait(empty[stage], phase)`` (``1`` = pre-signaled so
            producer fills stages ``0..S-1`` without deadlock; ``0`` triggers
            the classic missing-init deadlock bug).
        consumer_init_phase: Initial parity phase for consumer's
            ``mbarrier_wait(full[stage], phase)`` (``0`` = wait for producer's
            first flip ``0 -> 1``; ``1`` triggers a RAW race on uninitialized
            shared memory).
        release_policy: Which stage the consumer releases on
            ``mbarrier_arrive(empty[...])`` after ``wgmma_wait_group(pending)``:
            ``"retired"`` releases only stages whose WGMMA has actually retired
            (FIFO order), whereas ``"current"`` naively releases the current
            stage immediately (exposing a WAR race whenever ``pending >= 1``).
        flip_phase_on_wrap: Whether producer and consumer invert their phase
            parity bit every ``S`` iterations (``False`` models a forgotten
            phase-bit toggle bug).
        name: Optional label used as the emitted fact's owner.
    """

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
                f"release_policy must be 'retired' or 'current', "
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


# State tuple layout for exact BFS exploration:
# (
#     prod_step: int,
#     prod_phase: int,
#     prod_ready: bool,
#     cons_step: int,
#     cons_phase: int,
#     cons_pc: int,        # 0=wait_full, 1=issue_wgmma, 2=wait_group, 3=release
#     released_count: int,
#     softmax_done: int,
#     full_phase: tuple[int, ...],          # length S
#     empty_phase: tuple[int, ...],         # length S
#     tma_tile: tuple[int, ...],   # length S; -1 = idle, >=0 = in TMA flight
#     stage_tile: tuple[int, ...], # length S; -1 = uninit, >=0 = valid tile id
#     inflight_wgmma: tuple[tuple[int, int], ...],  # FIFO of (tile_id, stage)
# )
_RingState = tuple[
    int,
    int,
    bool,
    int,
    int,
    int,
    int,
    int,
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, int], ...],
]


def _reconstruct_trace(
    parent: dict[_RingState, tuple[_RingState | None, str | None]],
    state: _RingState,
    final_action: str | None = None,
) -> tuple[str, ...]:
    steps: list[str] = []
    if final_action is not None:
        steps.append(final_action)
    cur: _RingState | None = state
    while cur is not None:
        prev, action = parent[cur]
        if action is not None:
            steps.append(action)
        cur = prev
    steps.reverse()
    return tuple(steps)


def verify_tma_ring_protocol(
    spec: WarpGroupRingSpec,
    *,
    max_states: int = 200_000,
) -> RingProtocolProof:
    """Verify an async Hopper TMA / ``mbarrier`` / WGMMA circular ring via exact BFS.

    Explores all reachable producer/TMA/consumer/WGMMA interleavings over
    ``n_tiles`` tiles (default ``max(2 * spec.stages + 2, 4)``) and proves:

    1. **Zero WAR / RAW / WAW races**: producer never writes ``stage`` while any
       in-flight WGMMA still reads ``stage`` or while an unconsumed tile still
       resides in ``stage``; consumer never issues ``wgmma_async(stage)`` while
       a TMA write to ``stage`` is in flight or before ``stage`` holds the
       expected tile.
    2. **Zero deadlocks or livelocks**: no non-terminal reachable state has zero
       enabled transitions, and every reachable state can reach clean
       termination with all TMA transactions and WGMMA groups drained.
    3. **Exact phase-bit parity**: ``prod_phase`` and ``cons_phase`` flip
       cleanly every ``S`` iterations and terminal barrier parities match the
       exact number of tiles processed per stage.

    On any violation, returns a minimal-length BFS counterexample trace and
    emits ``Status.REFUTED``; otherwise emits ``Status.DECIDED`` of kind
    ``"tma-ring-safety"``.
    """
    if not isinstance(spec, WarpGroupRingSpec):
        raise TypeError(f"spec must be a WarpGroupRingSpec, got {type(spec).__name__}")
    _validate_pos_int(max_states, name="max_states")

    s_count = spec.stages
    n_tiles = spec.n_tiles if spec.n_tiles is not None else max(2 * s_count + 2, 4)

    init_state: _RingState = (
        0,
        spec.producer_init_phase,
        False,
        0,
        spec.consumer_init_phase,
        0,
        0,
        0,
        (0,) * s_count,
        (0,) * s_count,
        (-1,) * s_count,
        (-1,) * s_count,
        (),
    )

    def _is_terminal(st: _RingState) -> bool:
        (
            prod_step,
            _prod_phase,
            _prod_ready,
            cons_step,
            _cons_phase,
            cons_pc,
            released_count,
            softmax_done,
            _full_phase,
            _empty_phase,
            tma_tile,
            _stage_tile,
            inflight,
        ) = st
        softmax_ok = (not spec.softmax_overlap) or (softmax_done == n_tiles)
        return (
            prod_step == n_tiles
            and cons_step == n_tiles
            and cons_pc == 0
            and released_count == n_tiles
            and softmax_ok
            and all(t == -1 for t in tma_tile)
            and len(inflight) == 0
        )

    def _check_phase_parity(st: _RingState) -> dict[str, Any] | None:
        (
            prod_step,
            prod_phase,
            _prod_ready,
            cons_step,
            cons_phase,
            _cons_pc,
            _released,
            _sm,
            full_phase,
            empty_phase,
            _tma_tile,
            _stage_tile,
            _inflight,
        ) = st
        expected_prod_phase = spec.producer_init_phase ^ ((prod_step // s_count) & 1)
        expected_cons_phase = spec.consumer_init_phase ^ ((cons_step // s_count) & 1)
        if prod_phase != expected_prod_phase:
            return {
                "role": "producer",
                "step": prod_step,
                "actual_phase": prod_phase,
                "expected_phase": expected_prod_phase,
            }
        if cons_phase != expected_cons_phase:
            return {
                "role": "consumer",
                "step": cons_step,
                "actual_phase": cons_phase,
                "expected_phase": expected_cons_phase,
            }
        if _is_terminal(st):
            for idx in range(s_count):
                tiles_on_stage = (
                    (n_tiles - 1 - idx) // s_count + 1 if idx < n_tiles else 0
                )
                expected_bar = tiles_on_stage & 1
                if full_phase[idx] != expected_bar or empty_phase[idx] != expected_bar:
                    return {
                        "role": "terminal_barrier",
                        "stage": idx,
                        "full_phase": full_phase[idx],
                        "empty_phase": empty_phase[idx],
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

    while queue:
        st = queue.popleft()
        if len(parent) > max_states:
            raise RuntimeError(
                f"state-space limit max_states={max_states} exceeded for "
                f"stages={s_count}, n_tiles={n_tiles}, pending={spec.pending}"
            )

        parity_err = _check_phase_parity(st)
        if parity_err is not None:
            violation_kind = "PHASE_PARITY"
            violation_detail = parity_err
            counterexample = _reconstruct_trace(parent, st)
            break

        if _is_terminal(st):
            terminal_states.append(st)
            continue

        (
            prod_step,
            prod_phase,
            prod_ready,
            cons_step,
            cons_phase,
            cons_pc,
            released_count,
            softmax_done,
            full_phase,
            empty_phase,
            tma_tile,
            stage_tile,
            inflight,
        ) = st

        next_edges: list[tuple[str, _RingState]] = []

        # 1. Producer: mbarrier_wait(empty[prod_stage], prod_phase)
        if prod_step < n_tiles and not prod_ready:
            p_stage = prod_step % s_count
            if empty_phase[p_stage] != prod_phase:
                action = (
                    f"prod:mbarrier_wait(empty[{p_stage}], phase={prod_phase}) "
                    f"[tile={prod_step}]"
                )
                nxt: _RingState = (
                    prod_step,
                    prod_phase,
                    True,
                    cons_step,
                    cons_phase,
                    cons_pc,
                    released_count,
                    softmax_done,
                    full_phase,
                    empty_phase,
                    tma_tile,
                    stage_tile,
                    inflight,
                )
                next_edges.append((action, nxt))

        # 2. Producer: tma_load(prod_stage) + mbarrier_arrive_tx(full[prod_stage])
        if prod_step < n_tiles and prod_ready:
            p_stage = prod_step % s_count
            action = f"prod:tma_load(stage={p_stage}, tile={prod_step})"
            # Check WAW: previous TMA to same stage still active.
            if tma_tile[p_stage] != -1:
                violation_kind = "WAW"
                violation_detail = {
                    "stage": p_stage,
                    "new_tile": prod_step,
                    "active_tma_tile": tma_tile[p_stage],
                    "reason": (
                        f"WAW race on stage {p_stage}: producer issued TMA for tile "
                        f"{prod_step} while TMA for tile {tma_tile[p_stage]} "
                        "is still active"
                    ),
                }
                counterexample = _reconstruct_trace(parent, st, action)
                break
            # Check WAR: an in-flight WGMMA is still reading p_stage.
            reading_tiles = [t for (t, stg) in inflight if stg == p_stage]
            if reading_tiles:
                violation_kind = "WAR"
                violation_detail = {
                    "stage": p_stage,
                    "producer_tile": prod_step,
                    "inflight_reader_tiles": reading_tiles,
                    "reason": (
                        f"WAR race on stage {p_stage}: producer issued tma_load for "
                        f"tile {prod_step} while in-flight WGMMA still reads "
                        f"tile(s) {reading_tiles}"
                    ),
                }
                counterexample = _reconstruct_trace(parent, st, action)
                break
            # Check WAR: overwriting a valid tile the consumer has not read yet.
            if stage_tile[p_stage] != -1 and stage_tile[p_stage] >= cons_step:
                violation_kind = "WAR"
                violation_detail = {
                    "stage": p_stage,
                    "producer_tile": prod_step,
                    "unconsumed_tile": stage_tile[p_stage],
                    "cons_step": cons_step,
                    "reason": (
                        f"WAR race on stage {p_stage}: producer overwrote unconsumed "
                        "tile "
                        f"{stage_tile[p_stage]} with tile {prod_step}"
                    ),
                }
                counterexample = _reconstruct_trace(parent, st, action)
                break

            new_tma = list(tma_tile)
            new_tma[p_stage] = prod_step
            next_prod_step = prod_step + 1
            next_prod_phase = (
                prod_phase ^ 1
                if (spec.flip_phase_on_wrap and next_prod_step % s_count == 0)
                else prod_phase
            )
            nxt = (
                next_prod_step,
                next_prod_phase,
                False,
                cons_step,
                cons_phase,
                cons_pc,
                released_count,
                softmax_done,
                full_phase,
                empty_phase,
                tuple(new_tma),
                stage_tile,
                inflight,
            )
            next_edges.append((action, nxt))

        # 3. Async TMA transaction completion -> flips full[stage]
        for stg in range(s_count):
            if tma_tile[stg] != -1:
                loaded_tile = tma_tile[stg]
                action = (
                    f"tma:arrive_tx_complete(stage={stg}, tile={loaded_tile}) "
                    f"-> full[{stg}]={full_phase[stg] ^ 1}"
                )
                new_tma = list(tma_tile)
                new_tma[stg] = -1
                new_stage = list(stage_tile)
                new_stage[stg] = loaded_tile
                new_full = list(full_phase)
                new_full[stg] ^= 1
                nxt = (
                    prod_step,
                    prod_phase,
                    prod_ready,
                    cons_step,
                    cons_phase,
                    cons_pc,
                    released_count,
                    softmax_done,
                    tuple(new_full),
                    empty_phase,
                    tuple(new_tma),
                    tuple(new_stage),
                    inflight,
                )
                next_edges.append((action, nxt))

        # 4. Consumer: mbarrier_wait(full[cons_stage], cons_phase)
        if cons_step < n_tiles and cons_pc == 0:
            c_stage = cons_step % s_count
            if full_phase[c_stage] != cons_phase:
                action = (
                    f"cons:mbarrier_wait(full[{c_stage}], phase={cons_phase}) "
                    f"[tile={cons_step}]"
                )
                nxt = (
                    prod_step,
                    prod_phase,
                    prod_ready,
                    cons_step,
                    cons_phase,
                    1,
                    released_count,
                    softmax_done,
                    full_phase,
                    empty_phase,
                    tma_tile,
                    stage_tile,
                    inflight,
                )
                next_edges.append((action, nxt))

        # 5. Consumer: wgmma_async(cons_stage)
        if cons_step < n_tiles and cons_pc == 1:
            c_stage = cons_step % s_count
            action = f"cons:wgmma_async(stage={c_stage}, tile={cons_step})"
            if tma_tile[c_stage] != -1:
                violation_kind = "RAW"
                violation_detail = {
                    "stage": c_stage,
                    "consumer_tile": cons_step,
                    "active_tma_tile": tma_tile[c_stage],
                    "reason": (
                        f"RAW race on stage {c_stage}: consumer issued wgmma_async "
                        f"for tile {cons_step} while TMA write for tile "
                        f"{tma_tile[c_stage]} is in flight"
                    ),
                }
                counterexample = _reconstruct_trace(parent, st, action)
                break
            if stage_tile[c_stage] != cons_step:
                violation_kind = "RAW"
                violation_detail = {
                    "stage": c_stage,
                    "consumer_tile": cons_step,
                    "observed_stage_tile": stage_tile[c_stage],
                    "reason": (
                        f"RAW race on stage {c_stage}: consumer read tile {cons_step} "
                        f"but stage holds tile {stage_tile[c_stage]}"
                    ),
                }
                counterexample = _reconstruct_trace(parent, st, action)
                break

            nxt = (
                prod_step,
                prod_phase,
                prod_ready,
                cons_step,
                cons_phase,
                2,
                released_count,
                softmax_done,
                full_phase,
                empty_phase,
                tma_tile,
                stage_tile,
                (*inflight, (cons_step, c_stage)),
            )
            next_edges.append((action, nxt))

        # 6. Consumer: wgmma_wait_group(pending) (+ optional softmax overlap)
        if cons_step < n_tiles and cons_pc == 2:
            n_retire = max(0, len(inflight) - spec.pending)
            retired = inflight[:n_retire]
            remaining = inflight[n_retire:]
            new_sm = softmax_done
            sm_note = ""
            if spec.softmax_overlap and retired:
                # Overlapped online softmax processes each newly retired tile.
                new_sm = softmax_done + len(retired)
                retired_ids = [t for (t, _) in retired]
                sm_note = f"+softmax_overlap(tiles={retired_ids})"
            action = (
                f"cons:wgmma_wait_group({spec.pending}){sm_note} "
                f"[inflight={len(remaining)}]"
            )
            nxt = (
                prod_step,
                prod_phase,
                prod_ready,
                cons_step,
                cons_phase,
                3,
                released_count,
                new_sm,
                full_phase,
                empty_phase,
                tma_tile,
                stage_tile,
                remaining,
            )
            next_edges.append((action, nxt))

        # 7. Consumer: mbarrier_arrive(empty[release_stage]) and advance
        if cons_step < n_tiles and cons_pc == 3:
            new_empty = list(empty_phase)
            new_released = released_count
            if spec.release_policy == "current":
                rel_stage = cons_step % s_count
                new_empty[rel_stage] ^= 1
                new_released = released_count + 1
                action = (
                    f"cons:mbarrier_arrive(empty[{rel_stage}]) "
                    f"[policy=current, tile={cons_step}]"
                )
            else:
                target_released = (cons_step + 1) - len(inflight)
                rel_stages: list[int] = []
                for tile_id in range(released_count, target_released):
                    rel_stg = tile_id % s_count
                    new_empty[rel_stg] ^= 1
                    rel_stages.append(rel_stg)
                new_released = target_released
                action = (
                    f"cons:mbarrier_arrive(empty{rel_stages}) [policy=retired]"
                    if rel_stages
                    else (
                        f"cons:advance_no_release "
                        f"[tile={cons_step}, inflight={len(inflight)}]"
                    )
                )

            next_cons_step = cons_step + 1
            next_cons_phase = (
                cons_phase ^ 1
                if (spec.flip_phase_on_wrap and next_cons_step % s_count == 0)
                else cons_phase
            )
            nxt = (
                prod_step,
                prod_phase,
                prod_ready,
                next_cons_step,
                next_cons_phase,
                0,
                new_released,
                softmax_done,
                full_phase,
                tuple(new_empty),
                tma_tile,
                stage_tile,
                inflight,
            )
            next_edges.append((action, nxt))

        # 8. Consumer epilogue: drain remaining in-flight WGMMA groups and softmax
        if (
            cons_step == n_tiles
            and cons_pc == 0
            and (
                len(inflight) > 0
                or released_count < n_tiles
                or (spec.softmax_overlap and softmax_done < n_tiles)
            )
        ):
            new_empty = list(empty_phase)
            for tile_id in range(released_count, n_tiles):
                new_empty[tile_id % s_count] ^= 1
            new_sm = n_tiles if spec.softmax_overlap else softmax_done
            action = f"cons:epilogue_wait_group(0) [drained={len(inflight)}]"
            nxt = (
                prod_step,
                prod_phase,
                prod_ready,
                cons_step,
                cons_phase,
                0,
                n_tiles,
                new_sm,
                full_phase,
                tuple(new_empty),
                tma_tile,
                stage_tile,
                (),
            )
            next_edges.append((action, nxt))

        # Deadlock check: non-terminal state with zero enabled transitions!
        if not next_edges:
            violation_kind = "DEADLOCK"
            p_stage = prod_step % s_count if prod_step < n_tiles else None
            c_stage = cons_step % s_count if cons_step < n_tiles else None
            violation_detail = {
                "prod_step": prod_step,
                "prod_phase": prod_phase,
                "prod_waiting_stage": p_stage,
                "cons_step": cons_step,
                "cons_phase": cons_phase,
                "cons_waiting_stage": c_stage,
                "inflight_wgmma": list(inflight),
                "full_phase": list(full_phase),
                "empty_phase": list(empty_phase),
                "reason": (
                    f"deadlock at prod_step={prod_step}/{n_tiles} "
                    f"(phase={prod_phase}, stage={p_stage}), "
                    f"cons_step={cons_step}/{n_tiles} "
                    f"(phase={cons_phase}, stage={c_stage}), "
                    f"inflight={len(inflight)}"
                ),
            }
            counterexample = _reconstruct_trace(parent, st)
            break

        for action, nxt in next_edges:
            transitions_explored += 1
            adj[st].append(nxt)
            if nxt not in parent:
                parent[nxt] = (st, action)
                adj[nxt] = []
                queue.append(nxt)

    # Backwards reachability check: every reachable state must be able to terminate.
    if violation_kind is None:
        rev_adj: dict[_RingState, list[_RingState]] = {s: [] for s in adj}
        for src, dsts in adj.items():
            for dst in dsts:
                rev_adj[dst].append(src)
        can_terminate: set[_RingState] = set(terminal_states)
        rqueue: deque[_RingState] = deque(terminal_states)
        while rqueue:
            cur = rqueue.popleft()
            for pred in rev_adj[cur]:
                if pred not in can_terminate:
                    can_terminate.add(pred)
                    rqueue.append(pred)
        if len(can_terminate) != len(adj):
            # Pick the shallowest reachable state that cannot reach termination.
            for st in parent:
                if st not in can_terminate:
                    violation_kind = "LIVELOCK"
                    violation_detail = {
                        "prod_step": st[0],
                        "cons_step": st[3],
                        "reason": (
                            f"reachable state at prod_step={st[0]}, cons_step={st[3]} "
                            f"cannot reach clean termination"
                        ),
                    }
                    counterexample = _reconstruct_trace(parent, st)
                    break

    race_free = violation_kind not in ("WAR", "RAW", "WAW")
    deadlock_free = violation_kind not in ("DEADLOCK", "LIVELOCK")
    phase_parity_valid = violation_kind != "PHASE_PARITY"
    safe = violation_kind is None

    owner = spec.name or (
        f"tma_ring_S{s_count}_P{spec.pending}"
        f"_pw{spec.producer_warps}_cw{spec.consumer_warps}"
    )
    detail = (
        f"S={s_count}:P={spec.pending}:N={n_tiles}:"
        f"pin={spec.producer_init_phase}:cin={spec.consumer_init_phase}:"
        f"rel={spec.release_policy}:sm={int(spec.softmax_overlap)}:"
        f"flip={int(spec.flip_phase_on_wrap)}"
    )
    fid = fact_id("tma-ring-safety", owner, detail=detail)
    statement = (
        f"{s_count}-stage TMA/mbarrier/WGMMA ring (pending={spec.pending}, "
        f"producer_warps={spec.producer_warps}, consumer_warps={spec.consumer_warps}, "
        f"softmax_overlap={spec.softmax_overlap}) is race-free, deadlock-free, "
        f"and phase-parity-exact over {n_tiles} tiles"
    )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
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
    }
    if spec.name:
        provenance["label"] = spec.name

    if safe:
        status = Status.DECIDED
    else:
        status = Status.REFUTED
        provenance.update(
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
        )

    fact = Fact(
        id=fid,
        kind="tma-ring-safety",
        statement=statement,
        term=None,
        status=status,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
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

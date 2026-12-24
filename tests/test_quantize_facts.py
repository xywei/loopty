"""The two facts of ``quantize()`` are decided by checks, which find planted bugs."""

from __future__ import annotations

import dataclasses
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, reduce_sum
from loopty.backends import c_isa_simd
from loopty.schedule import quantize, quantize_facts, quantize_storage
from loopty.schedule.quantize import BlockQuant, pack_weights
from loopty.schedule.quantize_facts import (
    NotSo,
    Rounding,
    check_nearest,
    half_step,
    rounded_up,
)
from loopty.verify.proof_gate import proof_gate

F32 = np.float32
SCHEMES = [("W7A8", None), ("W7A8", 16), ("Q8_0", None), ("Q4_0", None)]


@kernel
def one(
    W: Arr[Fin[m], Fin[k], F32],  # noqa: F821
    x: Arr[Fin[k], F32],  # noqa: F821
    y: Arr[Fin[m], F32],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(W[r, j] * x[j] for j in W.dom[r])


@kernel
def many(
    W: Arr[Fin[m], Fin[k], F32],  # noqa: F821
    x: Arr[Fin[t], Fin[k], F32],  # noqa: F821
    b: Arr[Fin[m], F32],  # noqa: F821
    y: Arr[Fin[t], Fin[m], F32],  # noqa: F821
):
    for p in y.dom:
        for r in y.dom[p]:
            y[p, r] = b[r] + reduce_sum(W[r, j] * x[p, j] for j in W.dom[r])


def made(knl=many, scheme="Q8_0", k_tile=None):
    return Schedule(knl, target="c").quantize("W", scheme, k_tile=k_tile)


# {{{ what holds


@pytest.mark.parametrize("knl", [one, many])
@pytest.mark.parametrize(("scheme", "k_tile"), [
    *SCHEMES, ("Q4_0_64", None), (BlockQuant("Q8_0", group_size=16, row_tile=1), None),
    (BlockQuant("W7A8", group_size=64, row_tile=8), 64),
])
def test_the_facts_are_decided_and_the_gate_takes_them(knl, scheme, k_tile) -> None:
    q = made(knl, scheme, k_tile)
    for fact in (q.error_bound_fact, q.equivalence_fact):
        assert fact.status is Status.DECIDED
    known = {fact.id for fact in q.facts()}
    assert known.issuperset(q.equivalence_fact.rests_on)
    assert {fact.id for fact in q.dot_facts} <= set(q.equivalence_fact.rests_on)
    for minimum in (None, "decided"):
        assert proof_gate(q, [], minimum=minimum)[0] is None


def _furthest(w: np.ndarray, scheme: str) -> Fraction:
    """The largest ``|w - scale * q| / scale``, in fractions."""
    bq = BlockQuant.from_spec(scheme)
    packed = pack_weights(w, bq)
    q = packed.layout.unpack(packed.w_q).astype(int)
    if bq.is_w7a8:
        q -= bq.zero_point_shift
        scale = packed.w_scale.reshape(-1, 1)
    else:
        scale = packed.w_scale.transpose(0, 2, 1).reshape(w.shape[0], -1)
    scale = np.repeat(scale, w.shape[1] // scale.shape[1], axis=1)
    return max(
        abs(Fraction(float(a)) - Fraction(float(s)) * int(n)) / Fraction(float(s))
        for a, s, n in zip(w.flat, scale.flat, q.flat, strict=True)
    )


@pytest.mark.parametrize("scheme", ["Q8_0", "Q4_0", "W7A8"])
def test_the_bound_holds_on_numbers_close_to_a_tie(scheme) -> None:
    bq = BlockQuant.from_spec(scheme)
    bound, _text = rounded_up(half_step(bq.rounding))
    assert half_step(bq.rounding) <= bound
    rng = np.random.default_rng(1)
    peak = rng.uniform(0.5, 1, (64, 1)).astype(F32)
    ties = (rng.integers(0, bq.qmax, (64, 32)) + 0.5) * (peak / bq.qmax)
    w = np.nextafter(ties.astype(F32), rng.choice([-1, 1], (64, 32)).astype(F32))
    w[:, 0] = peak[:, 0]
    found = _furthest(w, scheme)
    assert found <= bound
    # half a scale alone, as the fact said before, is not enough
    assert found > Fraction(1, 2)


def test_the_least_scale_and_what_it_loses() -> None:
    w = np.zeros((4, 32), F32)
    w[0, 0] = 1e-31  # below half of the least scale, so all of it is lost
    packed = pack_weights(w, "Q8_0")
    assert packed.dequantize()[0, 0] == 0
    assert _furthest(w, "Q8_0") <= Fraction(1, 2)


# }}}


# {{{ input that has no right answer


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_an_infinity_or_a_nan_is_refused_by_its_place(bad) -> None:
    w = np.ones((8, 64), F32)
    w[5, 40] = bad
    for scheme, place in (
        ("Q8_0", "row 5, block 1, because number 8"),
        ("Q4_0", "row 5, block 1, because number 8"),
        ("W7A8", "row 5, because number 40"),
    ):
        with pytest.raises(ValueError, match=f"pack_weights cannot store {place} in"):
            pack_weights(w, scheme)
    with pytest.raises(ValueError, match="pack_w7a8_r4k16 cannot store row 5,"):
        quantize.pack_w7a8_r4k16(w)
    for x, group, place in (
        (w, None, "row 5, because number 40"), (w[5], None, "the row, because"),
        (w, 32, "row 5, block 1, because"), (w[5], 32, "block 1, because number 8"),
    ):
        with pytest.raises(ValueError, match=f"activations_q8 cannot store {place}"):
            quantize.quantize_activations_q8(x, group_size=group)


def test_the_largest_numbers_come_back_finite() -> None:
    top = np.finfo(F32).max
    w = np.zeros((64, 32), F32)
    w[:, 0] = top - np.arange(64) * np.spacing(np.nextafter(top, F32(0)))
    w[:, 1:] = w[:, :1] * np.random.default_rng(2).uniform(-1, 1, (64, 31))
    for scheme in ("Q8_0", "Q4_0", "W7A8"):
        assert np.isfinite(pack_weights(w, scheme).dequantize()).all()
        bound, _text = rounded_up(half_step(BlockQuant.from_spec(scheme).rounding))
        assert _furthest(w, scheme) <= bound
    x = quantize.quantize_activations_q8(w, group_size=32)
    assert np.isfinite(x.dequantize()).all()


def test_a_scale_changes_only_where_the_number_would_be_lost() -> None:
    peak = np.random.default_rng(3).integers(0, 0x7F7FFFFF, 100_000, np.uint32)
    peak = np.append(peak.view(F32), np.finfo(F32).max)
    for bits in (7, 63, 127):
        before = np.maximum(peak / F32(bits), F32(1e-30))
        with np.errstate(over="ignore"):
            lost = np.isinf(before * F32(bits))
        now = Rounding(bits, -bits, bits).scale(peak)
        np.testing.assert_array_equal(now[~lost], before[~lost])
        assert np.isfinite(now * F32(bits)).all()


def test_a_row_longer_than_the_int32_fact_is_refused() -> None:
    q = made(one, "W7A8")
    (fact,) = [f for f in q.dot_facts if f.kind == "dot-overflow"]
    longest = fact.provenance["block_len"]
    assert longest * 127 * 127 <= 2**31 - 1 < (longest + 1) * 127 * 127
    assert f"up to k = {longest}" in q.equivalence_fact.statement
    w = np.ones((4, longest), F32)
    x = np.ones(longest, F32)
    y = q.run(q.pack_weights(w), x)
    np.testing.assert_allclose(y, longest, rtol=1e-5)
    with pytest.raises(ValueError, match=f"rows of at most {longest} weights"):
        q.pack_weights(np.ones((4, longest + 1), F32))
    # group_size is no shorter sum: the kernel adds up the whole row
    grouped = made(one, BlockQuant("W7A8", group_size=64))
    assert grouped.dot_spec.block_len == longest


def test_a_sum_of_activations_that_leaves_int32_is_refused() -> None:
    fits = (2**31 - 1) // 127
    x = np.ones(fits + 1, F32)
    assert quantize.quantize_activations_q8(x[:-1], group_size=None).x_sum[0] > 0
    with pytest.raises(ValueError, match="activations are too many"):
        quantize.quantize_activations_q8(x, group_size=None)


# }}}


# {{{ planted: the kernel


def _planted(monkeypatch, old: str, new: str) -> None:
    real = quantize._synthesize_quantized_source

    def wrong(*args, **kwargs):
        source = real(*args, **kwargs)
        assert old in source, source
        return source.replace(old, new)

    monkeypatch.setattr(quantize, "_synthesize_quantized_source", wrong)


@pytest.mark.parametrize(("scheme", "k_tile", "old", "new", "says"), [
    # the zero point
    ("W7A8", None, "np.int32(64)", "np.int32(63)", "one term of the sum"),
    ("W7A8", 16, "np.int32(64)", "np.int32(128)", "one term of the sum"),
    ("Q4_0", None, "np.int32(8)", "np.int32(7)", "one term of the sum"),
    ("Q4_0", None, "- np.int32(8)", "+ np.int32(8)", "one term of the sum"),
    # the scale
    ("W7A8", 16, "w_scale[t, r]", "w_scale[t, 3 - r]", "w_scale is read at a cell"),
    ("Q8_0", None, "x_scale[kb, t]", "x_scale[0, t]", "x_scale is read"),
    ("Q8_0", None, "* x_scale[kb, t]", "", "one w_scale and one x_scale"),
    # the cells
    ("W7A8", None, "w_u7[mt, r, j]", "w_u7[mt, 3 - r, j]", "does not belong"),
    ("W7A8", 16, "w_u7[t, kb, r, j]", "w_u7[t, kb, r, 15 - j]", "does not belong"),
    ("Q8_0", None, "x_q[kb, t, j]", "x_q[kb, t, 31 - j]", "x_q is read at a cell"),
    ("Q8_0", None, "x_q[kb, t, j]", "x_q[kb, t, 0]", "x_q is read at a cell"),
    ("Q8_0", None, "w_q[mt, kb, r, j]", "w_q[mt, kb, r, 0]", "read twice"),
    ("Q4_0", None, "j + 16", "15 - j + 16", "x_q is read at a cell"),
    ("Q4_0", None, "x_sum[kb, t]", "x_sum[0, t]", "x_sum is read at a cell"),
    ("Q8_0", None, "= b[mt, r]", "= b[mt, 3 - r]", "bias of another"),
    ("Q8_0", None, "= b[mt, r]", "= 2 * b[mt, r]", "than the bias"),
])
def test_a_wrong_kernel_is_refused(
    monkeypatch, scheme, k_tile, old, new, says
) -> None:
    _planted(monkeypatch, old, new)
    with pytest.raises(IllegalCast, match=says):
        made(many, scheme, k_tile)


def test_the_halves_of_a_byte_are_told_apart(monkeypatch) -> None:
    real = quantize._synthesize_quantized_source

    def swapped(*args, **kwargs):
        source = real(*args, **kwargs)
        low, high = ("bit_and(", "np.uint8(15)"), ("rshift(", "np.uint8(4)")
        for a, b in zip(low, high, strict=True):
            source = source.replace(a, "~").replace(b, a).replace("~", b)
        return source

    monkeypatch.setattr(quantize, "_synthesize_quantized_source", swapped)
    with pytest.raises(IllegalCast, match="x_q is read at a cell"):
        made(many, "Q4_0")


# }}}


# {{{ planted: the packing code


@pytest.mark.parametrize(("scheme", "k_tile"), SCHEMES)
def test_a_scale_that_clips_is_refused(monkeypatch, scheme, k_tile) -> None:
    bq = BlockQuant.from_spec(scheme)
    wrong = Rounding(2 * bq.qmax + 1, bq.qmin, bq.qmax)
    monkeypatch.setattr(BlockQuant, "rounding", property(lambda self: wrong))
    with pytest.raises(IllegalCast, match=rf"is clipped to {bq.qmax}"):
        made(many, scheme, k_tile)
    fact = quantize._error_bound_fact("q", "W", bq, k_tile)
    assert fact.status is Status.REFUTED


@pytest.mark.parametrize(("scheme", "k_tile"), SCHEMES)
@pytest.mark.parametrize("what", ["zero point", "scale", "rows", "columns", "bytes"])
def test_wrong_packed_weights_are_refused(monkeypatch, scheme, k_tile, what) -> None:
    real = pack_weights

    def wrong(w, scheme="Q8_0", *, k_tile=None):
        right = real(w, scheme, k_tile=k_tile)
        if what == "zero point":
            return dataclasses.replace(right, w_q=right.w_q + right.w_q.dtype.type(1))
        if what == "scale":
            return dataclasses.replace(right, w_scale=right.w_scale * F32(1.05))
        if what == "rows":
            return dataclasses.replace(right, w_scale=right.w_scale[..., ::-1])
        if what == "columns":
            return real(np.asarray(w)[:, ::-1], scheme, k_tile=k_tile)
        return dataclasses.replace(right, w_q=right.w_q[..., ::-1])

    monkeypatch.setattr(quantize, "pack_weights", wrong)
    with pytest.raises(IllegalCast, match="does not compute the product of W"):
        made(many, scheme, k_tile)


def test_wrong_activations_are_refused(monkeypatch) -> None:
    real = quantize.quantize_activations_q8

    def wrong(*args, **kwargs):
        right = real(*args, **kwargs)
        return dataclasses.replace(right, x_sum=right.x_sum + 1)

    monkeypatch.setattr(quantize, "quantize_activations_q8", wrong)
    with pytest.raises(IllegalCast, match="x_sum is not the sum"):
        made(many, "W7A8")


def test_a_layout_that_is_no_match_for_the_kernel_is_refused(monkeypatch) -> None:
    from loopty.ir.layout import RowBlockLayout

    monkeypatch.setattr(
        quantize, "_layout_for_scheme",
        lambda scheme, k_tile=None: RowBlockLayout(8, 16),
    )
    with pytest.raises(IllegalCast, match="puts a weight elsewhere"):
        made(many, "Q8_0")


# }}}


# {{{ quantize_storage


@kernel
def plain(
    w: Arr[Fin[m], Fin[k], np.float64],  # noqa: F821
    x: Arr[Fin[k], np.float64],  # noqa: F821
    y: Arr[Fin[m], np.float64],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(w[r, j] * x[j] for j in w.dom[r])


@pytest.mark.parametrize("storage", ["fp16", "bf16", "int8"])
def test_a_wrong_stored_scale_is_refused(monkeypatch, storage) -> None:
    Schedule(plain, target="c").quantize_storage("w", storage)
    real = quantize_storage.stored

    def wrong(meta, value):
        right = real(meta, value)
        return dataclasses.replace(right, scale=right.scale * 2)

    monkeypatch.setattr(quantize_storage, "stored", wrong)
    with pytest.raises(IllegalCast, match=r"That is false: .* is stored as"):
        Schedule(plain, target="c").quantize_storage("w", storage)


def test_a_conversion_that_truncates_is_found(monkeypatch) -> None:
    assert check_nearest("fp16", 11, 25) == 0x7C00
    assert check_nearest("bf16", 8, 134) == 0x7F80
    monkeypatch.setattr(
        c_isa_simd, "encode_bf16_u16",
        lambda x: (np.asarray(x, F32).view(np.uint32) >> 16).astype(np.uint16),
    )
    check_nearest.cache_clear()
    try:
        with pytest.raises(NotSo, match="is stored in bf16 as"):
            check_nearest("bf16", 8, 134)
    finally:
        check_nearest.cache_clear()


def test_a_bound_that_is_too_small_is_found() -> None:
    with pytest.raises(NotSo, match="further apart"):
        check_nearest("fp16", 12, 25)
    with pytest.raises(NotSo, match="no normal number"):
        half_step(Rounding(127, -127, 127, least=1e-40))
    assert quantize_facts.rounded_up(Fraction(1, 2) + Fraction(3, 2**20)) == (
        Fraction(1, 2) + Fraction(1, 2**18), "(1/2 + 2**-18)",
    )


# }}}

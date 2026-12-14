"""Attention with sinks, as the math says it, and FlashAttention's loop, derived.

Attention for one query row ``i`` of head ``h`` weights the values ``v[j]`` of
the keys the row may see by the softmax of their scores, and a per-head
attention sink ``sink[h]`` (one trained logit that carries no value, as in
gpt-oss) joins the normalizer::

    s[b, h, i, j] = scale * sum(q[b, h, i, e] * k[b, h // GROUP, j, e] for e ...)
    o[b, h, i, e] = sum(exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in the mask)
                    / (exp(sink[h]) + sum(exp(s[b, h, i, j]) for j in the mask))

The mask is the domain of the score: every key (``dense``), the keys up to
the row (``causal``, ``j <= i``), or the last ``WINDOW`` of them
(``sliding_window``, ``i - WINDOW < j <= i``). A masked-out key is not
multiplied by zero, it is not there. Grouped-query attention is ``h // GROUP``:
``GROUP`` query heads read the keys and values of one head. With ``sink[h] =
-inf`` a row has no sink.

FlashAttention never holds a row's weights at once. It walks the keys a block
of ``BLOCK`` at a time and keeps, per row, the largest score seen ``m``, the
sum ``l`` of the weights ``exp(s - m)`` and the weighted sum ``O``, and
rescales both by ``exp(m_old - m_new)`` when ``m`` moves. Nothing in this file
writes that loop. Three steps of a schedule derive it from the math::

    Schedule(sliding_window)
    .split(sliding_window.o.j, BLOCK)
    .running(sliding_window.o.j.outer, keep=("O", "l"))
    .offset(sliding_window.s, by=running_max, keep="m")

``split`` splits o's sums over the keys into sums over blocks of sums within a
block; the blocks are the ones with a key in the row's mask, so the window's
partial first block and a row's partial last block are just the domain.
``running`` keeps each sum over the blocks as a running sum, one cell per
block, starting from what is added to it: the sink's ``exp(sink[h])`` for
``l``, nothing for ``O``. ``offset`` takes the running maximum of the scores
out of every exponential, which puts the rescale into the running sums. Each
step carries its own reason (a sum regrouped by blocks, a running sum, a
running sum kept at any scale, which cancels in the ratio), and isl decides
where it applies (the blocks of a row are one after another, no block is
empty). With Lean and Mathlib each step's row is proved for this kernel from
one library fact and the program's own store equations, so nothing unfolds
the loop; without Lean it is tested on drawn inputs. The library facts'
Python readings are tested, so in effect the rows count as tested.
The running maximum needs no reason of its own: any offset gives the same
numbers over the reals, so which one is a schedule's choice.
``streamed.listing()`` prints the loop the steps derived, and ``python
examples/attention.py`` prints it.

The same three steps derive ``dense`` and ``causal``; only the blocks a row
visits differ. A kernel with no sink term at all derives by them too: the
running maximum then starts at the largest score of the row's first block,
and that block's step copies it rather than taking the maximum again.

The scores are the kernel's scratch, ``s: Scratch[...]``: the kernel writes
and reads them, and no caller passes them, so a schedule may keep them in the
cells live at once. ``in_two_slots`` computes each row's scores beside its
walk, ``fuse(s.i, o.i)``, and keeps one row of them per head, ``(h, j %
WINDOW)``: the score matrix is never held. ``streamed`` alone keeps them
whole. The weights ``exp(s - m)`` are still computed once for ``l`` and once
per output column for ``O``.

The kernels compute in single precision, ``Number = np.float32``, and are
compared with attention computed in float64 by numpy (``reference``), within
``tolerance``, a count of the roundings an output goes through.

Run this file three ways::

    python examples/attention.py       # float32 against float64, the loop, then C
    lanky check examples/attention.py  # the ledger
    loopty run examples/attention.py   # every schedule compiled and compared

What is worth reading here
--------------------------

*The scores one row at a time, the state in two slots.* Each row's scores
are computed just before its walk, and read only by it, so ``contract`` keeps
them in ``WINDOW`` cells per head. The state before block ``t`` is read only
by block ``t``, and by the row's output after its last block, so ``contract``
keeps ``m``, ``l`` and ``O`` in two slots per head, ``(h, t % 2)``, the rows
of a head one after another. One slot is refused: the new offset ``m[t + 1]``
would overwrite the old one before the block's rescale ``exp(m[t] - m[t +
1])`` reads it, and the refusal names that read and the store that
overwrote its slot.

*A CPU schedule, and a search.* ``cpu`` runs the heads on the host's threads,
built for the host's own instruction set. ``tiles_of(rows)`` is FlashAttention's
tile: a tile of query rows walks the key blocks together, each row's state in
two slots of its own. ``search_tiles`` tries the sizes in ``TILES`` on C; each candidate
passes the same gates (its facts, the compiled artifact, the accuracy
against a high-precision reference) before it is timed.
"""

from __future__ import annotations

import numpy as np

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    Schedule,
    Scratch,
    Where,
    kernel,
    reduce_sum,
    running_max,
)
from loopty.math import exp

#: What the kernels compute in: single precision, as attention runs in practice.
#: Write ``Real`` here for double precision.
Number = np.float32

#: Query heads per key and value head: head h reads the keys and values of h // GROUP.
GROUP = 2

#: How many keys a row of the sliding window sees: i - WINDOW < j <= i.
WINDOW = 6

#: Keys per block of the streaming loop.
BLOCK = 4


# {{{ attention, as the math says it


@kernel
def dense(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """Every query sees every key."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def causal(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
                     j <= i], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """A query sees the keys up to its own position."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def sliding_window(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
                     i - WINDOW < j, j <= i], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """A query sees the last WINDOW keys up to its own position, as gpt-oss's
    window layers do."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# }}}


# {{{ FlashAttention's loop, derived


def streaming(attention) -> Schedule:
    """The keys a block at a time, from the sink: FlashAttention's loop, derived."""
    return (
        Schedule(attention, target="c")
        .split(attention.o.j, BLOCK)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(attention.s, by=running_max, keep="m")
    )


#: The sliding window, computed by the streaming loop.
streamed = streaming(sliding_window)


def in_two_slots(schedule: Schedule) -> Schedule:
    """Each row's scores beside its walk, one row per head, and each head's state in
    two slots: the block before, and the block being added."""
    return (
        schedule.fuse(sliding_window.s.i, sliding_window.o.i)
        .contract(sliding_window.s, lambda b, h, i, j: (h, j % WINDOW))
        .contract(streamed.m, lambda b, h, i, t: (h, t % 2))
        .contract(streamed.l, lambda b, h, i, t: (h, t % 2))
        .contract(streamed.O, lambda b, h, i, t, e: (h, t % 2, e))
    )


two_slots = in_two_slots(streamed)


def one_slot() -> Schedule:
    """Each head's offset in one slot: refused, with the read that sees it
    overwritten."""
    return streamed.contract(streamed.m, lambda b, h, i, t: h)


#: The heads on the host's threads, built for the host's instruction set.
#: (No vector lanes on the score loop: loopy refuses simd(sliding_window.s.j),
#: since the row of scores it would copy per lane is read after the loop.)
cpu = two_slots.parallel(sliding_window.o.h).with_host_isa()

#: Query rows per tile, the sizes the search tries.
TILES = (2, 4, 8)


def tiles_of(rows: int):
    """FlashAttention's tile: ``rows`` query rows walk the key blocks together.

    For each tile of rows, each block of keys, each row of the tile: a block
    is read once per tile, not once per row. Each row of a tile keeps its
    state in two slots of its own, ``(h, i % rows, t % 2)``.
    """

    def recipe(schedule: Schedule) -> Schedule:
        return (
            schedule.split(sliding_window.o.i, rows)
            .interchange(sliding_window.o.j.outer, sliding_window.o.i.inner)
            .contract(streamed.m, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(streamed.l, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(streamed.O, lambda b, h, i, t, e: (h, i % rows, t % 2, e))
        )

    return recipe


def search_tiles(inputs=None, **options):
    """The search on C over the tile sizes: each candidate passes its facts
    first, then is timed."""
    from benchmarks.experiments.search import search

    return search(
        streamed,
        inputs=inputs,
        accuracy_inputs=make_inputs(),
        precompute=False,
        # a candidate whose derivation is tested on less than the drawn runs is dropped
        minimum_rewrite="tested",
        schedules={
            "two slots": in_two_slots,
            **{f"tiles of {rows} rows": tiles_of(rows) for rows in TILES},
        },
        **options,
    )


# }}}


# {{{ inputs and a float64 reference


def make_inputs(
    mask="sliding_window", nb=1, nkv=2, n=11, d=4, seed=0, dtype=Number, sinks=True
):
    """Random queries, keys and values, a sink per head (or none: -inf), and an
    array for o; the scores s are the kernel's own scratch."""
    del mask  # every mask takes the same inputs
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    # drawn either way, so that with and without sinks the queries, keys and
    # values are the same
    sink = rng.normal(size=nh)
    if not sinks:
        sink = np.full(nh, -np.inf)
    return {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, n, d)).astype(dtype)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "sink": Arr.from_numpy(sink.astype(dtype)),
        "scale": dtype(1 / np.sqrt(d)),
        "o": Arr.zeros((nb, nh, n, d), dtype),
    }


def example_inputs() -> dict:
    """The inputs ``loopty run`` gives each kernel of the file."""
    return {mask: make_inputs(mask) for mask in ("dense", "causal", "sliding_window")}


def reference(data: dict, mask: str) -> np.ndarray:
    """Attention in float64 with numpy, the mask as a boolean matrix, the sink a
    column."""
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    sink = np.asarray(data["sink"].numpy(), dtype=np.float64)
    scale = float(data["scale"])
    n = q.shape[2]
    i, j = np.indices((n, n))
    seen = {
        "dense": j >= 0,
        "causal": j <= i,
        "sliding_window": (j <= i) & (i - WINDOW < j),
    }[mask]
    k, v = np.repeat(k, GROUP, axis=1), np.repeat(v, GROUP, axis=1)
    scores = np.where(seen, scale * np.einsum("bhie,bhje->bhij", q, k), -np.inf)
    top = np.maximum(scores.max(axis=-1), sink[None, :, None])
    weights = np.exp(scores - top[..., None])
    total = np.exp(sink[None, :, None] - top) + weights.sum(axis=-1)
    return np.einsum("bhij,bhje->bhie", weights, v) / total[..., None]


def tolerance(data: dict) -> float:
    """How far a single-precision run may be from the float64 reference: a count.

    A first-order count, with u = 2**-24, float32's unit roundoff: a score of
    d products, scaled, is off by (d + 1) u times the sum of their sizes, S;
    its weight exp(s - m) by twice that, relatively, and a few u more for the
    subtraction, the exponential and each rescale; the sums over at most n
    keys and n blocks add (2 n) u more. The output is a weighted mean of the
    values, so the error is that relative error times the largest value. A
    factor of two covers what this first-order count leaves out.
    """
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    n, d = q.shape[2], q.shape[3]
    k = np.repeat(k, GROUP, axis=1)
    products = np.einsum("bhie,bhje->bhij", np.abs(q), np.abs(k))
    largest_score = float(data["scale"]) * products.max()
    u = 2.0**-24
    return 2 * (2 * (d + 1) * largest_score + 2 * n + 8) * u * np.abs(v).max()


# }}}


def main() -> int:
    """Native single precision against the float64 reference, the derived loop,
    the refusal of one slot, then C for every mask."""
    from loopty.executor import LoopyExecutor, differences

    ok = True
    print(f"float32's unit roundoff is {2.0**-24:.1e}")
    for mask in ("dense", "causal", "sliding_window"):
        for sinks in (True, False):
            data = make_inputs(mask, sinks=sinks)
            globals()[mask](**data)
            worst = np.abs(data["o"].numpy() - reference(data, mask)).max()
            which = "with" if sinks else "no"
            print(f"{mask:14} {which:4} sinks: off the reference by {worst:.1e}")
            ok = ok and worst <= tolerance(data)
    print()
    print(streamed.listing())
    print()
    try:
        one_slot()
    except IllegalCast as exc:
        print(f"refused: {exc}")
    else:
        ok = False
    print()
    for mask in ("dense", "causal"):
        schedule = streaming(globals()[mask])
        print(f"schedule: {schedule!r}")
        data = make_inputs(mask)
        fact = LoopyExecutor().differential(globals()[mask], schedule, data)
        for line in differences(fact):
            print(f"  {line}")
        ok = ok and fact.status.value == "tested"
    for schedule in (streamed, two_slots, cpu):
        print(f"schedule: {schedule!r}")
        fact = LoopyExecutor().differential(sliding_window, schedule, make_inputs())
        for line in differences(fact):
            print(f"  {line}")
        ok = ok and fact.status.value == "tested"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

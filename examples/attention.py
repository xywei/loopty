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
of ``BLOCK`` at a time and keeps three numbers per row and output column, the
offset ``m`` (the largest score seen), the sum ``l`` of the weights
``exp(s - m)``, and the weighted sum ``O``; each block moves the offset and
rescales what came before by ``exp(m_old - m_new)``. It starts from the sink,
``(m, l, O) = (sink, 1, 0)``. ``window_stream`` is that loop, as a program of
two kernels, and the schedule says why it computes the same numbers::

    streamed = Schedule(sliding_window).rewrite(
        sliding_window.o, by=online_softmax, into=window_stream
    )

``online_softmax`` (from :mod:`loopty.stdlib.attention`) says that after the blocks
``O / l`` is attention with the sink over every key the blocks held, at any
offsets, so the running maximum is exact over the reals. A block may hold any
number of keys, so the window's partial first block and a row's partial last
block are in it; Lean proves it with Mathlib, ``lanky check
src/loopty/stdlib/attention.py``. The row of the rewrite says that
``window_stream`` leaves in ``o`` what ``sliding_window`` says, tested on
drawn inputs, and cites the claim; it says plainly that the claim is not
checked against ``window_stream``, so the row is worth the runs and not the
claim. What would tie the claim's loop to the program's loop, row by row, is
not proved yet.

The kernels compute in single precision, ``Number = np.float32``, and are
compared with attention computed in float64 by numpy (``reference``), within
``tolerance``, a count of the roundings an output goes through.

Run this file three ways::

    python examples/attention.py       # float32 against float64, then on C
    lanky check examples/attention.py  # the ledger
    loopty run examples/attention.py   # every schedule compiled and compared

What is worth reading here
--------------------------

*The state in two slots.* The state before block ``t`` is read only by
block ``t``, and by the row's output after its last block, so ``contract``
keeps ``m``, ``l`` and ``O`` in two slots per head, ``(h, t % 2)``, the rows
of a head one after another. One slot is refused: the new offset ``m[t]``
would overwrite the old one before the block's rescale ``exp(m[t - 1] -
m[t])`` reads it, and the refusal names that read and the store that
overwrote its slot.

*No block is empty.* The loop visits only the blocks with a key in the
window. The maximum of a block over its keys in the window has a term at
every instance; isl decides it, for every size.

*A CPU schedule, and a search.* ``cpu`` runs the heads on the host's threads
and a row's scores in its vector lanes, built for the host's own
instruction set. ``tiles_of(rows)`` is FlashAttention's tile: a tile of query
rows walks the key blocks together, each row's state in two slots of its
own. ``search_tiles`` tries the sizes in ``TILES`` on C; each candidate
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
    Where,
    kernel,
    program,
    reduce_max,
    reduce_sum,
)
from loopty.math import exp, fmax
from loopty.stdlib.attention import online_softmax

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
    s: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], Number],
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
    s: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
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
    s: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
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


# {{{ the streaming loop: the keys a block at a time


@kernel
def window_scores(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    scale: Number,
    s: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
                 i - WINDOW < j, j <= i], Number],
):
    """The scores, as the window's statement computes them."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )


@kernel
def window_blocks(
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    s: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], j: Fin[n],
                 i - WINDOW < j, j <= i], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    m: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], t: Fin[n + 1],
                 i - WINDOW + 1 < BLOCK * t + BLOCK,
                 BLOCK * t <= i + BLOCK], Number],
    l: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], t: Fin[n + 1],
                 i - WINDOW + 1 < BLOCK * t + BLOCK,
                 BLOCK * t <= i + BLOCK], Number],
    O: Arr[Where[b: Fin[nb], h: Fin[GROUP * nkv], i: Fin[n], t: Fin[n + 1], e: Fin[d],
                 i - WINDOW + 1 < BLOCK * t + BLOCK,
                 BLOCK * t <= i + BLOCK], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """The state (m, l, O) of row i before block t, for the blocks with a key in
    its window.

    Block t holds the keys j with j // BLOCK == t. A row starts from the sink
    before its first block, and after block i // BLOCK, the one that holds its
    own key, O / l is its output. The offset m and the sum l are a row's, kept
    at its first output column, e == 0.
    """
    for b, h, i, t, e in O.dom:
        # the offset m and the sum l are a row's, so they are computed once, at
        # its first output column
        if e == 0:
            # the row's first block starts it from the sink
            if t == 0 or BLOCK * t <= i - WINDOW + 1:
                m[b, h, i, t] = sink[h]
                l[b, h, i, t] = 1.0
            else:
                m[b, h, i, t] = fmax(
                    m[b, h, i, t - 1],
                    reduce_max(
                        s[b, h, i, j] for j in s.dom[b, h, i] if j // BLOCK == t - 1
                    ),
                )
                l[b, h, i, t] = (
                    exp(m[b, h, i, t - 1] - m[b, h, i, t]) * l[b, h, i, t - 1]
                    + reduce_sum(
                        exp(s[b, h, i, j] - m[b, h, i, t])
                        for j in s.dom[b, h, i]
                        if j // BLOCK == t - 1
                    )
                )
        if t == 0 or BLOCK * t <= i - WINDOW + 1:
            O[b, h, i, t, e] = 0.0
        else:
            O[b, h, i, t, e] = (
                exp(m[b, h, i, t - 1] - m[b, h, i, t]) * O[b, h, i, t - 1, e]
                + reduce_sum(
                    exp(s[b, h, i, j] - m[b, h, i, t]) * v[b, h // GROUP, j, e]
                    for j in s.dom[b, h, i]
                    if j // BLOCK == t - 1
                )
            )
        if t == i // BLOCK + 1:
            o[b, h, i, e] = O[b, h, i, t, e] / l[b, h, i, t]


#: Where a row's state lives: one cell per block it visits, and one before them.
STATES = window_blocks.arg_types["m"].domain
COLUMN_STATES = window_blocks.arg_types["O"].domain


def sizes(x):
    """The lengths of the four axes of x, as a program reads them."""
    return x.dom.size, x.dom[0].size, x.dom[0][0].size, x.dom[0][0][0].size


@program
def window_stream(q, k, v, sink, scale, s, o):
    """The sliding window, the keys a block at a time, from the sink."""
    batch, kv_heads, n, d = sizes(k)
    m = Arr.zeros(STATES, Number, nb=batch, nkv=kv_heads, n=n)
    l = Arr.zeros(STATES, Number, nb=batch, nkv=kv_heads, n=n)
    O = Arr.zeros(COLUMN_STATES, Number, nb=batch, nkv=kv_heads, n=n, d=d)
    window_scores(q, k, scale, s)
    window_blocks(v, s, sink, m, l, O, o)


# }}}


# {{{ the schedules

#: The window, computed by the streaming loop.
streamed = Schedule(sliding_window, target="c").rewrite(
    sliding_window.o, by=online_softmax, into=window_stream
)


def in_two_slots(schedule: Schedule) -> Schedule:
    """Each head's state in two slots: the block before, and the block being added."""
    return (
        schedule.contract(window_stream.m, lambda b, h, i, t: (h, t % 2))
        .contract(window_stream.l, lambda b, h, i, t: (h, t % 2))
        .contract(window_stream.O, lambda b, h, i, t, e: (h, t % 2, e))
    )


two_slots = in_two_slots(streamed)


def one_slot() -> Schedule:
    """Each head's offset in one slot: refused, with the read that sees it
    overwritten."""
    return streamed.contract(window_stream.m, lambda b, h, i, t: h)


#: The heads on the host's threads, built for the host's instruction set.
cpu = (
    two_slots.parallel(window_stream.window_scores.h)
    .simd(window_stream.window_scores.j)
    .parallel(window_stream.window_blocks.h)
    .with_host_isa()
)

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
            schedule.split(window_stream.window_blocks.i, rows)
            .interchange(
                window_stream.window_blocks.t, window_stream.window_blocks.i.inner
            )
            .contract(window_stream.m, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(window_stream.l, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(window_stream.O, lambda b, h, i, t, e: (h, i % rows, t % 2, e))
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
        # a candidate whose streaming is tested on less than the drawn runs is dropped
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
    """Random queries, keys and values, a sink per head (or none: -inf), and
    arrays for s and o."""
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    # drawn either way, so that with and without sinks the queries, keys and
    # values are the same
    sink = rng.normal(size=nh)
    if not sinks:
        sink = np.full(nh, -np.inf)
    scores = globals()[mask].arg_types["s"].domain
    if scores is None:
        s = Arr.zeros((nb, nh, n, n), dtype)
    else:
        s = Arr.zeros(scores, dtype, nb=nb, nkv=nkv, n=n)
    return {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, n, d)).astype(dtype)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "sink": Arr.from_numpy(sink.astype(dtype)),
        "scale": dtype(1 / np.sqrt(d)),
        "s": s,
        "o": Arr.zeros((nb, nh, n, d), dtype),
    }


def example_inputs() -> dict:
    """The inputs ``loopty run`` gives each kernel and program of the file."""
    return {
        "dense": make_inputs("dense"),
        "causal": make_inputs("causal"),
        "sliding_window": make_inputs("sliding_window"),
        "window_stream": make_inputs("sliding_window"),
    }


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
    """Native single precision against the float64 reference, the refusal of
    one slot, then C."""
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
    data = make_inputs()
    window_stream(**data)
    worst = np.abs(data["o"].numpy() - reference(data, "sliding_window")).max()
    print(f"window_stream {'':10}: off the reference by {worst:.1e}")
    ok = ok and worst <= tolerance(data)
    print()
    try:
        one_slot()
    except IllegalCast as exc:
        print(f"refused: {exc}")
    else:
        ok = False
    print()
    for schedule in (streamed, two_slots, cpu):
        print(f"schedule: {schedule!r}")
        fact = LoopyExecutor().differential(sliding_window, schedule, make_inputs())
        for line in differences(fact):
            print(f"  {line}")
        ok = ok and fact.status.value == "tested"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

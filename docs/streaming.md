# Streaming, derived

A kernel states a sum as the math writes it. A long sum is still one sum:
attention's normalizer is

```python
exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
```

FlashAttention walks the keys a block at a time and keeps a small state per
row. Three steps of a schedule derive that walk from the sum. None of them is
about attention:

```python
streamed = (
    Schedule(sliding_window)
    .split(sliding_window.o.j, 4)                        # the sums, a block at a time
    .running(sliding_window.o.j.outer, keep=("O", "l"))  # each sum over the blocks, running
    .offset(sliding_window.s, by=running_max, keep="m")  # the scores less their running max
)
print(streamed.listing())                                # the loop the steps derived
```

`examples/attention.py` derives the loop for the dense, causal and sliding-window
masks with these three lines and prints it. Nothing in the file writes `m`,
`l` or `O`.

## Handles: a statement's loops and sums, through its array

`f.o.j` names the sums over `j` in what `o` stores, and `f.o.h` the loop `h`
of the statement that stores `o`. Two nests that reuse loop names, as most
kernels do, then need no `f.j[1]`. A loop reached this way is the same loop as
its plain handle and is printed the way it was written, `parallel(f.s.h)`.
Where one name is a loop of one of `o`'s statements and a sum of another, the
short form is refused and names the long forms, `f.o.loops.j` and
`f.o.sums.j`.

## `split(f.o.j, B)`: the sum, a block at a time

Read: "split o's sums over j into blocks of B". Each sum over `j` in `o`'s
statement becomes a sum over its blocks `t` of a sum over the `j` of block
`t`, `j // B == t`. The blocks are isl's image of the sum's domain, so a
window's partial first block and a row's partial last block are just the
domain. A loop handle, `split(f.j, B)`, still splits a loop. A sum named
through its array is split in the math, and later steps work on that term.

- Over the reals each `j` is in one block (lanky's `fiber_exchange`, Mathlib's
  `Finset.sum_fiberwise_of_maps_to`). The row is proved by Lean with Mathlib,
  and tested on drawn inputs of the terms before and after the step without
  it.
- isl decides that every block has a key.
- In floats the block sums are added in another order. An output compared
  `exact` is refused, and the refusal says why. `running` refuses one too.
- Like every math step, it comes before the casts. A split after a cast is
  refused, naming where to put it.

## `running(f.o.j.outer, keep=("O", "l"))`: a sum over blocks, kept as it runs

Read: "keep o's sums over the blocks running, in O and l". Each sum becomes a
state, one cell per block:

- What the statement adds beside the sum is the start, stored in the cell
  before a row's first block. With `exp(sink[h]) + reduce_sum(...)` the start
  of `l` is `exp(sink[h])`. A sink is just the start of its state.
- Each block's cell is the cell before it plus the block.
- The statement reads the cell after the row's last block.

All the states of a statement share one walk over the blocks, inside the loops
every state reads. A state that does not vary along a loop inside the walk is
stored once, at that loop's first value. The states are the schedule's own
arrays, `streamed.O`, which `contract` takes.

- isl decides that the blocks of every row come one after another, so each
  cell but the first is stored by the block before it. A sum whose blocks
  have a gap is refused with isl's witness: two first blocks in one row.
- A row with no block stores what is added beside its sums, a sum over
  nothing being 0, in a statement of its own.
- Over the reals the last cell holds the start plus every block, from the
  row's first block to its last (lanky's `running_sum_between`, proved once
  with Mathlib). The row is proved by Lean with Mathlib, and tested on drawn
  inputs without it.
- isl decides the states' in-bounds and distinct-writes facts.

`running(f.o.j, keep=...)` keeps the sums over the keys themselves running,
one cell per key: a scan.

## `offset(f.s, by=running_max, keep="m")`: the running maximum, out of the exponentials

Read: "offset the scores s by their running max, kept in m". Each running
state's block must add `exp(x) * f`, with `x` reading `s` and `f` not. The
step keeps the running maximum `m` of `x`:

- `m` starts at the exponent of the states' start (`sink[h]`). A softmax with
  no start, `reduce_sum(exp(s) * v) / reduce_sum(exp(s))`, needs no change to
  its math: `m` then starts at the largest `x` of the row's first block.
  Starts that differ start `m` at the larger.
- After each block, `m` moves to the largest `x` in it, `fmax(m, reduce_max(...))`.
- Each state is kept scaled by `exp(-m)`. Its start becomes the factor beside
  the exponential (`1` for `l`, `0` for `O`), or `exp(x0 - m)` times it when
  `m` starts elsewhere, and each block rescales what came before by
  `exp(m_old - m_new)`.

The output must read the states as a ratio, where the common factor cancels,
or through their log: a log-sum-exp, `log(exp(z) + reduce_sum(exp(s)))`,
becomes `m + log(l)`.

- Over the reals this holds for every offset, since a running sum rescaled at
  each step by any `r[t]` with `r[t] * w[t] == w[t + 1]` is the running sum
  times its last scale (lanky's `rescaled_running_sum_between`, proved once
  with Mathlib). The scale cancels in a ratio and comes out of a log
  (`log_of_a_product`). So the running maximum needs no reason of its own.
  It is a schedule's choice, and only the float range depends on it: every
  weight of a block is then at most one. The row of an output read as a ratio
  is proved by Lean with Mathlib; the row of one read through a log is tested
  on drawn inputs.
- The ratio or the log is read off the term the step left.
- Refused, each with the reason: a block that reads `s` outside one
  exponential; an output that reads the states otherwise than as a ratio or
  through a log; `offset` before `running`.

## What is proved, what stays tested, and why

Each step's equality is a claim Lean is asked, one part per piece of the
output's statement: for every instance of it (and, after `running`, its row's
first block), what it stores after the step equals what it stored before, over
the reals. The hypotheses are the program's own store equations, each
statement's `all(A[cell] == what it stores for its loops if where it runs)`,
and the library fact the row applies, restated as Lean proved it. The step
writes the part's script: the fact applied once per state, its premises the
store equations at the row, and the blocks' conditions matched by `omega`.
Nothing unfolds a recurrence. The sets a step builds are isl's, so the parts
state them in isl's own text; whatever the row needs of them (that a key lands
in a listed block, that a row's blocks run from its first to its last), Lean
shows again from that text, so a wrong set leaves the row unproved and never
proves it wrongly. On `examples/attention.py`, with Lean and Mathlib, the three
rows read `proved`; without Lean they are tested on drawn inputs.

What stays tested, and why:

- the compiled schedule against the native kernel, and the traced term against
  the body: compiled floats and Python are tested by nature;
- a row whose sets isl states with an existential, or bounds only in pieces
  (every fifth key in blocks of four: the last block with a key depends on the
  remainder of the size), which a sum's range is not read from; the row says
  which set or sum;
- the row of an output read through a log (a log-sum-exp), and the row of a
  statement with a row that has no block, which are not stated for Lean yet;
- with a lanky that takes no script on a part (0.6.0), every row, which says
  so.

isl decides the index conditions: blocks with a key, consecutive blocks, the
states' bounds and distinct writes, and the no-clobber of a contraction.

## The scores, the kernel's own

A body-level declaration `s: Arr[...]` declares the scores the kernel's own
local array (the older parameter form `s: Scratch[...]` is deprecated): the body
writes and reads them, and no caller passes them. A native call makes the array;
the term keeps it with the arrays the kernel makes, so a compiled schedule
declares it and the run compares the output alone; and the kernel owes that
every cell it reads was written before (a read of a local array that no earlier
write precedes is refuted, with the read). With the scores the kernel's own,
two existing casts keep them one row at a time:

```python
schedule.fuse(f.s.i, f.o.i)                          # each row's scores, then its walk
        .contract(f.s, lambda b, h, i, j: (h, j % W))  # one row of scores per head
```

isl decides both, as for any fusion and contraction. Fusing the scores' block
loop with the walk's (`split(f.s.j, B)`, `fuse(f.s.j.outer, f.o.j.outer)`),
which would keep one block, is refused by the fusion's dependence check for
now, so a row is kept.

With no start, `m` starts at the largest exponent of the row's first block,
and that block's step copies it, `m[t + 1] = m[t]`, instead of taking the
maximum again. Over the reals any offset is exact, so the row's reason is
unchanged.

The weights `exp(s - m)` are still computed once for `l` and once per output
column for `O`.

## Decode, and the merge of partial states

A decode step is one query row per head against a long key axis. The same
three steps derive its walk, with the keys in blocks of `BLOCK`:

```python
Schedule(decode).split(decode.o.j, BLOCK).running(decode.o.j.outer, keep=("O", "l"))
                .offset(decode.s, by=running_max, keep="m")
```

That is FlashAttention's walk: one running state per row, kept at the running
maximum, the blocks added in order. Split-K proper keeps a partial state per
part of the keys and merges the parts, by a tree or on threads; the step that
does so is not written yet.

The merge it would rest on is a library fact of lanky's, usable on its own:
`lanky.known.merged_state` (rescale each partial state by
`exp(its peak - the merged peak)` and add; a part's keys past `n` are not
there, so a part may end in a masked tail), with `merge_is_associative`,
`merge_is_commutative` and `merge_with_nothing` (a state of no keys is any
peak with mass and numerator 0), and `merged_parts` over any number of parts,
each proved with Mathlib. No row of loopty cites them yet.

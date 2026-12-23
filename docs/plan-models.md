# Models of shared memory

Loopty saves memory by using it again. Two buffers of a pipeline get the same bytes,
a ring keeps the last three rows, a stream fills a slot that an earlier chunk has
left. Each of these goes wrong in the same way: something is overwritten while
somebody still needs it.

A model writes a plan down as a list of steps. Each step waits for some others,
reads cells and writes cells. A model checker then tries every order that the waits
allow. This page lists what was checked, for which sizes, and what was not.

## An example

A work group of four items keeps one row in local memory and writes it back in
reverse. With `n = 3` rows its model has 30 steps. Three of them are

```text
item 0: fill.S0[0, 0]      writes buf_window[0]
barrier 2                  waits for all four items
item 0: consume.S0[0, 0]   reads buf_window[3], and must find what fill.S0[0, 3] wrote
```

Take the barrier out, and item 0 may read cell 3 before item 3 has filled it. The
checker shows the steps that lead there.

## Where a model comes from

[`plan_models.py`](../verified/plan_models.py) reads the plan that Loopty made. No
model is written by hand.

| Model | Made from |
| --- | --- |
| Work group | the order of instructions and barriers that code is generated from, and the addresses in those instructions |
| Arena | the offsets and intervals of `Pipeline.plan_arena`, and the stages in the order the pipeline runs them |
| Stream | the chunks of `partition_chunks`, and the commands, waits and slots that `OutOfCoreStream` asks for when it runs on queues that only write them down |
| Ring | the kernel's term before and after `Schedule.ring_buffer` |

The value a read must find comes from the same program with memory of its own for
every array. [`Steps.tla`](../verified/Steps.tla) says what a step does. It is the
same short file for all models.

## What is checked

Two questions are asked separately.

- **Safety.** Every read finds the right value (`RightReads`). Two steps that can
  run at the same time never touch one cell when one of them writes it (`NoRace`).
- **Progress.** All steps finish (`Finishes`), if a step that stays ready is run at
  some point.

[TLC](https://lamport.azurewebsites.net/tla/tools.html) 1.7.4 checks both in CI,
for these plans and sizes only:

| Plan | Size | Steps | States |
| --- | --- | --- | --- |
| One group reverses rows, 4 items | 3 rows | 30 | 97 |
| The same, 2 rows to a group | 3 rows, first group | 20 | 65 |
| Two scratch windows, each with its own cells | `n = m = 2`, 1 item | 7 | 8 |
| A pipeline with a loop, 4 buffers | 3 cells, 2 rounds | 36 | 37 |
| A three-point stencil in chunks of 2, halo 1 | 10 cells, 2 slots | 40 | 217 |
| A window of 3 rows as a ring | 2 rows of 6 | 20 | 21 |
| The same as shift registers | 2 rows of 6 | 50 | 51 |

A checker that never complains is worth nothing, so each of these errors is planted
in the plan, and TLC has to find it:

| Planted error | What fails |
| --- | --- |
| The barrier between write and read is removed | safety |
| The barrier before the row is reused is removed | safety |
| One item never reaches a barrier | progress |
| Two scratch windows share a cell | safety |
| Two live buffers of an arena overlap | safety |
| A buffer is given up one stage early | safety |
| The halo is one cell short, on the left or on the right | safety |
| A copy into a slot does not wait for the slot's last user | safety |
| A copy waits for the computation that needs it | progress |
| The ring is one slot short | safety |

The two progress errors are added to the model's waits. The others are changes to
the plan, or to the engine that runs it.

The models also found four wrong plans that Loopty itself makes: `alias_scratchpads` on two
windows in a loop
([#772](https://github.com/xywei/loopty/issues/772)), a register ring in a nested
loop ([#762](https://github.com/xywei/loopty/issues/762)), an arena buffer that
starts as zeros ([#801](https://github.com/xywei/loopty/issues/801)), and one that a
loop fills row by row ([#802](https://github.com/xywei/loopty/issues/802)).
`plan_arena` now makes right plans for the last two.

## What is proved for all sizes

[`Storage.lean`](../verified/Storage.lean) proves the arguments in Lean, without
Mathlib and with Lean's own axioms only.

- **Arena** (`arena_reads`). If buffers whose intervals meet share no byte, every
  access lies in its buffer's interval, and so does every write between a value and
  its read, then each read finds what it finds in separate memory. Without loops the
  last condition follows from the others (`arena_reads_in_order`). In a loop it does
  not, and that is how #802 went wrong.
- **Ring** (`ring_reads`, `ring_too_short`). A ring of `w` slots holds the last `w`
  values, and the one before is gone. Register `d` holds the value from `d` rounds ago
  (`registers_read`).
- **Chunks** (`one_chunk`, `halo_holds`, `halo_too_short`). Each cell belongs to one
  chunk. A halo as wide as the stencil is enough, and one that is narrower on the left
  is not.
- **Stream** (`slot_is_free`, `no_cycle`). With the engine's waits, a slot is free
  when a later chunk uses it, and no step waits for itself. This holds for any number
  of chunks and slots.
- **Barriers** (`exchange_reads`, `exchange_goes_on`). In a group that writes its own
  slots, waits, reads any slot, waits, and repeats, each read finds the value of its
  own round. This holds for any number of items and rounds, in every interleaving.
- **Progress** (`some_step_is_ready`). Steps that wait only for steps of a smaller
  rank never get stuck.

These are theorems about definitions in that file. That a plan of Loopty fits the
definitions is not proved. A test checks that the engine asks for the four waits that
the stream proof uses.

## What is not covered

- **Other plans and sizes.** A passing model says nothing about another size. A
  schedule step does not run the checker.
- **The analysis behind a plan.** A model shows that one plan is right or wrong. It
  does not show that `plan_arena`, `alias_scratchpads` or `ring_buffer` always makes a
  right one.
- **The halo of your kernel.** `partition_chunks` takes the halo you give it and does
  not compare it with what the kernel reads.
- **Generated code.** The arena's model runs the stages in Python's order and trusts
  the emitted C to use the planned offsets.
- **Global memory** in a work group, more than one launch, sums that the backend
  splits into steps of its own, and subscripts that read data. `plan_models.py`
  refuses the last three. It leaves out accesses to global memory.
- **Streaming on CUDA**, with pinned memory, with `zero_outputs`, with an output sink,
  with irregular halos, or with slots that grow during the run.
- **The hardware.** The models assume that a barrier makes earlier writes visible to
  the group, that a queue runs its commands in order, and that an event is done when
  its command is.

## Run it

```bash
python verified/plan_models.py models
cd models
java -cp /path/to/tla2tools.jar tlc2.TLC -deadlock -config Arena.safety.cfg Arena
java -cp /path/to/tla2tools.jar tlc2.TLC -deadlock -config Arena.progress.cfg Arena
```

`-deadlock` turns off TLC's own check for a stop, so that the first run answers only
the question of safety. The tests in
[`test_plan_models.py`](../tests/test_plan_models.py) explore every model in Python as
well. They run TLC when `LOOPTY_TLC_JAR` names the jar.

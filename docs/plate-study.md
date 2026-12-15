# How much work is one global check worth?

[Cool a hot plate](step-52.md) finds the first **observed** time a plate
is cool enough. If we check every eight ticks and get a positive result
at tick 40, when did it actually cross? The answer matters when the
crossing time itself is the quantity we want to estimate.

This study asks how to recover that exact tick while reducing the number
of times all workers must agree on a result. It reports two costs that can
move in opposite directions. A **check** combines the workers’ summaries
into one decision. An **extra tick** is a full grid update performed past
the crossing or repeated to locate it. A third cost, scanning local grids,
distinguishes two algorithms with identical communication counts.

## What survived a fresh test?

We chose a maximum interval of four ticks for adaptive replay on a
12-case pilot. Then we found a numerical bug on the first randomized
set, repaired the update and repeated the experiment. We kept the
interval fixed and ran a **second set of 24 previously unused fields**.

| Comparator on fresh fields | Median paired speedup of adaptive replay | 95% bootstrap interval | Faster on |
| --- | ---: | ---: | ---: |
| Check every tick | 1.137× | 1.116–1.141× | 24/24 |
| Fixed four-tick replay | 1.045× | 1.020–1.066× | 24/24 |
| Four-tick local history | 1.159× | 1.149–1.178× | 24/24 |

All exact methods recovered all 24 crossing ticks. Sampling every fourth
tick without recovery reported the wrong tick on **15 of 24**. It is
excluded from the timing comparisons. The adaptive method needed
486 global decisions and 16 replay ticks in total. The fixed replay
method needed 483 decisions and 72 replay ticks. The adaptive benefit
here comes from reducing repeated work, even though the fixed method
made three fewer decisions.

These are single-CPU times with two logical strips. The checks count
opportunities for communication. They do not measure a network.
Use the pilot below to see how the preferred policy changes when
you add a hypothetical delay to each decision. The delay is a sensitivity
parameter. The model adds it to the measured median, with no overlap.

<div id="study" class="application"></div>

For a 512 × 512 grid with two hot patches and a 6° target, the first
crossing was tick 120. With a cap of 64, adaptive replay took 129.18 ms
and five decisions. Fixed replay took 211.08 ms and eight decisions.
Checking every tick took 145.00 ms. A large check interval can make
the calculation slower even as it reduces communication.

## The counterexample that changed the kernel

Five of the first 24 randomized fields violated the premise of this
experiment on the first update. A flat patch at `61.8899362418794`
rose to `61.889936241879404`. A left-to-right sum of four times the
center and four neighbors can round above the old maximum. The
difference is one representable increment. A monotonicity proof
cannot simply ignore that increment.

The [corrected implementation](../examples/steps/step_52.py) first averages
opposite neighbors, then averages those two values, then averages
the result with the center. To see why this works, let `M` be the maximum.
In correctly rounded binary arithmetic a pair sum of nonnegative
values at most `M` cannot exceed `M + M`. Doubling is exact with enough
headroom, and halving that doubled value returns `M`. Rounding is
monotone, so each pair average is at most `M`. Composing three such
levels preserves the bound. The input check reserves headroom for
doubling. This reasoning assumes preserved grouping, ordinary IEEE
rounding and gradual underflow. Reassociation by a fast-math backend
would require a fresh check.

The [regression test](../tests/test_plate_crossing.py) reconstructs the old
failure on fields 0, 7, 11, 13 and 18, then checks the compiled replacement
against NumPy on all 24. The change also updates the checkpoint key.
Restart a run from the original field if its checkpoint predates the fix.

## A worked counterexample

The tutorial starts with a 17 × 29 grid and a 3 × 3 patch at +80°.
With a +12° target, the first crossing is tick 36. These counts follow
from the algorithms and are checked in the [tests](../tests/test_plate_crossing.py).
They exclude the common observation at tick zero.

| Policy | Reported tick | Checks | Full-grid scans | Grid updates | Extra ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every tick | 36 | 36 | 36 | 36 | 0 |
| Sample every eight | 40 | 5 | 5 | 40 | 4 |
| Every eight with replay | 36 | 8 | 8 | 47 | 11 |
| Every eight with local histories | 36 | 5 | 40 | 40 | 4 |

Periodic replay saves tick 32, the last hot checkpoint. After observing
a cool plate at 40, replay four ticks from 32 to test 36. It is cool.
Replay two ticks from 32 to test 34. It is hot. Advance one tick from
34 to test 35. It is hot. This identifies tick 36 with seven replay
updates. The local histories method spends 32 more scans than replay
but saves seven updates and three decisions.

## Why one number per worker can suffice

Let `P(t)` be the maximum temperature above the bath at tick `t`. The
update gives the center weight 1/2 and each of four neighbors weight
1/8. With nonnegative inputs, zero boundary values and no heater, each
new value lies between zero and the old maximum. In exact arithmetic
`P(t + 1) ≤ P(t)`. Consequently for target `g`, the ticks satisfying
`P(t) > g` form a prefix. Equality counts as cool.

Consider a block from a known hot tick `L` through tick `H`. On each
strip, start a counter at `L`. When any local value exceeds `g`, replace
the counter with the current tick. At the block boundary combine counters
by taking their maximum `b`.

- If `b = H`, at least one point is still hot. Start another block.
- Otherwise `b + 1` is the first cool tick. Some point was hot at `b`
  and every point was cool on every subsequent tick in the block.

The proof only needs the **global** prefix property. An individual
strip can heat up as its neighbor cools. Storing the first locally cool
tick and taking the largest of those ticks can therefore give a wrong
answer. Each strip records its most recent violation instead. The
adaptive version also supplies its current local peak. Both fields can
be combined by one componentwise maximum operation.

## Choosing when to ask

The [experiment](../benchmarks/plate_crossing.py) compares six policies
using the same prepared CPU kernel and the same starting grid.

| JSON method | Decision interval | Information retained |
| --- | --- | --- |
| `every` | One tick | Current peak |
| `sample` | Fixed | Current peak, approximate crossing only |
| `periodic-replay` | Fixed | Last hot grid for bisection |
| `adaptive-replay` | Predicted | Last hot grid for bisection |
| `batched-local` | Fixed | Last local violation on each strip |
| `adaptive-local` | Predicted | Last local violations and current peaks |

A periodic interval of `k` can overshoot by at most `k − 1` ticks.
Bisection of a bracket of width `k` needs at most `ceil(log₂ k)` extra
decisions. Its replay work is at most `k − 1` ticks. At each subdivision
of width `w` we spend `floor(w/2)` updates, then retain a bracket of
width at most `ceil(w/2)`. Induction gives the bound. The local method
has the same overshoot bound and zero replay. Recovering the actual
temperature **array** at the crossing would require additional storage
or replay. The benchmark returns the tick alone.

The adaptive policies begin with one tick. After a hot observation,
fit a line through the last two reciprocal peaks and extrapolate to
`1/g`. For peaks `A > B > g > 0` separated by `w` ticks the next width
before rounding is

```text
w × (B − g) × A / (g × (A − B))
```

Round to the nearest tick and clamp to the interval from one through
the chosen cap. If the peak is flat or the target is zero, double the
last interval up to the cap. At the horizon shorten the final interval.
The predictor is a heuristic. A second hot spot can take over, changing
the slope abruptly. The bracket or last-violation argument establishes
the answer independently of the prediction.

## Reproduce the comparison

Run from a checkout with Loopty, Lanky, NumPy and a C compiler installed.

```sh
python -m benchmarks.plate_crossing --sizes 128 512 --thresholds 24 12 6 \
  --intervals 4 16 64 --steps 512 --repeat 7 --output plate.json
python -m benchmarks.plate_holdout --seed 780451 --output discovery.json
python -m benchmarks.plate_holdout --seed 215512 --output confirmation.json
```

`center` uses a central 3 × 3 patch at +80°. `two` adds a 5 × 5 patch
at +48° centered a quarter of the way along each axis. Initial heat is
localized, so increasing grid size also increases the distance to the
bath. These are discrete problem instances. They do not model refinement
of one plate at fixed physical dimensions.

Each result gives the size, case, threshold, reference tick and policy
rows. A null crossing means the target was never met by the limit.
`ticks` counts full-grid updates including `replay`, and `extra_ticks`
subtracts the reference tick or the horizon if censored. `scans` counts
full-grid equivalents, so examining two half grids once counts as one.
`checks` counts decisions *after* the common initial observation.
`samples_ns` records the individual warm elapsed times and `median_ns`
their median. Timed runs include the Python driver, stencil calls and
local reductions. Compilation, buffer preparation, resetting the grid,
the reference and validation are outside the timer. A seeded shuffle
changes method order each round, with one untimed warm-up per policy.

Compare methods within a single problem. Exclude `sample` from exact
methods even when the crossing happens to align with a sample. An exact
row is on the two-cost **Pareto frontier** if no other exact row uses
both at most as many decisions and at most as many extra updates with
at least one strict improvement. Consult scans and time too. A method
that wins on this frontier can lose when scans cost more than updates.

For a simple sensitivity calculation, suppose policy B takes an extra
`D` nanoseconds on the CPU and saves `C > 0` decisions compared with A.
The two estimates break even at an added delay of `D / C` nanoseconds
per decision, assuming equal delay and no overlap. This calculation
cannot predict an actual cluster time without measuring halo traffic,
collective latency, overlap and load imbalance.

## How the comparison was chosen

The pilot crossed two grid sizes, two initial patterns and three targets.
We ranked exact settings by the median of their per-case speedups over
checking every tick. On the original implementation the best setting
was adaptive replay capped at four ticks (1.132×). The [recorded pilot](plate-study.json)
uses the corrected arithmetic. The choice remained fixed throughout.

The [randomized generator and analysis](../benchmarks/plate_holdout.py)
put one to five rectangular patches on each 128 × 128 grid. Side lengths
range from two to six cells. Initial excess temperatures are sampled
from 40 to 90 degrees and thresholds from 8 to 25. The patches can overlap
or lie next to the boundary. We report all 24 fields from each seed.
The original randomized set informed the numerical fix. Only the second
seed enters the comparison table above.

For each field divide the comparator's seven-run median by the adaptive
method's seven-run median. Report the median of those 24 paired ratios.
The percentile intervals resample **whole fields** with replacement
10,000 times (seed 5204). They characterize this generator and host.
They do not capture variation across devices or all physical plates.
The host used one native thread on an AVX CPU with no GPU processing.
The largest sine-transform discrepancy across the 48 randomized fields
at the checked endpoints was below 3.7 × 10⁻¹⁴.

## Independent checks and scope

A full-grid NumPy recurrence checks each compiled grid through the first
crossing or horizon. All exact policies must recover the same discrete
tick. The approximate policy must recover the first scheduled observation
at or after it. The code also detects a rising floating-point reference
peak on the checked prefix. The comparisons exercise the generated inputs and the chosen arithmetic
order. Other backends may round close decisions differently.

On grids up to 128 × 128 a second calculation uses the zero boundary
conditions to diagonalize the update. For an `h × w` grid including
the rim, sine modes `p = 1, …, h − 2` and `q = 1, …, w − 2` have factors

```text
λ(p,q) = 1/2 + cos(πp/(h−1))/4 + cos(πq/(w−1))/4.
```

Each shifted pair of sines sums to twice the original sine times the
cosine of its phase increment. Thus a mode advances by multiplying its
coefficient by `λ`. The check takes sine transforms of the initial grid
via odd extensions and FFTs, multiplies each mode by `λᵗ` and inverts
once at the reference tick or horizon. It reports the maximum absolute
discrepancy against the recurrence, using absolute and relative
tolerances of `10⁻¹¹`. This checks the entire field by an independent
numerical route. It does not validate a physical material or the mapping
between ticks and seconds.

The benchmark runs on one CPU with two logical strips. All methods use
three reusable buffers. The replay checkpoint is an in-memory grid,
separate from the tutorial’s durable restart file. The measured times
include no network, device transfer or disk I/O. Counting fewer global
decisions leaves neighbor exchanges necessary each tick in a distributed
stencil.

## Research context

[Protocol-free asynchronous iterations termination](https://www.sciencedirect.com/science/article/pii/S0965997819311123)
studies detecting convergence when workers can hold inconsistent iterates.
Here all strips refer to the same discrete tick and exchange old values
before advancing. Only the stopping decision can be delayed.
[Wang, Moin and Iaccarino’s dynamic checkpointing study](https://web.mit.edu/qiqi/www/paper/checkpointing.pdf)
examines recomputation for adjoint calculations with an unknown step
count. Here a single saved state suffices to search one crossing bracket.
The comparison establishes neither optimal scheduling across all possible
policies nor a new convergence criterion.

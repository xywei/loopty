# Benchmarks

Drivers that time a demo's kernels against the code they are written after,
and check that the two compute the same thing. They are not tests: their
numbers describe the machine that ran them, which is why no transcript of one
is kept in the repository, and CI runs none of them.

## l2p.py

sumpy's L2P for the 2-D Laplace kernel, `examples/l2p.py`, three ways on one
tree, one set of coefficients and one device:

- sumpy's own `E2PFromSingleBox(...).get_optimized_kernel()`, which needs
  sumpy and the loopy it is written for (loopy main, on namedisl), so it runs
  in an environment of its own;
- the same algorithm written directly in plain loopy, as a kernel author
  would (loopy #970's L2P microkernel with the Laplace step put back), with
  variants that make loopty's choices, so that each cost can be told apart:
  `global` keeps every box's triangle whole, as `fused` does, and `inline`
  computes the target's scaled offsets `x` and `y` inside the sum, at every
  term, as loopty's code of the example did before it computed them once per
  target (#270). On the C target it is built with the flags loopty builds its kernels with,
  `-fwrapv` beside loopy's own, which changes the code GCC makes; `--no-wrapv`
  builds it with loopy's flags alone;
- loopty's schedules of the example, written out at the order asked for,
  lowered by loopty and called as the loopy kernel they are: `fused`, which
  keeps every box's triangle in the array the program makes, and
  `windowed`, which keeps one box's in a window, as plain loopy's temporary
  of the box does (`unrolled` and `unrolled_windowed` unroll the triangle's
  loops).

```console
$ python benchmarks/l2p.py inputs --order 10 --level 6 --out in.npz
$ python benchmarks/l2p.py loopty --inputs in.npz --target c --variant unrolled --save loopty.npz
$ python benchmarks/l2p.py loopy --inputs in.npz --target c --variant unrolled --save loopy.npz
$ PYOPENCL_CTX=0 python benchmarks/l2p.py sumpy --inputs in.npz --save sumpy.npz
$ python benchmarks/l2p.py compare in.npz loopty.npz loopy.npz sumpy.npz
```

Each run prints one JSON record: the device (platform, device, driver), the
versions that compiled it, the flags the C kernel was built with, the time of the
first call (code generation and compilation, in fresh caches with `--cold`),
and the median, minimum and maximum of the timed calls after the untimed ones.
`compare` gives the largest difference between every two potentials and to
the direct sum. `example` and `record` write what `examples/l2p.py`'s
`upstream` row compares with: sumpy's own potential on the example's inputs,
`examples/l2p_sumpy.json`. The module docstring has the details.

## size_generic_calls.py

What a compiled C call costs at a set of argument sizes it has not seen,
beside a call at sizes it has. A workload whose sizes depend on its input (an
iteration on an active set that shrinks every step, rows whose lengths the
data decides) calls each kernel at many sizes, most of them once. Five small
kernels stand for it: a Newton step on an active set, a larger step of the
same kind with twelve sums through two levels of index arrays, a gathered row
sum through ragged columns, a program of two kernels joined by an array it
makes, and an elementwise kernel with nothing checked by value.

```console
$ python benchmarks/size_generic_calls.py build
$ python benchmarks/size_generic_calls.py calls --sizes 60 --repeat 50 --breakdown
$ python benchmarks/size_generic_calls.py calls --sizes 60 --profile prof/
```

`build` times the imports and each kernel's schedule and `compiled()` in one
process. `calls` builds each kernel and times four stages: `steady` (one
size, the same arrays), `fresh` (the same size, new arrays), `sweep` (new
sizes, each called once) and `revisit` (the same sizes again); `sweep`
against `revisit` is what a new size costs. `--breakdown` sums the time
inside each phase of a call by stage, and `--profile` writes a cProfile file
per kernel and stage. Each run prints one JSON record.

## egraph_search.py

Compare [optional rewrite search](../docs/egraphs.md) on a row sum reused
across 16 columns and a quadratic polynomial evaluated at each element.
Use the development environment from that guide. Pin the process to one
quiet core and set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Keep the
platform file private because it identifies the machine.

```sh
python -c 'from loopty.platform import measure; measure(quick=True).save("profile.json")'
python benchmarks/egraph_search.py --budget 4 --platform profile.json
python benchmarks/egraph_search.py --budget 4 --platform profile.json --reverse
```

Each line of JSON describes one search, including all measured recipes,
first calls, warm timing distributions, maximum errors, evidence, discarded
candidates and candidates left out by the budget. The elapsed seconds include
the entire search. A first call can use compiled code cached by an earlier
search. Alternate the order of the modes to see whether the choice persists.

| Mode | Candidates | Ranking before timing |
| --- | --- | --- |
| source | Original only | None |
| existing | Original and splits by 4, 8 and 16 | Platform if supplied |
| tree | Also replay the extracted expression and enumerate storage choices | Enumeration order |
| ranked | Same alternatives as tree | Measured platform |

The budget includes the original. With no platform, the driver omits ranked.
The graph uses tree extraction in both rewrite modes. Platform ranking acts
on the replayed schedules. A quick profile may leave individual operator
costs unresolved. Use a full profile for deployment decisions.

The default timing inputs have 32,768 rows. A separate eight-row fixture
checks accuracy against the original high-precision reference at a relative
tolerance of 1e-12. Seed 17 fixes the inputs and timing shuffle. These checks
do not prove a uniform error bound. Report repeated warm medians together
with search costs, failures and how often the selected recipe changed.

Add `--reduction` to include `weighted_rows`, a sum over 16 columns that
exposes a reusable vector of weights after factoring. The source, rewrite
and precomputed versions are also checked against a NumPy matrix-vector
product in [the workload test](../tests/test_egraph_workload.py). When a
rewrite is available, search reserves its plain form after the baseline,
then tries different storage and scheduling families before repeats.

Add `--gaussian` for a repeated exponential with a permuted column index.
For a matched comparison of either reduction at different widths, run
each command again with `--reverse`.

```sh
for kernel in weighted_rows gaussian; do
  for width in 4 16 64; do
    python benchmarks/egraph_search.py --only "$kernel" --columns "$width" --budget 4 --platform profile.json
  done
done
```

## Two-pass tensor contraction

Run `python benchmarks/sum_factorization.py` to compare two compiled
implementations of A U Bᵀ against NumPy. The explicit `two_passes` claim
and `keep=("V",)` instruct Loopty to store U Bᵀ. For A of shape (m, n)
and U and B of shape (n, m), this changes m²n² summands to 2mn² and
requires n² temporary cells. The script checks the resulting obligations.
Scalar equality saturation does not discover this algorithm automatically.

Run the following commands with the development Lanky library that includes
`lanky.known.two_passes`. The first asks the contraction provider to find the
decomposition. The second compares tree and greedy DAG extraction with a
separate in-memory cache per mode. Each iteration still runs the checks.

```sh
python benchmarks/sum_factorization.py --search --size 64
python benchmarks/egraph_search.py --only weighted_rows --budget 4 --dag --repeat-search 3
```

## Gaussian pair interactions and placement

```sh
python benchmarks/gaussian_pair_rewrite.py --elements 4096
PYOPENCL_CTX=0:0 python benchmarks/gaussian_pair_rewrite.py --device opencl --elements 4096
python benchmarks/placement_search.py --only weighted_rows --rows 4096 --columns 16 --tile 8
python benchmarks/placement_search.py --only pairs --rows 4096 --columns 3 --tile 8
```

Select the actual FP64 OpenCL device in `PYOPENCL_CTX`. Each Gaussian
pair run compares a direct two-density quadrature, a hand-selected table,
the replayed algebraic rewrite and their combination. Periodic neighbors
are sampled with replacement. OpenCL table fill and consumption use two
kernels in the same in-order queue. Wall times include the fill and
synchronization on resident data. Every variant is checked against NumPy at
the requested sizes. OpenCL reports no ledger strength for the two-stage
comparison. C also checks the ledger on a separate fixture.

The C placement driver checks table allocation, effective storage and lifetime
facts and agreement with NumPy before timing whole-table precomputation,
substitution and tiled consumption. Add `--check-only` to either driver to
skip warm measurements.

## Guarded layer potential

Run `python benchmarks/layer_rewrite.py --panels 30` with the development
dependencies. The single-layer QBX example has nested reductions, complex
division and nonzero conditions outside scalar search. The report records
whether a scalar proposal exists and compares the source with four explicit
alternatives under the same evidence gate. The accuracy fixture has three
targets and three sources. Timing uses the full starfish at the requested
panel count.

## Automatic Gaussian pair placement

```sh
python benchmarks/gaussian_pair_search.py --budgets 4 6 --platform profile.json
```

This compares automatic storage choices on the same two-density pair
kernel. Existing search uses the profile with no scalar rewrite. Tree
adds factoring and takes choices in enumeration order. Work adds factoring
and ranks choices by relative computation and memory accesses without a
profile. Ranked uses factoring and the measured profile. Omit the profile
to skip ranked and run existing search in enumeration order. Search order
reverses on alternate budgets. Each JSON line records one search including
elapsed time, measured recipes, errors, evidence and budget exclusions.
The reported error uses a separate five-element fixture.

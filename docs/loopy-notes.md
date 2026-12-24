# Notes on loopy and islpy

Thirty-six interactions with loopty's dependencies that cost real debugging
time, each with the local workaround and the reason it is local. No upstream
issues were filed: these are notes so that the next person meets the answer
instead of the symptom.

Versions these were observed against: loopy 2025.2, islpy 2025.2.5, codepy as
pinned by loopy, on CPython 3.13. loopty also runs on loopy's main branch,
whose domains are namedisl sets; what changes there is in
[loopy-main.md](loopy-main.md).

## 1. The C target's host wrapper and device signature disagree about arguments

**Symptom.** A kernel with a value argument that occurs only in another
argument's *shape* segfaults when it is called. No diagnostic, no Python
traceback: the process dies inside the compiled code.

**Cause.** loopy's C target generates the device function's signature from the
names the kernel body actually needs, and the host wrapper's call from every
argument the kernel has. A `ValueArg` that appears only in a shape is in the
second list and not in the first, so the wrapper passes one more argument than
the function takes and every subsequent argument lands in the wrong register.

**Local fix.** `lower._used_names` collects the names the generated code
mentions (domain parameters, and variables in instructions), and `_arguments`
declares only those as value arguments. Arrays whose shape mentions an
undeclared name are then declared with `shape=None`. A dense array of several
axes gets explicit row-major strides where their values are available, and
automatic strides from the caller's buffer on the remaining axes. For a
non-affine extent such as `n*m`, a reflected loop bound supplies the shape
when it is already a device argument. At the call, a product extent is checked
against the other arguments that determine its factors.

**What that costs.** loopy no longer checks the shape of those arrays, and
loopty does not check it either, so a wrongly sized array is undefined
behaviour rather than an error. The ragged flat buffers and `x` in the spmv demo
are in that position. Checking shapes at the executor boundary would close it.

**The other instance (2026-09-19).** An *array* parameter the body never reads
or writes has the same effect: it is in the host wrapper's call and not in the
device function's signature, so every argument after it lands one register
early. Observed as `y[i] = 1.0` with an unused `x` returning all zeros and the
process dying with `double free or corruption` at exit. Value arguments could be
dodged by declaring only the used ones; an unused array cannot be dropped the
same way without also changing how the sizes it determines reach the kernel, so
`lower.py` refuses such a term with a `LoweringError` naming the parameter. A
parameter that only exists to determine a size has to be read somewhere, or
the size has to come from an array that is.

An explicit scalar can likewise be used only during a contract check. The
in-process C target declares each entry point with the argument order loopy's
C executor passes through ctypes. This keeps subsequent scalars and pointers
in their correct positions even when the generated instructions omit a scalar.

## 2. `pow` without `math.h` on the C target

**Symptom.** `r2 ** -0.5` in a kernel body produces C that calls `pow` without
including `math.h`, and gcc refuses the generated file.

**Cause.** loopy emits the call but does not register `pow` as a target
callable, so the header that declares it is never requested.

**Local fix.** The lowering includes `math.h` itself, in a preamble, whenever
the term has a power loopy writes as a call (note 19), so `x ** -0.5` compiles
now. An elementary function is `loopty.math`'s (`sqrt`, `exp`, `log`, `sin`,
`cos`, `real`, `imag`, `conj`): numpy's on numbers and a call on a term, which
loopy resolves against the target and which does pull in the header.
`examples/p2p.py` calls `sqrt` so. Any other function is declared with
`@library` (`loopty.library`): the symbol each target calls, beside a Python
function that computes it natively, which the interpreter and the promotion
of types read too (note 35).

**Related.** The callee of a `prim.Call` must not be collected as a *used name*,
or `sqrt` is declared as a value argument and loopy refuses the kernel with
"value argument 'sqrt' was not given". `lower._used_names` subtracts callees for
that reason.

## 3. A zero-length array cannot be passed to the C target

**Symptom.** A CSR matrix all of whose rows are empty fails with
`TypeError: expected c_double instead of float`, raised from
`loopy/target/c/c_execution.py`.

**Cause.** The C invoker passes an array argument as a pointer and, for an empty
one, tries to produce a null pointer by calling the pointer type on `0.0`:
`arg_t(0.0) if arg.size == 0 else ...`. `POINTER(c_double)(0.0)` is not a thing.

**Local fix.** `executor._pad_empty_arrays` gives a zero-length array argument
one cell before the call and restores the original afterwards, so the pad is
never mistaken for a result. It is sound exactly because the array is empty: no
index into it is in bounds, so no generated loop can touch the added cell.

**Declared shapes.** Loopy uses their lengths to infer and check size
parameters. Once it has checked the original shape, Loopty supplies ctypes'
typed null pointer, `arg_t()`, at the C call. This also works when a symbolic
`min(n, m)` reaches zero or a CSR kernel has zero rows. The loop domain has
no cells to visit. The zero-row regression checks the result still has shape
`(0,)`.

## 4. Why `islpy<2026.2`, and why CI stays on 3.12 and 3.13

**The pin.** loopy 2025.2 calls two islpy methods that islpy 2026.2 removed:
`Aff.is_equal`, in `simplify_pw_aff` during code generation for a tiled loop
nest, and `BasicMap.is_bijective`, in `map_domain`. With islpy 2026.2.2
installed the whole stencil demo fails with an `AttributeError` raised from
inside loopy. islpy 2026.1 still has both (its `_isl.pyi` lists them, and the
suite passes on it), so `pyproject.toml` carries `islpy>=2025.2.5,<2026.2`
with that reason beside it. The window matters because loopy's main branch
(2026.1, whose domains are namedisl sets) also asks only `islpy>=2025.2.5`: a
project that pins loopy main with islpy 2026.1 can install loopty next to it,
and one islpy serves both loopies ([loopy-main.md](loopy-main.md)). The skew
used to go through `map_domain`; since it became an affine map rewritten by
loopty itself (note 13), nothing in loopty calls `map_domain`, and only the
first method holds the pin.

Metadata cannot say "islpy below 2026.2 only beside loopy 2025.2", so a pair
outside the window, loopy 2025.2 with islpy 2026.2 or later, is refused when
loopty first imports loopy, in words that name the fix, before loopy fails
from inside (`loopty.verify.named.UnsupportedPair`). Drop the ceiling with the loopy
2025.2 side, when a loopy release on namedisl is on PyPI, not before.

**The interpreter range.** Loopty declares `requires-python = ">=3.12,<3.14"`.
The 3.13 ceiling is a choice, not something the dependencies force: islpy
2025.x publishes no CPython 3.14 wheels, but islpy 2026.1, inside the window,
does, and loopy is pure Python. Loopty is not tested on 3.14 yet. CI runs the
suite on 3.12 and 3.13 and checks that pip rejects the wheel on 3.14. A 3.14
leg on islpy 2026.1 is the step that would lift the ceiling; move the
interpreter range and the CI matrix together.

## 5. Two deprecation warnings that are loopy's, not loopty's

The test suite turns `DeprecationWarning` into an error so that one of loopty's
own cannot hide in the noise of a run that compiles C. Two exemptions are listed
in `pyproject.toml` and again in `tests/conftest.py` (the second because a `-W`
on the command line overrides the ini file):

* `'GCCToolchain.copy' is deprecated`. loopy builds its C toolchain with
  codepy's deprecated `Toolchain.copy` inside `CCompiler.__init__`, which
  `ExecutableCTarget.__init__` calls, and loopty's C target once per process
  (note 34). Unreachable from here.
* `Aff.is_equal with implicit conversion of self to PwAff is deprecated`.
  Raised from `simplify_pw_aff` while loopy generates code for a loop whose
  bound is a piecewise affine expression, which a tiled or split loop always
  has. The method from note 4. It is the one that hides: loopy keeps a
  persistent code-generation cache under the user cache directory, and on a
  machine that has generated the kernel before, code generation is skipped and
  the warning never fires. A fresh CI runner has no cache and fails eight tests
  on it. To see what CI sees, run the suite with `XDG_CACHE_HOME` pointed at an
  empty directory. On islpy 2026.1 the suite needs no other exemption.

There used to be a third, `BasicMap.is_bijective with implicit conversion of
self to Map is deprecated`, raised by `lp.map_domain`: it requires an
`isl.BasicMap` and then asks it whether it is bijective. It went with the call
(note 13), and the one test that still calls `map_domain`, to pin that loopy
refuses the diamond, silences it locally.

loopy's code generation for a loop tagged `vec` warns through its own
`loopy.diagnostic.warn`, which is deprecated ("This function is deprecated and
will go away in the future"). No loopty schedule in the suite runs a `vec`
loop; `tests/test_buildable.py` generates code for some, to compare `buildable`
with loopy, and silences that warning there only.

## 6. loopy's own loop-nest choice is not the term's

Not a bug, but the reason `lower_generic` ends by calling `prioritize_loops`.
Given the Jacobi stencil, loopy's scheduler puts the space loop outside the time
loop, which reverses a dependence relative to the body as written. The order the
body was written in is the order the term means, so lowering pins it; any
departure is a schedule, hence a cast, hence checked. `schedule._with_priority`
then *replaces* the priority at each accepted step rather than adding to it,
because `lp.prioritize_loops` accumulates and an interchange would otherwise
contradict the priority set before it.

**A priority is a preference.** loopy nests a kernel's domains as a tree: a
domain that names a loop as a parameter is defined inside that loop, and every
loop it defines runs inside it. A ragged fiber names its row, because the row's
length is read there (`[r, nl_cnt_r] -> { [j] : 0 <= j < nl_cnt_r }`), and a
statement that another statement leaves has its domain cut after the loops
around it (note 10), which then names them too. That nesting is a constraint,
and when the priority disagrees with it loopy warns "Cannot satisfy constraint
that iname 'r_inner' must be nested within 'j_outer'", drops the priority, and
generates a nest of its own choosing. `tile(k.r, k.j, 2, 2)` on a ragged
recurrence `w[r + 1, j] = w[r, j] + val[r, j]` asks for `r_outer j_outer
r_inner j_inner`, which runs the dependence forward, and loopy generated
`r_inner r_outer j_inner j_outer`, which does not: the compiled `w` disagreed
with the body's while every cast fact was `decided`. `interchange(k.j, k.r)` on
the same kernel reaches the same place.

The domains are not the whole of it. loopy also nests a loop inside another
when every instruction in the first is in the second and the second has more
(`find_loop_nest_around_map` in `loopy.schedule`, which both of its schedulers
keep to). A statement loop `k` over a row's cells, with a ragged reduction in
its body, `w[r + 1, k] = w[r, k] + reduce_sum(val[r, j] for j in val.dom[r])`,
shares the domain `{ [r, k] }` with the row, and is still nested in `r`,
because the row length is assigned in `r` and outside `k`. There
`tile(k.r, k.k, 2, 2)` warned the same way, loopy generated `r_inner r_outer
k_inner k_outer`, and the compiled `w` disagreed with the body's.

**Local fix.** `schedule._nest_reason` reads the nesting after each step with
loopy's own `find_loop_nest_around_map` (and the loops those loops are nested
in, in turn) and refuses as unbuildable an order that puts a loop outside a
loop loopy nests it inside, naming the two, why loopy nests one in the other,
and the interchange that would put them right. Buildability is asked of the
schedule as it stands, so a later `interchange(k.r.inner, k.j.outer)` makes the
tiled schedule buildable again, and it runs the tiles in the order that was
checked. Checking loopy's own linearized nest against the order would be the
complete answer, and would cost a scheduling pass per step.

## 7. The single-writer heuristic draws an edge against the body's order

**Symptom.** Two statements that feed each other, one of them across an
iteration of an enclosing loop, lower without complaint and then fail at the
first run with `DependencyCycleFound: S0, S1`. The acoustic update in
`examples/wavefront_acoustic.py` is the case: `S0` reads the pressure `S1` wrote
at the previous time level, and `S1` reads the velocity `S0` wrote at this one.

**Cause.** `lp.make_kernel` applies a heuristic to every instruction whose
`depends_on` is not marked final: it adds a dependence on the only writer of
each variable the instruction reads, wherever in the body that writer is.
`lower_generic` draws `S1 -> S0` from the data, and the heuristic adds
`S0 -> S1` because `S1` is the only writer of the pressure `S0` reads. An
instruction dependence orders two statements within one iteration; the order
across iterations is the loop's, so the added edge is not a dependence at all.

**Local fix.** Each statement's instruction is created with
`depends_on_is_final=True`. `lower_generic` already orders a statement after
every earlier one it could read from, write over, or overwrite the input of,
which is the whole of the order within an iteration, so there is nothing left
for the heuristic to add. One read is the layout's rather than the body's: the
flat index of a ragged access goes through the offsets argument. A kernel that
writes those offsets and reads through them (a scan fused with the product that
uses it) relied on the heuristic for that edge, and without it loopy refuses
the kernel with `VariableAccessNotOrdered`. The access collector every rule
reads, `flow.statement_accesses`, lists `off[r]` after every ragged access,
read or written, whenever the kernel declares the offsets, so the edge is
drawn, in the direction the body gives it, and the schedule checker and the
typing rules see the same read. Offsets the kernel does not declare are the
argument lowering adds, which nothing in the body can write, so there is no
edge to draw for them. The instructions that assign ragged bounds
(`cnt_r_init`) are final too. One reads the counts, or `off[r]` and
`off[r + 1]` when the counts are not a parameter, and it is ordered where the
first statement that needs it is: after every earlier writer of that array and
before every later one. Left to the heuristic, it waited for a later writer as
well, and a ragged loop followed by a statement that rewrites its offsets
became a cycle through the loop, the bound and the rewrite. Because the bound
is computed once, a statement that needs it after that array has been
rewritten would see the old row length, so `lower_generic` refuses that order
with a `LoweringError`. It refuses the same stale length across the iterations
of a loop inside the row that holds both a rewrite of the row's cell and a
statement bounded by it, since the body reads the length where the loop over
the fiber starts, once per iteration of that loop, and the kernel once per
row. The collector lists the bound's read too, on every
statement the bound bounds and over the loops up to its row
(`flow.layout_reads`), so the statement's own instruction is ordered against
writers of the counts as the bound's is, and a cast is checked against it.
`off[r + 1]` is listed only there, where it is read.

## 8. Two instructions cannot share a reduction iname

**Symptom.** Two statements that sum over the same binder with the same domain,
`s[0] = reduce_sum(a[j] for j in a.dom)` and then `s[1] = reduce_sum(b[j] ...)`,
lower without complaint and fail at the first run with
`pytools.graph.CycleError: EnterLoop(iname='j')`. So does a sum over `j`
followed by a loop over `j` that reads it, and two statements whose nested sums
bind `i` and `j` at the same two levels. One statement with two sums over `j`
is fine.

**Cause.** loopy realizes a reduction as an accumulator loop inside its
instruction, and an iname is one loop however many instructions use it. When
the second statement depends on the first (it writes the same array, or reads
what the first wrote), its reduction has to run inside a loop that has to
finish before the second statement may start. When the statements are
independent loopy fuses the two loops, which is why the collision stayed
hidden.

**Local fix.** `_Builder.plan_reductions` lets a reduction keep its binders
only when no other statement has them, as loop variables anywhere in the kernel
or as the binders of an earlier reduction, and gives it fresh inames (`j_0`)
otherwise; within one statement a name is shared only by reductions over the
same domain. A nested reduction's domain
names its enclosing binders as parameters, so a renamed outer binder is renamed
there too, or the inner loop would hang from the other statement's outer one
("Loop 'i' cannot be nested outside 'j_0'"). `Lowering.reduction_inames`
records the names each reduction ends up with, and `Schedule` addresses a
reduction by them.

## 9. Which flags the C target compiles with, and FMA contraction

**What loopy does.** `lp.ExecutableCTarget()` builds a `CCompiler`, which
guesses a codepy toolchain from Python's build configuration and then replaces
its compiler and flags with its own defaults: `gcc -std=c99 -O3 -fPIC`, plus the
kernel's `options.build_options`, appended in that order. So the compiler is
whatever `gcc` is on the path: GCC on Linux, clang on macOS. loopty puts
`-fwrapv` into every kernel's build options on the C target (note 20).

Loopty retains this flag for every C kernel. A result stored as floating
point can still address memory through signed integer expressions. Their
intermediates can exceed the signed range even when the final subscript is in
bounds. The current lowering also relies on wrapping for affine sums and
products that Loopy simplifies in its index type (note 19).

The original timings used the best of 30 calls to the compiled kernel through
Loopy's executor. A four-million-cell periodic stencil took 26.5 ms without the
flag and 30.9 ms with it. A 2000 by 2000 matrix-vector reduction took 6.8 ms
and 7.2 ms respectively. The elementwise scaled sum and guarded backward
difference had the same reported times in both builds. These measurements came
from the setup in [Loopty issue 143](https://github.com/xywei/loopty/issues/143).

**Whether `a * b + c` becomes one fused multiply-add.** GCC's default is
`-ffp-contract=fast` in the GNU dialects and `off` in a standard one such as
`-std=c99`, and on x86-64 it can contract only when told the instruction exists
(`-march` or `-mfma`), which loopy's flags do not. So a stock build on Linux
x86-64 contracts nothing. clang contracts within an expression by default (`-ffp-contract=on`),
and arm64 has FMA in its baseline, so the same kernel built there does fuse.
OpenCL C permits contraction by default and has no build option to forbid it;
`#pragma OPENCL FP_CONTRACT OFF` in the source is the way.

**Why it matters.** A fused multiply-add rounds once, and the native run of a
kernel body rounds after the multiplication and again after the addition, so
the two can differ in the last bit. An `exact` output is compared bit for bit.
With `a = 1 + 2**-30`, `b = 1 - 2**-30`, `c = -1` the native value is 0.0 and
the fused one `-2**-60`, which is what `tests/test_contraction.py` shows on a
machine with FMA by building the kernel with `-march=native -ffp-contract=fast`.

**Local fix.** A kernel with an `exact` output (`lower.allows_contraction`) is
lowered with `-ffp-contract=off` in its build options on the C target, which
both GCC and clang honour and which comes after any flag of the toolchain's, and
with the target's pragma in the source: `#pragma STDC FP_CONTRACT OFF` for C,
which clang honours and GCC ignores, and the OpenCL one for OpenCL. A kernel
whose outputs are all `approx` or `reassoc` is left to the compiler.

The flag pins the build loopty runs, and not the source `loopty run
--emit-code` prints, which someone may compile by hand. GCC in a GNU dialect
contracts by default whenever `-march` or `-mfma` gives it the instruction, and
it ignores the standard pragma, so the C for an exact kernel also carries GCC's
own spelling of the flag, behind a guard that keeps it from other compilers:

```c
#pragma STDC FP_CONTRACT OFF
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("fp-contract=off")
#endif
```

nvcc fuses by default, and it ignores the pragmas. The CUDA text of an exact kernel
therefore adds and multiplies with `__dadd_rn` and `__dmul_rn` (`__fadd_rn` and
`__fmul_rn` for `float32`), which the compiler
[never merges into a fused operation](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html).
So it does not matter who compiles it. Builds that loopty makes also have `-fmad=false`,
for the arithmetic of the headers. `ptxas` fuses too, so read the machine code and not
the PTX: a `float32` result can have `mul.f32` and `sub.f32` in the PTX and one `FFMA`
in the program (#899).

GCC documents the `optimize` pragma as meant for debugging. Here it asks for
less optimization rather than more, and for exactly what the flag asks.
`tests/test_contraction.py` compiles the emitted source with `gcc -std=gnu99
-O2 -mfma`: the approx kernel's assembly has a fused multiply-add and the exact
one's has none. On hardware with FMA it also builds both with `-march=native`
and calls them, and the exact one keeps the native run's bits.

## 10. One domain per loop, and a statement after an inner loop

**Symptom.** A dense kernel with statements at two depths of one loop,

```python
for r in y.dom:
    for j in a.dom[r]:
        y[r] = y[r] + a[r, j]
    z[r] = 1.0
```

failed to lower with `RuntimeError: domain '[n] -> { [r] : ... }' redefines
iname 'r' that is part of a previous domain`, from `lp.make_kernel`, so the
executor, `Schedule` and `loopty run` all failed with it. So did two inner loops
side by side in one outer loop.

**Cause.** loopy defines an iname in exactly one domain. Each statement
contributed its domain over every loop around it, `{ [r, j] }` for the first
statement and `{ [r] }` for the second, and `_merge_domains` merges only domains
over the same inames. A ragged inner loop already had its domain split into an
outer `{ [r] }` and an inner `{ [j] }` (the row length is assigned inside the
`r` loop, see `_statement_domains`), which is why the same shape with a ragged
inner loop worked.

**Local fix.** `lower._depth_cuts` finds, for each statement, the loops at which
another statement leaves its nest, and the statement's domain is cut there
into a domain per stretch of loops: `{ [r] }` and `[r] -> { [j] }`, the first
merging with the other statement's. An outer stretch drops the constraints that
mention an inner loop instead of projecting the inner loop out
(`_outer_part`): projecting `j` out of `0 <= j < m` leaves `m >= 1`, and two
inner loops side by side, over `m` and over `p`, would give the loop over `r`
the union of `m >= 1` and `p >= 1`, which is not convex and cannot be one loop.
Nothing is lost by dropping, because the innermost stretch keeps every
constraint. Constraints on the sizes alone go too, so the loop over `r` is the
same set in both statements and carries no predicate. A statement no other one
leaves keeps its single domain, and the code generated for every example is
what it was. What is left, one name for two different loops in a term built by
hand, is refused with a `LoweringError` naming the loop.

**Cut alike (2026-09-26).** A statement bounded by a ragged row's length is cut
after the row loop too, because the length is assigned there, and that cut has
to be shared. In

```python
for r in y.dom:
    for i in x.dom:
        for j in val.dom[r]:
            y[r] = y[r] + x[i] * val[r, j]
        z[r, i] = 1.0
```

the statement in the fiber was cut after `r` and after `i`, and the one beside
the fiber, which leaves no nest, not at all: `r` came out in `{ [r] }` and in
`{ [r, i] }`, which do not merge, and the kernel was refused for using `r` for
two loops, which it does not. `_depth_cuts` now counts the row's cut among the
others and passes every cut on to each statement that has the loops up to it
and more beyond, until nothing changes, so the second statement is cut after
`r` as well. The refusal that is left reads the term before it blames a name:
when every statement that has the loop has the same loops around it, the name
is one loop, and the message says the lowering could not give it one domain
instead of asking for a rename.

A statement beside an inner loop also has to stay out of it, which is note 12.

## 11. Hardware axes on reductions

What loopy 2025.2 generates code for, measured with its plain OpenCL target on
a double sum `reduce_sum(reduce_sum(a[i, j] for j in Fin[i + 1]) for i in
a.dom)`, on a single sum, and on a sum inside a statement loop:

| schedule | loopy | loopty's `buildable` |
|---|---|---|
| inner reduction `j` on `l.0`, outer `i` sequential | "instruction 'S0_i_init' does not use all local hw axes" | refused: a hardware axis on a nested reduction |
| `i` on `l.0`, `j` on `l.1` | the same | refused, the same |
| outer reduction `i` on `l.0`, `j` sequential | builds | buildable |
| `j` split, the inner half on `l.0` | "contains both parallel and sequential inames" | refused |
| `j` split, the inner half on `l.0`, the outer on `ilp` | the same | refused, the same |
| `j` split, the inner half on `ilp` (or `j` on `ilp`) | builds under some string hash seeds; under others "touched variable that (for privatization, e.g. as performed for ILP) required iname(s) ..." | refused |
| `j` split, the inner half on `unr` | builds | buildable |
| a reduction on `g.0`, `ilp.seq` or `vec` | "the only form of parallelism supported by reductions is 'local'" | refused |
| a reduction split, both halves on `l.*` | "contains more than one parallel iname" | refused |
| a reduction on `l.0` over a symbolic extent (`Fin[i + 1]`, `i < n`) | "a numeric maximum was not found" | refused |
| the same over `Fin[8]` | builds | buildable |
| a reduction on `l.0` in a statement loop on `l.1` over `Fin[n]` | "a numeric maximum was not found" | refused |
| the same with the statement loop on `g.0` | builds | buildable |

The first row is the nested case: loopy sets and updates the enclosing
reduction's accumulator outside the inner reduction's loop, in instructions
that do not run on its axis, and generates code only when every instruction
uses every local axis. `schedule._unbuildable_reason` refuses a hardware axis
(`g.*`, `l.*`) on a nested reduction's iname with that reason. It used to count
`ilp` as one, which loopy unrolls rather than launching; an `ilp` loop of a
nested reduction is refused for the privatization below instead, and `unr`
builds. This row is one case of the general rule in note 14, that every
instruction runs on every axis the kernel uses. It used to be refused only by
accident, as a ragged fiber: the inner domain names the outer binder `i` as a
parameter, and every parameter that was not a size counted as data read out of
an array. An enclosing binder, or a loop of the statement, is not data now, so
a bound affine in one is a triangle, and a reduction over it is not a ragged
fiber.

The rows from the fourth on are how `map_reduction` in
`loopy.transform.realize_reduction` classifies a reduction's loops, and
`schedule._reduction_reason` asks them the way it does, with loopy's own tag
classes: an untagged loop and one loopy unrolls (`unr`, `ilp`) are summed in
sequence, a local axis in a tree across a group, and any other concurrent axis
not at all. So `ilp` is a sequence here, although the checker counts it as an
order-free loop and asks an accumulation's permission before a reduction loop
is tagged with it. A reduction is generated when all of its loops are
sequential, or when it is one loop on a local axis.

An `ilp` loop meets one more stage afterwards: loopy privatizes the
temporaries written in it along the loop, a reduction's accumulator among
them, and then refuses the instruction that initializes the accumulator outside
the loop. Or does not: the same kernel was refused under some values of
`PYTHONHASHSEED` and built under others, which points at an order loopy takes
from a set. A `buildable` fact that holds on some runs is not one, so a
reduction over an `ilp` loop is refused; `unr` unrolls the sum in order, and
builds under every seed tried. A local reduction then needs its
extent, and the extent of every local axis of the statement around it, to have
a numeric maximum, because loopy keeps the partial sums in an array in local
memory whose shape is fixed when the code is generated (`_get_int_iname_size`);
`schedule._extent_reason` asks `static_max_of_pw_aff(...,
constants_only=True)` of the loop's bounds, as loopy does.

## 12. loopy adds loops to an instruction whose loops are not final

**Symptom.** A statement that reads what an inner loop writes, beside that loop,

```python
for r in y.dom:
    for j in a.dom[r]:
        y[r] = y[r] + a[r, j]
    z[r] = z[r] + y[r]
```

lowers and runs, with a `LoopyWarning` that "the iname(s) 'j' on instruction
'S1' was/were automatically added", and computes the wrong `z`: the sum of the
partial sums of each row rather than the row's total. A copy `z[r] = y[r]`
before the inner loop gets `y[r]` after all but the last update. A later loop of
its own (`for q in z.dom: z[q] = z[q] + y[q]`) and a ragged inner loop went
wrong the same way before statements at two depths lowered at all.

**Cause.** `lp.make_kernel` adds loops to every instruction whose
`within_inames` are not marked final: for each variable the instruction reads,
the loops of the instructions that write it, less the loops those writers'
subscripts name. `y[r] = y[r] + a[r, j]` runs in `r` and `j` and names `r`, so
every reader of `y` is put inside the loop over `j`. It then runs once per `j`,
and not at all in a row whose loop over `j` is empty.

**Local fix.** Each statement's instruction is created with
`within_inames_is_final=True`: its loops are the loops around it in the source,
which `lower_generic` knows and loopy has nothing to add to. So are those of the
instructions that assign ragged bounds (`cnt_r_init`), which sit in the row loop
and the loops around it.

## 13. loopy's affine transforms refuse a map that is not unimodular

**Symptom.** `lp.map_domain(kernel, isl.BasicMap("{ [t, i] -> [a, b] : a = t +
i and b = t - i }"))` raises `LoopyError: No suitable equation for 't' found`
(or for `'i'`: which old iname it tries first follows the order of a Python
set, so it changes with the hash seed), and `lp.affine_map_inames(kernel, "t, i", "a, b", ["a = t + i", "b = t - i"])`
raises `RuntimeError: division with remainder in linear solve for 't'`. The
map is a bijection of the integer points onto its image, and it is the diamond
of diamond tiling.

**Cause.** Both transforms rewrite the instructions by solving the map for each
old iname as an affine function of the new ones, and both accept only a solution
with integer coefficients (`map_domain` looks for an equality in which the old
iname has coefficient 1 or -1). The diamond has determinant -2: its image is
only the points whose two coordinates have the same parity, and on that image
`t = (a + b) / 2`, which is exact there and not an integer affine expression.
`map_domain` can also refuse a map whose inverse is integer affine, depending on
the order in which isl eliminates the other variables: the embedding
`(t, i) -> (t + i, t - i, t)` fails the same way, for `t` or for `i`, although
`t` is its third coordinate and `i` its first minus its third.

**Local fix.** `schedule._affine_kernel` does the rewrite from the same isl map
without solving anything. The domain that defines the mapped loops becomes its
image under the map, which isl states exactly, with the parity as an
existentially quantified constraint: `[nt, nx] -> { [a, b] : (a + b) mod 2 = 0
and ... }`. A domain nested in those loops, which names them as parameters (a
ragged fiber, or the domain of a reduction), becomes its image too, with the
new loops as its parameters. Each old loop variable is replaced in every
instruction by the quasi-affine expression isl gives for the inverse on that
domain, `t = floor((a + b)/2)` and `i = floor((a + b)/2) - b`, which is exact on
the image. `Schedule.affine` goes through it, and so does `Schedule.skew`,
which is the affine map `(t, i) -> (t, i + t)` with both names kept; the tiling
after a skew or a diamond is still loopy's own `split_iname`.

**What loopy makes of it.** loopy 2025.2 generates correct code for the image:
the stencil, the coupled acoustic pair, and the stencil tiled in `(a, b)` all
agree with the native run bit for bit, at sizes of both parities. What it
generates from the image as isl states it is the image's bounding loops with
the parity tested by an `if` inside the innermost one,
`if (-b - a + 2 * ((b + a) / 2) == 0)`, not a loop that steps by two, so half
the iterations of that loop do nothing.

**The stride.** So the kernel code is generated from states the lattice
itself (`schedule._stepped`). Once a step has set the nest, every loop is
asked, outermost first, whether isl finds a stride for it in its domain given
the loops outside it (`get_stride_info`, with the loops inside it projected
out). The diamond's `b` steps by 2 from `-a`, so it is replaced by a counter,
`b = 2*b_step - a`, in the domain, whose preimage has no holes left, and in
every instruction, and loopy loops over `b_step` with no test:
`[nt, nx] -> { [a, b_step] : b_step >= 0 and 2 - nx + a <= b_step < a and
b_step <= -2 + nt }`. For fixed outer loops the counter and the loop increase
together, so the instances and their order are the ones the checker approved,
and isl confirms for each loop that the new domain maps back onto the old one.
It is done on the kernel code is made from and not on the one later steps
transform, so a tile splits the loop the checker knows, and the loop counted
after `affine(...).tile(k.loops.a, k.loops.b, 4, 4)` is `b_inner`. `Schedule.strides` names
each loop replaced and its expression. A loop with a tag, the loop of a
reduction, a loop another domain names as a parameter, and a loop whose offset
involves a loop that does not run around all its instructions keep loopy's
test. A guard that narrows a loop to a congruence (`if i % 2 == 0`) is
stepped over the same way.

After counting a loop, a tiled domain can still contain redundant existential
integer variables. The scheduler removes them only when isl proves the two
sets equal over all integer points and size parameters. The index-4 and
index-10 Jacobi maps in issue #72 each left three such variables. With Loopy
2025.2, uncached C generation for their tiles took 0.37 s and 0.20 s
respectively after the equality check. On the same inputs the earlier code
reached a 45 s process limit in both cases. Independent congruences that
exclude points in another dimension are preserved.

**A map per statement.** A time offset between two statements, which diamond
tiling of the acoustic pair needs, is a map per statement:
`{ S0[t, i] -> [a, b] : a = t + i and b = t - i; S1[t, i] -> [a, b] : a = t +
i and b = t - i + 1 }`. isl decides its casts like any other, since an
instance carries its statement. loopy gives the statements of a loop one
domain, and the two have to share their loops to interleave, so the rewrite
keeps one domain for the new loops, the union of the two images when isl
coalesces it into one basic set and the hull restricted to common strides
otherwise, and
predicates each instruction on its own image, as the lowering predicates a
statement an `if` narrows. In each instruction the old loops are replaced by
its own statement's inverse. For the acoustic pair the images are the points
where `a + b` is even and those where it is odd, so every point is one
statement's; the code tests which, `if (-1 * a + -1 * b + 2 * ((a + b) / 2) ==
0)` for `S0`, and the four by four tiling agrees with the native run bit for
bit. The length of a ragged row, which an instruction of its own computes in
the row's loop, moves with the statement whose fiber it bounds.

For `S0` at `(2t + i, 2t - i)` and `S1` at `(2t + 1 + i, 2t + 1 - i)`,
the images use residues zero and two of `a + b` modulo four. Both satisfy
`a + b` even. The shared domain retains that constraint, and the generated
loop uses `b = 2*b_step - a`. In this example the bounded lattice equals
the union, so every iteration runs one of the two statements. Loopty checks
each candidate stride against all source images after projecting away inner
coordinates. A discarded point gives a displacement that the common stride
must divide.

**The limits of the fix.** Unions can have holes even inside their common
lattice. Their instruction guards retain the source domains. The statements
of a loop have to move from the
same loops to the same new ones, and two statements of one ragged fiber cannot
move by different maps, since the fiber is one domain; nor can two fibers of
one row, since one instruction computes the row's length for both. isl decides
the casts of any map whatever the kernel looks like; when the rewrite cannot
write one for loopy (a new row coordinate that depends on its fiber index, an image that is not one basic set, a piecewise
inverse, or the fibers just named), the schedule carries a `refuted`
`buildable` fact with the reason, and no kernel, rather than an error from
loopy.

## 14. Hardware axes, unrolled loops and the C target

**Symptom.** A schedule passed `buildable` and loopy then refused to generate
its code, sometimes from inside isl with a message that names no loop. Found
by comparing `buildable` with loopy's own code generation over every tag (and
pair of tags) on a set of small kernels, on the C target and on loopy's plain
OpenCL target, with loopy's caches off: over three thousand schedules, and no
disagreement left afterwards but the `ilp` reductions of note 11, which are
refused on purpose. Code that loopy does generate can still be wrong, which
only running it shows: the `ilp` row below builds, and its run crashed.
`tests/test_buildable.py` keeps a case of each row.

| schedule | loopy | loopty's `buildable` |
|---|---|---|
| a loop on `g.*` or `l.*`, target `"c"` | "plain C does not have local hw axes" (or group) | refused: the C target has none |
| a sum's loop on `l.0`, target `"c"` | `NotImplementedError` | refused, the same |
| `unr`, `ilp` or `vec` on a loop over `Fin[n]`, `n` free | `isl.Error`: "unbounded optimum" | refused: the loop needs a numeric length |
| the same after `split(k.i, 4)`, on the inner half | builds | buildable |
| `unr` on `j` in `Fin[i + 1]`, `i` in `Fin[8]` | builds | buildable: at most 8 |
| `l.1` with no loop on `l.0` (or `g.1`) | "local axis 0 unused" | refused: axes are numbered from 0 |
| two loops of one statement on `l.0` (or `g.0`, or `vec`) | "instruction 'S0' has multiple inames tagged 'l.0'" | refused |
| a statement loop and its sum's loop on `l.0` | "instruction 'S0_j_init' has multiple inames tagged 'l.0'" | refused, the same |
| a loop on `g.0`, and a statement in a loop of its own beside it | "instruction 'S1' does not use all group hw axes" | refused: every instruction runs on every axis |
| a sum on `l.0` beside a sequential sum in one statement | "instruction 'S0_j_init' does not use all local hw axes" | refused, the same |
| `l.auto` | "kernel with automatically-assigned local axes passed to preprocessing" | refused |
| `vec` on a loop whose statement sums sequentially, target `"c"` | "CFamilyASTBuilder does not understand axis tag" | refused: C has no vector types |
| the same on OpenCL | the accumulator update uses an undeclared loop variable if the summand reads the vector lane | refused in that case. A lane-independent sum broadcasts |
| `vec` on an eight-row loop around a dense loop and its ragged fiber | emits an `int8` row length as the scalar fiber loop condition. The OpenCL compiler rejects it | refused |
| `vec` around a sum on `l.0` | `TypeError` from inside loopy | refused |
| `ilp` or `ilp.seq` on a row loop that reads a ragged row's length | builds, and the fiber's loop compares its variable with an array: the C run crashes | refused: the code is wrong |
| `vec` or `ilp` on a ragged fiber | "Domain number 1 has a data-dependent parameter" | refused |
| `l.0` on a dense loop between a ragged row and its fiber | builds with a private row length per work item | builds |

**Cause.** loopy's rules, each met at its own stage of code generation.

* The C targets have no hardware axes, and no vector types for a temporary: a
  `vec` loop that writes a temporary (a sum's accumulator) keeps it as a vector
  along the loop. A `vec` loop that writes none is unrolled, and builds.
* `generate_unroll_loop` and `generate_vectorize_loop` in `loopy.codegen.loop`
  ask the loop's bounds with every size and every other loop projected out
  (`get_iname_bounds(iname, constants_only=True)`), and a free size leaves isl
  nothing to bound.
* `get_grid_sizes_for_insn_ids` numbers the group and the local axes of a
  kernel from 0 up and refuses a gap; `check_for_double_use_of_hw_axes` allows
  one loop per axis (`vec` counts) in an instruction, a local sum's loop
  counted as one of its statement's; `check_for_unused_hw_axes` asks every
  instruction to run on every group and local axis the kernel uses. A sum's
  own instructions run in the statement's loops, its own and those of the sums
  around it, and the statement's instruction runs on the axis of each of its
  sums on a local axis, since every work item of the group reads the result.
  The instruction that assigns a ragged row's length runs in the row loop and
  the loops around it.
* `realize_ilp` gives a temporary written inside an `ilp`, `ilp.seq` or `vec`
  loop a copy per iteration, an array (or a vector) along the loop. A sum's
  accumulator is then indexed by the loop, and the length of a ragged row is
  not: it bounds the loop over the fiber, and the bound still reads it by name.
  Under `ilp` the C code declares `int32_t nl_cnt_r[8]` and loops `for
  (int32_t j = 0; j <= -1 + nl_cnt_r; ++j)`, which compares `j` with the
  array's address; the check had passed it, since nothing concurrent sits in
  the fiber's domain, and the run read past the rows and crashed.
* `l.auto` is assigned only inside loopy's own transforms (`precompute`,
  `buffer_array`); preprocessing refuses a kernel that still has one.
* `check_for_data_dependent_parallel_bounds` refuses any concurrent loop
  (`ConcurrentTag`: `g.*`, `l.*`, `ilp`, `vec`) in a domain that names a
  temporary as a parameter, and a ragged row's length is one. The lowering
  gives intervening dense loops their own domain before the first loop
  bounded by that length. For `r, i, j`, this yields a dense loop over
  `i` and a fiber over `j` with `r`, `i` and the row length as parameters.
  A hardware axis on `i` gives each owner a private copy of the immutable
  row length. It can then run the `j` loop for its own output cell.

**Local fix.** `schedule._unbuildable_reason` asks each, read off the kernel's
own instructions, tags and domains after every step, and refuses with the
cause in words and the remedy: `_axis_reason`, `_unroll_reason`,
`_privatized_reason` and `_target_reason`, and `_ragged_reason` for the last.
The C target's own limit is asked last of all, because it is the one limit
that `retarget("opencl")` removes; the design's spmv device schedule, written
for `"c"` so that the demo needs no device, keeps its ragged-fiber reason.

**The limit of the fix.** Still a table, not a model of loopy: a schedule the
check passes can fail for a reason nobody has met. Replicating a row
length requires an invariant read, one scalar writer and the same hardware
axis for all uses. Mutable counts or a shared allocation require their own
placement checks.

**Work items.** One more class was about the casts rather than the target.
The casts dropped a loop on `g.*` or `l.*` from the order they check, as they
drop `ilp` and `vec`, as if the loops around it ordered its instances. loopy
runs a hardware axis as the launch grid, outside every loop: a work item runs
the whole kernel at its own value of the loop, counted from where the loop
starts (`get_hw_axis_base_for_codegen` in `loopy.kernel.tools`, the static
minimum of its lower bound), and nothing in a kernel orders two work items
through global memory. loopy's barrier check (`DependencyTracker` and
`WriteRaceChecker` in `loopy.schedule`) asks, of two instructions one of
which depends on the other, whether two different work items touch one cell,
and asks nothing of an instruction's dependence on itself. Measured on loopy's
plain OpenCL target, caches off, with what loopty says now; before, every row
was a `decided` cast and a buildable schedule (#63):

| schedule | loopy | loopty |
|---|---|---|
| `jacobi` (`examples/stencil_skew.py`), `i` on `g.0` or `l.0` | builds, with no barrier: each work item reads at step `t + 1` what its neighbour wrote at step `t` | refused: "the loop i on g.0 runs them on work items 0 and 1 of it" |
| the acoustic pair (`examples/wavefront_acoustic.py`), `i` on `g.0` or `l.0` | `MissingBarrierError`: "Dependency 'S1 depends on S0' (for variable 'velocity') requires synchronization by a global barrier" | refused |
| `y[i] = x[i] + 1.0`, then `z[k] = y[7 - k]` in a loop of its own, `i` and `k` on `g.0` (or both on `l.0`) | the same, for `y` | refused |
| the same, `i` alone on `g.0` | the same | refused: "S1 runs in no loop on g.0, so on every work item of it" |
| `y[i]` over `1 <= i < n`, then `z[k] = y[k]` over `0 <= k < n - 1`, both on `g.0` | the same: `i` runs on work item `i - 1` | refused |
| the same, reading `y[k + 1]` | builds | legal |
| two sums on `l.0` in a row loop on `g.0`, the second statement reading the first's row | builds, with local barriers | legal |
| the same in two row loops on `g.0`, the second reading the rows backwards | `MissingBarrierError` | refused |
| the same in one row loop, the second sum's body reading the first's row, `y[i]` | `MissingBarrierError`, for `y` | refused: "S1 reads it in a sum, on every work item of l.0" |
| `s[0]` a sum on `l.0`, then `s[1]` a sum on `l.0` whose body reads `s[0]` | `MissingBarrierError`, for `s` | refused |
| `a[t + 1, 7]` the sum over `k` on `l.0` of `a[t, k]` | `MissingBarrierError`: "Dependency 'S0 depends on S0_k_transfer' (for variable 'a')" | refused |
| `a[7]` the sum over `k` on `l.0` of `a[k]`, one instance | the same | refused: the shared cell is read on item 7 and written on item 0 |
| `s[1] = s[0] +` a sum on `l.0`, after `s[0]` a sum on `l.0`, with or without a loop on `l.0` between them | builds | legal |
| spmv's rows on `g.0` | builds | legal |

`schedule._work_items` gives each instance its work item along each axis that
a statement's loop is on, the loop's value less its start as loopy reads it,
and the `monotone` cast refuses, after the order passes, any dependence whose
two ends can be on two work items. A statement with no loop on the axis runs
on every work item of it, as loopy would run it, so every dependence to or
from it is refused. A sum's loop is not counted as its statement's: the sum
happens inside one instance. loopy realizes a sum on a local axis
(`realize_reduction`) as a part on every work item of the axis, combined in a
local temporary with a barrier between stages, and the last stage and the
statement's own instruction run on the first work item alone (`if (lid(0) ==
0)`). So the reads of the sum's body are on every work item, and the
statement's own reads and writes on one, the same for every statement summed
on the axis. Two statements pass a sum's result between their own
instructions freely; the body of a sum that reads what another statement's
instruction wrote is refused, as loopy refuses it, and so is a sum's body
reading at the next step of a loop what its own statement stored at this one.
So is a sum that reads a cell its own statement writes, although one
instance does both and the dependences, which are between two instances, do
not list it (`schedule._within_instances`). `tests/test_work_items.py` keeps
each row.

For a local sum on OpenCL, Loopty inspects the actual assignments that
`loopy.realize_reduction` produces. The final store must retain its assignee
and run on a local iname whose full domain is a singleton. A direct array
load in a local sum can also be placed at its reduction index. Every
generated ancestor that reads its array must have the same subscript,
predicates, local loop and hardware origin. The supported loop spans a
constant integer interval at every outer instance.

For `a[t + 1, 0] = reduce_sum(a[t, k] for k in ...)`, the shared cell is
read at `k = 0` and its writer runs on work item 0. Loopy 2025.2 builds
this recurrence. Writing cell 7 instead leaves a crossing from work item
0 to work item 7. Lean's check states the source index equation and
confirms the crossing at `k = 7`. A direct read of a local sum's result
by a loop guarded to work item 0 also builds. Other transfer shapes keep
the conservative body placement.

For a row `r` and its ragged fiber `j`, the map `(r, j) -> (q, k) =
(r + 3, j + r)` rewrites the fiber domain at fixed `r`, then rewrites the row,
its length lookup and the fiber's row parameter. On `g.0`, loopy reports a
hardware origin of 3 for `q` and 0 for a separate producer loop `i`. A write
at `i = r` and a read at `q = r + 3` then share a group. Starting the producer
at 1 changes its group to `i - 1`; the cast refuses and loopy requests a
global barrier. A schedule with no backend kernel still has independent
unknown origins for different loops.


## 15. A flat buffer gives loopy no size to read

**Symptom.** A kernel over a union of pieces, or with an array stored packed
(see `loopty.ir.domain`), and no dense array whose shape names a size, fails with
`TypeError: value argument 'm' was not given and could not be automatically
determined`, for a size the call determines perfectly well.

**Cause.** loopy finds a value argument the caller does not pass by reading
it off the shape of an array argument that mentions it. A union's pieces one
after another, and packed rows, are flat buffers of a length no loop bound
states, and are declared with `shape=None` (as a ragged array's values are),
so there is nothing to read `n` off. A single domain in its box has a shape,
the box, and loopy reads its sizes from that as from any dense array, unless
an extent of the box can be negative at some size (`n - 1` at `n = 0`), in
which case it is a flat buffer too.

**Local fix.** `executor._call_arguments` passes, for a kernel with an array
over a domain, every size the call determines (`contract.resolve_sizes`, which
reads an array over a domain's own sizes by name) that the kernel takes as a
value argument and the caller did not pass. A kernel with no such array is
called exactly as before, so nothing that ran changes.

## 16. The C target does not allocate a global temporary

**Symptom.** A kernel with `lp.TemporaryVariable("f", np.float64, shape=("n",),
address_space=lp.AddressSpace.GLOBAL)`, written in one loop and read in the
next, compiles for `lp.ExecutableCTarget` and kills the process when it is
called: exit status 139, no Python traceback. The generated device function
takes `f` as a pointer argument, `double *__restrict__ f`, beside the real
arguments.

**Cause.** A global temporary is a device-memory buffer the host allocates for
each call. loopy's PyOpenCL host code does that. Its C host code never does, so
the device function is handed a pointer nothing set, and the first write
through it is a write to wherever that is.

**Local fix.** `lower._temporary` declares a program's own arrays (the
temporaries of a program's term, `loopty.ir.compose`) by target: private on C,
which the C target declares as a variable-length array on the stack of the
call (`double f[n];`), and global on OpenCL. An address space left to loopy
(`lp.auto`) comes out private too, since nothing in the kernel is parallel,
which on OpenCL would be a variable-length private array that OpenCL C does
not have. A schedule transforms the private temporary as loopy's
(`Schedule.substitute` computes one away with `assignment_to_subst`, which
takes a temporary). Then, on C, the executor takes it off the stack, where
its size was bounded by the thread's and one larger crashed the compiled run
with no diagnostic, eight megabytes on a thread with four (#62):
`lower.heap_temporaries` makes each of the program's arrays still a private
temporary of the kernel, and touched by it, an argument after the others
(`double *__restrict__ f`, the temporary's shape and dimension tags), and
`LoopyExecutor.run` allocates it on the heap, zeroed, at the call's sizes,
and passes it. `emit_code` prints the kernel so. One empty at the call's
sizes stays on the stack, where it takes no room: loopy's C invoker cannot
pass an empty array (note 3).

**What that costs.** Nothing on the OpenCL path, which is unchanged: loopy's
PyOpenCL host code allocates the global temporary for each call. A caller
who runs `schedule.kernel` with loopy itself, rather than through the
executor, has the variable-length array.

## 17. A bare Python number takes the type of where it stands

**Symptom.** `c[i] = u[i] * 0.5` with `c: Arr[Fin[n], Nat]` generates

```c
for (int32_t i = 0; i <= -1 + n; ++i)
  c[i] = (int32_t) (u[i] * 0);
```

for the C target, so on `u = [1.0, 2.0, 3.0, 4.0]` the native run stores
`[0, 1, 1, 2]` and the compiled run `[0, 0, 0, 0]`. The same kernel with a
real `c` is correct, and nothing is reported either way.

**Cause.** Two of loopy's rules for an untyped constant, which a Python
`float` is. Its C expression code generator
(`ExpressionToCExpressionMapper.map_constant`) writes such a constant in the
type context it is handed, and a sum or a product hands its operands the
context it was given, which on the right-hand side of an assignment is the
assignee's: in an integer context the constant is written as `int(expr)`. Its
type inference (`TypeInferenceMapper.map_constant`) guesses `float32` for a
float that single precision holds, and joins `int32` with `float32` into
`float32` ("numpy makes this a double. I disagree."), so `k[i] * 0.5 >
16777216.0` of an integer `k` is generated as `k[i] * 0.5f > 16777216.0f` and
is false at `k = 33554433`, where numpy computes in double and finds it true.
A numpy scalar is "explicitly typed": both rules leave it alone, and the code
generator writes it as it is.

**Local fix.** `lower.ExpressionLowerer.map_constant` lowers a Python `float`
as `np.float64` and a `complex` as `np.complex128`, the precision numpy gives
a Python number next to an integer or a double. A term keeps the number as
the body wrote it; only what loopy is handed changes. An integer is left
alone: loopy types it `int32` or `int64` by its value, as numpy would.

**What it does not cover.** A Python float next to a `float32` array is
`float32` in numpy, and double precision by this rule alone. That is note 19,
which types every operation, a literal's with it.

## 18. A guard that names no loop variable goes into host code that never runs

**Symptom.** A guard that reads only scalars, around every statement of a
kernel, is missing from the compiled code:

```python
@kernel
def g_real(a: Real, y: Arr[Fin[n], Real]):
    for i in y.dom:
        if a > 0.5:
            y[i] = 1.0
```

lowers to an instruction with `predicates={a > 0.5}`, still there after
`lp.preprocess_kernel`, and loopy generates

```c
for (int32_t i = 0; i <= -1 + n; ++i)
  y[i] = 1.0;
```

for `lp.ExecutableCTarget`, so the compiled run writes `y` at `a = 0.0`,
where the native run writes nothing. `if flag` of a `Bool` scalar, a guard
on one cell of an array (`if x[0] > 0.5`), and a guarded statement outside
any loop (`y[0] = 1.0`), are the same. A guard that
names a loop variable (`if a > i`) is emitted, as is a guard on one
statement of several.

**Cause.** loopy's conditional hoisting (`build_insn_group` in
`loopy/codegen/control.py`) wraps a group of schedule items in a predicate
they all carry, as far out as the inames the predicate names allow, which for
none is the outermost level: the host code around the call of the device
function. `lp.ExecutableCTarget` generates host code with a C AST builder that
can hold an `if`, and the hoisted guard ends up there, `if (a > 0.5) { }`
around a call it does not emit (`get_kernel_call` is `None`), while the device
function, which is what the C executor compiles and calls, is generated as if
the guard were implemented. `lp.CTarget`'s host builder cannot hold a
condition, so the guard stays in the device function there. The PyOpenCL
target's host code is Python that runs, and the hoisted `if a > 0.5:` wraps
the launch and the line that assigns its event, `_lpy_evt`, which the host
function returns after the `if`: a run whose guard is false raises
`UnboundLocalError` instead of writing nothing.

**Local fix.** Target `c` is `lower.InProcessCTarget`, a subclass of
`lp.ExecutableCTarget` whose host AST builder says it cannot implement a
conditional. loopy then hoists the guard no further than the device function's
body, `if (a > 0.5)` around the loop. Nothing else about the target changes:
the host code was never run, and the device function is the same for every
kernel loopy hoisted nothing out of. Target `opencl` is
`lower.InKernelOpenCLTarget`, `lp.PyOpenCLTarget` with a Python host builder
that cannot implement a conditional either, so the guard is in the kernel, as
it is for `lp.OpenCLTarget`, and the launch always happens.

## 19. C's arithmetic is not numpy's

**Symptom.** Four kernels whose compiled run computes something else than
their native run, with nothing reported unless an output is compared bit for
bit:

- `h[i] = k[i] / 2 * 2` of an integer `k` stores `3` natively at `k = 3` and
  `2` compiled (#82);
- `y[i] = x[i] * 0.1 + 0.3` of a `float32` `x` is single precision natively and
  double compiled, rounded at the store, a bit away (#91), and `x[i] / k[i]` of
  a `float32` `x` and an integer `k` is double natively and single compiled;
- `x[i] ** 3` differs from numpy's in the last bit at about one `x` in four;
- any power but `x ** 0`, `1` and `2` fails to compile on the C target,
  `x[i] ** -1` as `unknown type name 'int32_t'` and `x[i] ** 0.5` as an
  implicit declaration of `pow` (#84, and note 2).

**Cause.** numpy types an operation by NEP 50: a numpy scalar is strong and
keeps its dtype, a Python number is weak and takes the dtype of what stands
beside it, a strong integer beside a `float32` makes a double, and true
division of two integers is a double. The native run reads an array's element
as a numpy scalar and a loop variable as a Python `int`. C converts by its
usual arithmetic conversions: a `float` beside any integer is a `float`, and
`/` of two integers is integer division. loopy writes a term's operation as
the C operator, and casts the operands of a quotient of integers to a floating
type only when the type context it is handed is one
(`ExpressionToCExpressionMapper.map_quotient`), which on the right-hand side of
an integer assignment it is not. A power with an integer exponent other than
`0`, `1` or `2` is a call of a `loopy_pow_<base>_<exponent>` loopy defines in a
preamble tagged `07_...`, which multiplies repeatedly and rounds at every
step, where numpy calls the C library's `pow` (or `powf`) with the exponent
converted; the definition's signature names `int64_t`, and loopy includes
`stdint.h` in a preamble tagged `10_stdint`, which sorts after it. A floating
exponent is a call of `pow`, and loopy includes no `math.h` for it.

**Local fix.** `loopty.ir.promotion` reads both types off the term. The native
one is found by doing the operation in numpy on a sample of each operand's
type, the literal itself for a literal, so the rules are numpy's own rather
than a table of them; the compiled one is C's conversions over the dtypes the
lowering declares (`contract.compiled_storage`). Where numpy's type is floating
and C's is not the same, `lower.ExpressionLowerer` converts operands: a literal
is written in numpy's dtype (`0.10000000149011612f`), anything else is cast
(`(double) (k[i]) / 2`, `(double) (x[i]) / k[i]`, `(float) (0.3 + i)`), and a
floating power gets a floating exponent, so that loopy calls `pow`
(`pow(x[i], 3.0)`). A sum or a product of several operands is planned from
the left, as both evaluate it. A term with a power loopy writes as a call gets
`#include <stdint.h>` and `#include <math.h>` in a preamble tagged
`06_loopty_power`, which sorts before loopy's definitions, and a term with
complex values `#include <complex.h>` there too, since loopy's power of a
complex base names `double complex` in its signature and loopy includes the
header at `10_complex`, after it. An operation C and
numpy type alike is lowered exactly as before, so no kernel over `Real` and
integers changes but for its quotients and powers.

**Integers.** The same planning widens an integer operation: numpy computes
integers in 64 bits, and `Nat` and `Int` are stored in 64 bits compiled too
(`contract.compiled_storage`, #101), but `Fin[m]` is stored in 32, which its
bound holds, and a loop variable is loopy's 32-bit index type. An operation
that can leave its operands' range, a sum, a product, a power or a left
shift, has a narrower operand cast to `int64_t`: `col[i] * col[i]` of a
`Fin[m]` array is `(int64_t) (col[i]) * col[i]`, and `i * i` is
`(int64_t) (i) * i`, which wrapped round at `i = 46341`. A sum of loop
variables, sizes and literals alone, or a negation of one, is left as it is,
as index arithmetic loopy computes every loop bound in, unless its literals
total `2**30` or more (`i + 2**31 - 1`, or `i + 2**29 + ... + 2**29`, which
lanky builds as nested sums); and so is a floor division, a remainder, an
`^` and a right shift, whose result is inside 32 bits when its operands are.
A subscript is widened as everything else is, unless loopy reads it as
affine with no division, which it computes from the affine form isl gives
back, in 32 bits, whatever is written (note 23, #129). In
a guard that reads no array an operand is widened by a product with a 64-bit
`1` instead of a cast (`1l * i * i`, note 20). loopy types an `np.uint64`
beside a signed integer as numpy types two arrays, in double, where numpy
keeps a Python int or a loop variable beside it weak and computes in
`uint64`; the other operand is converted then (`loopty_mod_uint64(u[i],
3ul)`). A sum of a `Bool` array's elements, which natively is a count and
compiled was accumulated in a byte, has its body cast. A scalar argument is a
numpy scalar of its sort natively however the caller passed it
(`contract.native_scalar`, #102), so beside a `float32` it is strong, and the
operation is planned as numpy computes it.

Loop variables, sizes and Python integer literals compute exactly natively.
The call checks their growing arithmetic over the concrete loop domain
before running compiled code. `1.0 * i ** 5` first exceeds int64 at
`i = 6209`. A call reaching that index raises with its coordinates (#139).
An array-dependent loop bound still needs differential evidence.

**What it does not cover.** numpy converts a Python int beside a numpy
integer into the integer's type and refuses one the type does not hold:
`u[i] + (i - 3)` of a `uint32` `u` at `i = 0`. The compiled run is refused
too where the call's sizes reach such a point, which isl finds before it
starts (`refusal.refuse_where_native_does`, #153), a sum's body where the
generator's `if` clause holds, which skips the body natively, and a
program's call after a checked point once the run has shown the point
passed, since natively the call after a failing point is refused with the
point's error. Integer squares are checked by their exact square-root bounds.
Conversions whose values or reached points depend on data are checked by
the source-order term interpreter on private written buffers, including
ragged row loops, masked stores (#166), and unsigned values stored into
signed arrays (#159). loopy types an affine
subscript with no division in its 32-bit index type; any other subscript is
widened, a sum of loop variables and sizes in it included (`x[(i + n) // 2]`,
#149, note 23). What the plan leaves in 32 bits, such a sum, stays there in a
value and in a guard on the loops, as in a loop bound (`y[i] = i + n` past
`2**31`, #162). The C, OpenCL and CUDA targets declare loop counters, sizes,
offsets and strides in 64 bits (`widths.argument_dtype`, #810, #862), so there these
expressions are computed in 64; OpenCL and CUDA keep 32 where isl bounds the value
([large arrays](device-runs.md#large-arrays)). WebAssembly keeps 32, and a call
refuses an array with more cells than that counts. The interpreter's
functions (`sqrt`, `exp`, ...) are typed as numpy types them,
and a call of anything else is not typed, nor is anything around it. On the
OpenCL target a `float32` kernel that numpy computes partly in double is
compiled partly in double too, and needs `cl_khr_fp64` there. A complex power
keeps an integer exponent, and loopy's power multiplies in the order numpy's
complex power does for a positive one, so `z[i] ** 3` agrees bit for bit; a
negative exponent is inverted first, where numpy inverts the power, a last bit
away.

## 20. C leaves arithmetic undefined that numpy defines, and loopy's ways around it

**Symptom.** Five kernels whose compiled run differs from the native one in
another way than a type:

- `a[i] = k[i] // m[i]` of integers at `m[i] = 0` kills the process with
  `SIGFPE`, natively `0` with a warning, and `%` the same (#105); so does the
  smallest `int64` by `-1`, natively the smallest `int64` and `0`;
- `y[i] = x[i] % 2.0` of reals fails inside loopy's code generator with
  `NotImplementedError: remainder and floordiv for floating-point types`
  (#104);
- `y[i] = k[i] ^ 3`, `k[i] << 2` and `k[i] >> 1` fail with an empty
  `NotImplementedError` (#107), and `k << 64` is undefined in C, natively `0`;
  and `k[i] < (k[i] ^ 1)` is true at every `k` compiled;
- a kernel named `floor` fails with `KeyError: 'floor'` inside loopy, and one
  named `cpow` over complex arrays with a power in gcc, `conflicting types
  for 'cpow'` (#108);
- `if i ** 0.5 > 1.5:` on a loop variable fails in loopy's bounds
  check with `PwAffEvaluationMapper cannot handle expressions of type
  TypeCast`.

**Cause.** C's `/` and `%` of integers are undefined for a zero divisor and
for the smallest value by `-1`, which trap on x86. loopy writes an integer
`//` as C's `/` when isl finds both operands non-negative, as
`loopy_floor_div_pos_b_<type>` when the divisor is, and as
`loopy_floor_div_<type>` otherwise; the last two compute `a - (b - 1)` or
`a - (b + 1)` first, which overflows near the ends of the range, and none
asks about zero. `ExpressionToCExpressionMapper._map_integer_div_operator`
raises for a floating operand. A shift past the width, or by a negative
amount, is undefined in C, and so is a left shift of a negative value; numpy
gives `0` past the width, or `-1` for a negative value shifted right.
`ExpressionLowerer` had no case for `^`, `<<` and `>>`. loopy prints C by
pymbolic's precedences, which are Python's (`CExpressionToCodeMapper`):
there `&`, `^` and `|` bind more tightly than a comparison, and every
comparison as tightly as another, where C binds a comparison more tightly
than `&`, `^` and `|`, and `<` more tightly than `==`. So
`k[i] < (k[i] ^ 1)` is printed `k[i] < k[i] ^ 1`, which C reads as
`(k[i] < k[i]) ^ 1`, and `x[i] < (k[i] == 1)` as `(x[i] < k[i]) == 1`.
loopy resolves a call
by its name among its own functions, the target's and the translation
unit's, the kernel itself included, and the target's win
(`translation_unit.resolve_callables`): a kernel named `floor` is looked up as
C's `floor`. And loopy reads a guard that names only loop variables and
domain parameters as an isl set (`symbolic.condition_to_set`), whose
evaluator raises `UnsupportedExpressionError` on a cast, which the guard
around it (`with_aff_conversion_guard`) does not catch; the plan of note 19
cast `i` to `double` there.

A function given to loopy as a callable (`lp.register_callable`) would
define the operations, but not in a guard: loopy's type inference visits an
instruction's expression and never its predicates, so a callable called only
in a guard is dropped from the translation unit, and
`infer_arg_descr` fails with `KeyError: 'loopty_mod'`. The same holds of any
function a guard calls and no statement's value does: `if x[i] + abs(z[i])
> 1` of a real `z` failed with `KeyError: 'abs'` (#154).

**Local fix.** `loopty.ir.operations` defines each operation as a C function of
two operands of one type, as numpy's loops define it (`floor_div`,
`npy_remainder`, `npy_divmod`, `npy_lshift`, `npy_rshift`):
`loopty_floor_div_int64`, `loopty_mod_float64`, `loopty_lshift_int64`, and
so on. loopty's targets (`lower.InProcessCTarget`, `lower.SourceCTarget` for
`c-source`, `lower.InKernelOpenCLTarget`) generate device code with
`operations.NumpyArithmetic`, a mixin over loopy's C expression code
generator that writes `//`, `%`, `<<` and `>>` as calls of them, in the type
loopy infers for the node, and records each among the code generator's seen
functions, from which a preamble generator writes the definitions, as loopy
does for its own floor division. That reaches a guard as well as a value. A
floor division or remainder by a positive constant of loopy's 32-bit index
type whose numerator reads no array is index arithmetic, a loop bound isl
generates (`(1 + n) / 2`) or a subscript `x[i // 2]`, and is left to loopy,
which writes it as it always did; it is exact there. The module's source is
hashed into the targets' persistent hash (`operations.CODE_DIGEST`), with
those of `loopty.ir.promotion` and `loopty.backends.lower`, so loopy's code cache serves
no code generated by another version of the definitions or of the plan.
The kernel alone cannot key that: pymbolic's persistent hash reads a numpy
scalar as the Python number it equals (`PersistentHashWalkMapper.map_constant`),
so a kernel with the literal `3` and one with `np.uint64(3)`, which loopy
types and prints otherwise (`3ul`), share an entry, and a cache warmed by
the earlier plan served its code. `^` is C's, which
agrees with numpy's on integers and truth values, and loopty's targets print
an operand of a comparison that is a bitwise operation or a comparison in
brackets (`lower._CText`). A kernel named like a
function loopy resolves on a C or OpenCL target, like one the headers the
generated code includes declare (`math.h`, `complex.h`, with their `f` and
`l` forms) or define as a macro or type (`stdint.h`), or like a helper loopy
or loopty defines in a preamble, is renamed with the `_knl` suffix, as a C
keyword is (`lower.is_library_name`). And a guard that reads no array is
lowered with no cast in it (`ExpressionLowerer.condition`): a literal is
still written in numpy's dtype, an operand numpy computes in double or in 64
bits is multiplied by `1.0` or by a 64-bit `1` (`s * (1.0 * a)`, `1l * i
* i`), which C computes from the left in that type as it would the cast and
isl's reader takes as the number it is or declines, loopy computes a
quotient of integers in double inside a comparison of its own accord, and a
floating power of a loop variable calls `pow`. An operand numpy rounds to
single precision in such a guard, `(i + 1) ** -1` beside a `float32` scalar,
has no product that does it, and the guard was refused (`LoweringError`).
Since note 23 the reader declines a cast instead of raising, and declines a
guard computed in floating point whatever it holds, so such an operand is
cast. An integer is still widened without one, so that loopy reads an
affine guard (`100000l * i < m`) and narrows its bounds check by it. A
loop variable divided by a literal zero is refused by the trace, since Python
refuses it natively where the compiled run would compute numpy's `0`, and
so is a loop variable shifted left by a literal of 64 or more, which Python
shifts exactly where the compiled run shifts every bit out. An array, size,
loop variable or scratch array whose name means something else in the target's
code, a keyword, a macro, a type, a helper or a function the kernel calls, is
written `v_<name>` there, and a comment at the top of the code lists the pairs
(`backends/names.py`, where each table names its source). A caller passes it
under its own name. isl reads the domains as text before that, so a size or a
sum's variable named like one of isl's keywords, or outside ASCII, is refused.

Signed overflow is undefined in C as well, where numpy wraps round: GCC at
`-O3` folds `x[i] + 1 > x[i]` of an `Int` to true, and numpy wraps `2**63 -
1` round to the smallest `int64` and finds it false. Every kernel the C
target builds gets `-fwrapv` in its build options (`toolchain.WRAP_FLAG`), which
GCC and clang take, so the compiled run wraps round as numpy does.

`abs` of a real in a guard is written without a call,
`x < 0 ? -1.0 * x : (x == 0 ? 0.0 : x)` in the real's type
(`lower._real_absolute`): the negation of a negative `x`, `0.0` for `-0.0`,
as numpy's `abs` makes it and `1 / abs(x)` tells, and `x` elsewhere, a NaN
with its sign, which nothing a guard computes reads. Any other function only
a guard calls is refused where loopy raises, with a `LoweringError` that
names the statement and the fix, a statement that computes the value into
an array the guard reads (`refusal.naming_the_fix`).

**What it does not cover.** loopty's targets are needed for numpy's
arithmetic: a kernel lowered by `lower.lower` for another loopy target gets
loopy's. The source `loopty run --emit-code` prints wraps round only when it
is compiled with `-fwrapv` too, and OpenCL C has no build option for it. The OpenCL definitions are generated and not run from a development
machine. A function given to loopy as a callable inside a guard is still
dropped by loopy's type inference, and so is any function only a guard
calls but `abs` of a real.

## 21. `assignment_to_subst` wants one writer, and leaves the zeros' loop behind

**What happens.** A program's temporary is zeroed where the program made it
(the statement `f.zeros`, see `loopty.ir.compose`) and then written by the call
that produces it, so the instruction that reads it depends on two writers of
`f`. `lp.assignment_to_subst(kernel, "f")` looks for the one definition among
a read's dependencies and refuses: "more than one write to 'f' found in
dependencies of 'divergence_S0'--definition cannot be resolved (writer
instructions ids: f_zeros, flux_S0)". With the zeroing instruction removed
first (`lp.remove_instructions`), it substitutes, and drops the producer, the
temporary and the producer's loop, which it empties
(`remove_any_newly_unused_inames`); the zeroing instruction's loop was
emptied before it ran, and stays, and loopy warns of it when the kernel is
checked: "Found unused inames in kernel: frozenset({'i_0'}) Unused inames
during linearization will be prohibited".

**Local fix.** `Schedule.substitute` decides first that no read sees the
zeros (its `definedness` fact: every cell read was stored by the producer
before the read), then removes the zeroing instructions, removes their loops
with `lp.remove_unused_inames`, and calls `assignment_to_subst`
(`schedule._substituted_kernel`). The fact is what makes dropping the zeros
sound; loopy's own resolution of the definition is by instruction
dependencies, which are by array and not by cell, so it would accept the
removal whatever the reads are. The program's own `definedness` fact counts
the zeros as stored, since a program may read them as padding at a
boundary (`typing.definedness_facts`, which lists the cells where it does);
the substitution's does not, since there are no zeros left to read once the
array is computed where it is read, and a program that reads its padding is
refused with the cell.

## 22. After a fusion, dependencies drawn by array can leave loopy no order

**What happens.** The lowering draws an instruction's dependencies by array:
a statement depends on every earlier one that writes an array it reads, at
whatever cells (`lower_generic`, and note 12 for why they are final). While a
program's loops run in sequence that is only the program's order. A fusion
puts two of them in one loop, and a call between them in the term can then be
ordered both ways: after the fused loop, because it reads what the first
fused statement writes, and before it, because the second reads an array it
writes, at cells it never writes. The casts are decided, since no cell passes
from it to the second, and loopy fails in code generation with
`CycleError: EnterLoop(iname='x')`. Dropping the dependency is not enough
alone: loopy then asks that two instructions touching one variable be ordered
or said to need no order, and raises `VariableAccessNotOrdered` ("No
dependency relationship found between 'front_S0' which writes the variable
'h' and 'back_S0' which also accesses the variable 'h'").

**Local fix.** After a fusion, `Schedule._ordered_by_dependences` draws the
dependencies between statements again from the dependences the casts were
checked against: one statement's instruction depends on another's where a
dependence joins an instance of one to an instance of the other, in either
direction, ordered as the schedule's time map orders the two within a step
of the loops they share; two that touch one variable and that no dependence
joins go in each other's `no_sync_with`, with scope `any`, since they touch
no cell in common and need no order and no barrier. The instructions that
compute a ragged row's length keep their dependencies. The same is done
after a substitution, which takes the producer's instruction out: a later
write of what the producer read depended on the producer, and on nothing that
now reads it, and loopy was free to run it first.

## 23. loopy's isl reader raises on a cast, reads a constant by its integer part, and a real scalar as an integer

**Symptom.** Four things that fail or pass wrongly where loopy reads an
expression into isl:

- `y[i] = x[(i * i) % n]` computes `i * i` in 32 bits compiled, since the
  lowering left a subscript unwidened (note 19), and reads a wrong cell, or
  none, from `i = 46341`, where numpy computes it in 64. With the cast that
  widens it anywhere else, loopy fails in its bounds check:
  `UnsupportedExpressionError: PwAffEvaluationMapper cannot handle
  expressions of type TypeCast` (#129).
- `Schedule.substitute` of an index array whose store converts its value, or
  whose value holds a cast (`(t[j] + 1) % n` of a 32-bit `Fin[n]` entry,
  computed in 64 bits), into a read `x[p[i]]` fails the same way in code
  generation (#145).
- `if i * 0.5 >= 1: y[i] = x[i + 4]` compiles, and the compiled run
  reads past the end of `x` where the native one is refused; `if i < 1.5`
  lets `x[i + n - 1]` through at `i = 1`. And `if i * 0.5 < 2` over
  `x[i + 4]`, in bounds natively, is refused with `could not establish
  '[n] -> { [i0] : 4 <= i0 <= 3 + n }' is a subset of ...` (#137).
- The same past the end of `x[i + 100]` under `if i * 2.0**52 + 1.0 <= i
  * 2.0**52`, which holds from `i = 2` in double, and under `if (i < a) &
  (i > a - 1)` of a `Real` scalar `a`, which holds at `i = 1` for `a = 1.5`.

**Cause.** loopy reads a subscript into isl for its bounds check
(`symbolic.get_access_map`) and to simplify it in code generation
(`symbolic.simplify_using_aff`), and a guard that names only loop variables,
sizes and scalars for its bounds check (`symbolic.condition_to_set`). All go
through `symbolic.PwAffEvaluationMapper`, and an expression it declines with a
`TypeError` (a call, a true division, a product of two variables) is caught
by `with_aff_conversion_guard` and treated as not affine: a subscript is then
generated as written (simplified by `flatten`, which keeps a cast but drops a
factor equal to `1`), its access range is not checked, and a guard is not
used to narrow what the bounds check covers. The mapper has no case for
`TypeCast`, so pymbolic raises `UnsupportedExpressionError`, a `ValueError`
nothing catches. And its `map_constant` takes `int(expr)`, so `0.5` is read as
`0`: `i * 0.5 >= 1` as `0 >= 1`, which holds nowhere and makes the bounds
check of the statement vacuous; `i < 1.5` as `i < 1`. A float that is an
integer is read as the integer, though the guard is computed in floating
point, which rounds where isl's integers do not: `i * 2.0**52 + 1.0 <= i *
2.0**52` reads as `1 <= 0`, and `np.float32(1.0) * i <= 2**24` as `i <=
2**24`, which holds at `i = 2**24 + 1` in single precision. And the domain
the guards are read over (`kernel.instruction.get_insn_domain`) has every
value argument the instruction reads as a parameter, an integer whatever its
dtype: for an integer `a`, `a - 1 < i < a` holds nowhere. The C loopy
generates evaluates the guard as written, so only the check is wrong.

**Local fix.** `loopty.verify.isl_reading.declining()`, a context manager, gives
the mapper a `map_type_cast` that raises `TypeError`, wraps its
`map_constant` to raise `TypeError` for a constant whose type is not an
integer's, a float that is an integer included, and replaces
`get_insn_domain` (which the bounds check imports where it runs) by one that
adds a value argument as a parameter only where its dtype is an integer's,
so that a guard naming a `Real` one names a variable the space does not
have, which `condition_to_set` declines as it declines a guard that reads an
array. Declining is always the safe direction: an expression loopy does not
read is generated as written, and a guard it does not read narrows nothing,
so the bounds check covers more points, not fewer. The module's source is
hashed into the targets' persistent hash with the others (note 20).

The readings apply inside the context and only in the thread that entered
it. Nothing is installed when loopty is imported: the first context in the
process installs the three in loopy, under a lock, and the last one to exit
puts loopy's own back, an exception included; contexts nest, and while the
readings are installed a thread outside every context reads with loopy's
own. So another user of loopy in the process, sumpy, pytential or a
Volumential kernel, has its kernels read, checked and generated as without
loopty, before, after and while loopty works: loopy's own reading of
`if i * 2.0 < n` lets its bounds check pass `x[2 * i]`, which loopty's
refuses (#148). loopty enters the context at these chokepoints, and every
path of its into loopy goes through one:

- `lower.lower_generic`, which builds every kernel loopty makes
  (`lp.make_kernel`, `lp.assume`, `lp.prioritize_loops`) and asks
  `isl_reading.affine_form` of each subscript, for `lower.lower`, for a
  schedule and for the executor given a kernel or a term;
- `schedule.Schedule`: building one and every public method
  (`isl_reading.declining_methods`), each step and `retarget` among them,
  which transform the kernel with loopy and read some of its expressions
  with loopy's reader (`aff_from_expr` in `schedule._counted`, for one), so
  `Schedule.kernel` and `Schedule.buildable` are made inside;
- `executor.LoopyExecutor.run`, in which loopy preprocesses the kernel, runs
  its bounds check, generates and compiles its code and runs it, and through
  which `LoopyExecutor.differential` and `loopty run` run it; and
  `executor.emit_code`, which `LoopyExecutor.emit_code` and `loopty run
  --emit-code` call;
- `isl_reading.affine_form` and `read_as_affine`, which enter it themselves.

The native and trace-faithful runs (`interpret`, `faithful`) call no loopy.
A kernel loopty built is written for the readings (its subscripts may hold a
cast, which loopy's own reader raises on), and loopy's code cache, whose key
does not say which readings made an entry, would serve code made outside to
a run inside, past the bounds check that refuses it. So loopty's three
targets refuse, with `isl_reading.ReadingsInactive`, to be preprocessed
(`TargetBase.preprocess`) or to have code generated
(`pre_codegen_entrypoint_check`) outside the context. A caller who hands
loopty's kernel to loopy itself, `lp.generate_code_v2(schedule.kernel)` or
`schedule.kernel.executor()`, does it inside `with declining():`, as the
tests and `wavefront_acoustic.py --bench` do. With the readings:

- a subscript is lowered with the widening the plan asks for wherever loopy
  would not read it as affine without it, or isl's affine form has a
  division (`isl_reading.affine_form`, asked of the index lowered
  unwidened): `x[loopty_mod_int64((int64_t) (i) * i, (int64_t) (n))]`. One
  loopy reads as affine with no division stays unwidened (`x[2 * i]`):
  loopy replaces it by the affine expression isl gives back, in its 32-bit
  index type, whatever it was written as, and checks its bounds, which a
  cast would stop, and under `-fwrapv` C computes a sum or a product modulo
  `2**32`, which gives the right cell for a subscript whose value is in
  bounds. A division of a wrapped intermediate does not, and isl keeps a
  multiple below half the divisor as it is: `x[(i * 499999) // 1000000]`
  was `x[(499999 * i) / 1000000]`, a negative cell from `i = 4295`, and is
  `x[loopty_floor_div_int64((int64_t) (i) * 499999, (int64_t) (1000000))]`.
  What the plan leaves in 32 bits, a sum of loop variables, sizes and small
  literals (`Promotion.index_sum`), counts as a widening left out, and in a
  subscript widened it has its first operand converted:
  `x[loopty_mod_int64((int64_t) (i) + k, (int64_t) (m))]`, where `i + k`
  wrapped round past `2**31`, and `x[(i + n) // 2]`, which loopy wrote
  `x[(i + n) / 2]` (#149). A conversion of a result back into a narrower
  type numpy computes in is kept in a subscript, as everywhere else, and
  makes loopy decline it: `x[(uint8_t) (s + i)]` of a `uint8` `s`, which
  loopy wrote `x[i + s]`, cell 256 where numpy takes `250 + 6` round to 0
  (#157);
- a substituted read keeps the value's conversions, the store's included, and
  loopy generates the subscript with them (`y[(int16_t) (t[i])]`); a store's
  widening keeps the value and is the last thing done to it, so a read in a
  subscript reads the value inside it, through a second substitution rule
  with the cast left out (`schedule._unconverted_in_subscripts`), and
  `x[n - 1 - i]` stays affine. The rewrite is loopy's uncached mapper: its
  `IdentityMapper` caches a result by the expression, so a read used as a
  value after the same read in a subscript was given the subscript's rule,
  and `q[i] * q[i]` of a 32-bit entry was computed in 32 bits;
- a guard computed in floating point, with a float literal or a `Real`
  scalar in it, is not read, and loopy checks an access under it at every
  point of its loop, as under a product of loop variables or an array's
  entry. It refuses an access it cannot show in bounds there, one the guard
  keeps in bounds included (`if i * 2.0 < n` over `x[2 * i]`, which the
  same guard in integers lets through), as it refused `if i * 0.5 < 2`
  before, from the wrong reading. loopy's `LoopyIndexError` names its own
  instruction, `'x[i + 4]' in instruction 'S0'`, and no fix, so loopty's
  executor and `emit_code` raise in its place `refusal.GuardNotRead`, a
  `LoopyIndexError` too, which names the statement, where the body wrote
  it, the guard, and the guard over integers isl finds that keeps every
  access loopy refused in bounds, with each size as the body reads it from
  an array's domain, `if i <= y.dom.size - 5` (#148). A statement
  whose guard is stated whole is left loopy's message.

## 24. loopy's assumptions of a kernel given none follow the hash seed

**Symptom.** `loopty run examples/wavefront_acoustic.py --emit-code` with a
cold cache prints one of two texts by `PYTHONHASHSEED`: `-4 + nt + nx` or
`-4 + nx + nt` in a bound, `-2 + nt >= 0 && -3 + nx >= 0` or the reverse in a
guard (#125). A warm cache serves the first process's text afterwards.

**Cause.** `lp.make_kernel` given no assumptions (its default is `""`) builds
the universe over `"[%s] -> { : }"` of `kernel.tools.get_outer_params(domains)`,
which is a `frozenset`, so the order of the assumptions' parameters is the
order the hash seed iterates the set in. isl orders the parameters of
everything code generation aligns with the assumptions by them, and writes the
sizes of a bound in that order.

**Local fix.** `lower_generic` passes `make_kernel` the universe itself, over
the parameters in the order the domains name them first, which is the
term's (`lower._no_assumptions`); a later `lp.assume` aligns its parameters
after them. Every example prints one text under five seeds, each with a cold
cache.


## 25. loopy types an integer operation as numpy promotes two arrays, and C computes it otherwise

**Symptom.** Kernels over numpy's integer types whose compiled run computes
something else than the native one, or does not compile, found by a sweep of
every pair of numpy integer types under every operator (#122, #123, #141):

- `a[i] * a[i] // 2` of an `np.int8` `a` is `8` natively at `a[i] = 100`, and
  `-120` compiled;
- `u[i] + k[i]` of a `uint32` `u` and an `int32` `k` is `-1` natively at
  `0 + -1`, and `4294967295` compiled, and `u[i] < k[i]` is true there;
- `k[i] + 3` of an `Int` `k`, stored into a real, does not wrap round at
  `2**63 - 1` compiled, and `k[i] ^ 3` stored so does not compile;
- `u[i] + 3` of a `uint32` `u` does not wrap round at `2**32` compiled;
- `a[i] + np.uint16(3)` of an `int8` `a` is `-2` natively at `a[i] = -5`,
  and `4294967294` compiled;
- `abs(k[i])` of an integer fails with `LoopyTypeError: abs does not support
  type <class 'numpy.float32'>`, and once it lowers, `1 >= abs(c[i])` of an
  `np.int32` `c` is false compiled at the smallest `int32`, where numpy's
  `abs` is that value;
- `1.0 * (k[i] * j[i])` of two integers is computed in double compiled, where
  numpy multiplies the integers first and wraps round.

**Cause.** Seven, each loopy's, pymbolic's or GCC's way and C's:

1. loopy infers the type of an operation as numpy promotes two arrays
   (`combine` in `loopy.type_inference`), and writes `+`, `*`, `^` and a
   comparison as C's operator, which C computes by its integer promotion and
   its usual arithmetic conversions: an integer narrower than `int` is
   computed as an `int`, and an unsigned one beside a signed one of as many
   bits is unsigned. loopy writes a cast only where the type it infers for
   the operand is not the one cast to (`wrap_in_typecast`), so
   `(int8_t) (a[i] * a[i])`, whose operand it takes to be an `int8`, was
   written without one.
2. loopy writes a Python number in the type context it is handed, and hands
   the operands of a sum or a product the context of the place the operation
   stands in: the assignee's, for a right-hand side. A literal beside
   integers stored into a real was written `3.0`.
3. loopy writes an integer literal of a numpy type wider than 31 bits with an
   `l`, a `np.uint32` included (`3ul`, "FIXME: This assumes a 32-bit
   architecture"), which C reads as an `unsigned long`, and one of an
   unsigned type with a `u`, a `np.uint8` or `np.uint16` included (`3u`),
   which C reads as an `unsigned int`, where it promotes a value of either
   type to an `int`.
4. loopy resolves `abs` as C's (`CMathCallable`), which takes an integer
   argument for a `float32` and refuses it.
5. loopy realizes a reduction inside a branch of an `If` under the `If`'s
   condition (`realize_reduction`), and evaluates the condition on the
   partial sum at every term: `acc < 0 ? -acc : acc` summed into the negative
   branch only the terms after which the sum so far was negative, with
   `if (acc_j < 0) acc_j_0 = acc_j_0 + k[j]` in the loop.
6. pymbolic prints a sum of sums and a product of products flat, since both
   are associative, and C adds and multiplies from the left.
7. GCC reads `k < 0 ? -1 * k : k` as its own `abs` (`ABS_EXPR`), which it
   takes to be non-negative whatever `-fwrapv` says, and folds a comparison
   of it by that, at `-O0` too: `1 >= abs(c)` is false at the smallest
   `int32` and `int64`. The branchless `(k ^ s) - s` it does not.

**Local fix.** `loopty.ir.promotion` types an operation written as C's operator
by C's conversions (`_c_result`) and one written as a function, `//`, `%`,
`<<`, `>>` and `**`, by loopy's (`_loopy_result`), and where numpy computes
in a numpy integer type the compiled run computes in it: the operands are
converted into it where C would take a signed one round, or loopy types the
operation otherwise than C computes it, and where that cannot do, under C's
promotion of a narrow type or beside a negative literal an unsigned type does
not hold, the result is converted back into it (`Step.result`), which wraps
round as numpy's does. loopty's targets write a conversion into a type
narrower than `int` whatever loopy infers (`NumpyArithmetic.map_type_cast`).
A comparison of integers, which numpy decides exactly whatever their types,
compares a negative operand's sign first where C would compare it as an
unsigned value (`k[i] >= 0 && u[i] < k[i]`, `Step.sign`). A sum, a product,
an `^` or a comparison of integers hands its operands the integer context
`"i"`, and any other one the context of its operands that are no Python
number, as numpy computes it, and not loopy's type for the whole, which
takes a `float32` beside an integer literal of 32 bits or more for a double
(`NumpyArithmetic._literal_context`); a `np.uint32` literal is written
`3u` and a `np.uint8` or `np.uint16` one as the `int` C promotes it to, `3`
(`NumpyArithmetic.map_constant`). `abs` of an integer is written without a
branch, `(k ^ s) - s` with `s = k >> 63` (`>> 31` in C's `int`), and of a
truth value or an unsigned integer as the operand
(`ExpressionLowerer._absolute`). Without a branch there is no `If`, whose
condition loopy's bounds check reads into isl as it reads a guard on the
loops (`check_bounds` and `condition_to_set`), and whose reader raised on
the cast that widens `i * i` in `abs(i * i - m)`. loopty's printer
brackets a sum or a product that stands after the first operand of another
(`lower._CText`). A term nested to the left prints as before. Of the
examples' code, only `fusion.py`'s substituted kernel changes in what it
computes, by a bracket around a product it subtracts, which rounds alike;
the guards of the tiled, blocked and diamond schedules in `stencil_skew.py`
and `wavefront_acoustic.py` gain brackets in their index arithmetic, which
computes the same 32-bit values.

pymbolic builds `a - b` as `a + -1 * b`, and the term then negates `b` in its
own type before adding, where numpy subtracts in the type of the two: `-1 *
b[i]` of an `int8` `-128` is itself, and of a `uint32` it is taken round.
And it builds `a + -b` the same way, and `u - 1` and `u + -1` as one node,
which numpy computes otherwise (#151). So the trace builds every `-` the
body writes as a `term.Difference`, a subclass of lanky's sum whose last term
is subtracted: while a body is traced, in the thread tracing it, lanky's
`SymbolicMixin.__sub__` and `__rsub__` are wrapped to mark the sum they
build, and put back when the last trace is done (`trace._writing_differences`,
as `isl_reading.declining` installs readings in loopy). A difference plans
the negation it subtracts as the difference it stands for
(`Promotion._subtracted`), negating `b` in the difference's type, a literal
as its negation, and the interpreter subtracts it (`interpret._Run.sum`);
any other sum adds a negation as numpy's negation of its operand in the
operand's own type, `(int8_t) (-1 * a[i])`, and a literal as it is, which
numpy refuses where the operand's type does not hold it (`u[i] + -1`), and
the trace with it. A numpy scalar subtracted is kept as written, as `-1 *
np.uint8(3)`, since pymbolic's `-` negates it in its own type, to
`np.uint8(253)`. C has no literal of the smallest `int32`: `-2147483648` is
the negation of `2147483648`, a `long`, so `k[i] + -2147483648` of an
`int32` `k` was computed in 64 bits; loopty's C target writes it as
`(-2147483647 - 1)`, and the smallest `int64` as `(-9223372036854775807l -
1)` (`operations.NumpyArithmetic.map_constant`). Its OpenCL target uses
the same signed literal and computes the sum in unsigned arithmetic of the
appropriate width. Reinterpreting the low bits as signed gives NumPy's
wrapped sum before any outer operation widens it (#174). pymbolic builds
`x[i] - 0` as `x[i] + 0` and
`x[i] - i` as `x[i] + -1 * i`, the integer `0` at `i = 0`, and C's `-0.0 + 0`
is `0.0` where numpy's `-0.0 - 0` is `-0.0`: a real difference writes a
subtracted integer zero as `-0.0` in its precision
(`lower._subtracted_zero`) and converts a subtracted Python int into the
real's type before negating it, `-1.0 * (double) (i)`
(`Promotion._subtracted`). A truth value subtracted, `k[i] - True`, is kept
as written, as `-1 * True`, so that `b[i] - True` of a truth value is refused
as a difference of two; pymbolic takes no truth value as an operand, and
loopy failed on it with an `AssertionError`, so the trace refuses it, naming
the integer.

**What it does not cover.** A subscript loopy reads as affine with no
division is left in loopy's 32-bit index type, unwidened (note 23); one in a
narrow type keeps its conversion back into it, and is not read (#157). An
`If`, whose branches C converts to one type, is not planned: a body cannot
write one, and `abs` of an integer lowers without one; `abs` of a real in a
guard is one whose branches are of the real's type (note 20). The written
`-1 * u[i]` of an unsigned `u` carries an explicit multiplication in the
trace. NumPy refuses the negative Python literal in that operation, and the
trace names the same refusal. Unary `-u[i]` keeps its unsigned wrap (#168).
loopy maps a subexpression of an instruction to the result of an equal one
of an earlier instruction (`lp.make_kernel` caches by the expression), and
pymbolic finds `np.uint64(1)` equal to `np.float64(1.0)`: `-1 * 1ul` in one
statement was generated as the `-1.0 * 1.0` of another (#170). Loopty now
identifies such collisions before `make_kernel`, preserves the dtype and exact
bits of each differing literal, and emits each with its own target type. A term built
outside a trace, by hand, has no differences, and its sums are read as
written. A comparison of `abs` of an element traces, on either side
(`abs(k[i]) > 2`, `127 == abs(c[i])`): since lanky 0.2.0,
`abs` of a term is lanky's `Abs`, where before it was pymbolic's call, which
has no order (xywei/lanky#94).

## 26. Complex values are structs on the OpenCL target, which `==` does not compare

**Symptom.** `b[i] = (z[i] == w[i]) | (z[i] != 3.0)` of two `np.complex128`
arrays compiles and agrees with numpy on the C target, and does not build on
the OpenCL target: `invalid operands to binary expression ('const __global
cdouble_t' and 'const __global cdouble_t')`. `np.complex64` fails the same
way, with `cfloat_t` (#158).

**Cause.** pyopencl's complex types (`pyopencl-complex.h`) are structs of two
reals, and OpenCL C has no `==` or `!=` for a struct. loopy's PyOpenCL
expression mapper writes complex sums, products, quotients and powers as
calls of the header's functions (`cdouble_add`, `cdouble_mul`, ...), and a
comparison as C's operator, as its C mapper does. C99's complex types have
`==` and `!=`, so only the device target fails.

**Local fix.** `lower._OpenCLExpressions.map_comparison` writes `==` and `!=`
of complex operands part by part, as numpy compares: `cdouble_real(z[i]) ==
cdouble_real(w[i]) && cdouble_imag(z[i]) == cdouble_imag(w[i])`, with `||`
and `!=` for `!=`, so a NaN part makes `==` false and `!=` true. Each
operand is converted first into the complex type numpy compares in, which is
the one loopy infers for the difference (`cdouble_cast(z[i])` of a
`complex64` beside a double); a real operand is compared with the real part
and `0` with the imaginary part, and a complex literal by its parts. The
mapper is the target's, so a schedule retargeted to OpenCL gets it too.

Ordering compares the real parts first and breaks ties with the imaginary
parts, in NumPy's common precision. A NaN in the part being compared makes
the ordering false. A NaN imaginary part is consulted only on a real tie
(#163).

## 27. loopy types an elementary function of an integer, or a complex part of a real, otherwise than numpy

**Symptom.** `y[i] = sqrt(k[i])` of an integer `k`, with `loopty.math`'s
`sqrt`, is a double natively, and loopy refuses it on the C target (`sqrt
does not support type float32`) and computes it in single precision on
OpenCL. `real(x[i])` of a double is `creal(x[i])` on the C target, a
conversion to a complex number and back, and `imag(x[i])` `cimag` of one.

**Cause.** loopy's math callables (`CMathCallable`, `OpenCLCallable`) take an
integer operand for a `float32`, and the C one then finds no `float32` name
for the real type of an integer. numpy computes a function of an integer in
the narrowest floating type that holds it: a double for 32 and 64 bits, a
`float32` for 16, a `float16` for 8 and for a truth value. loopy's C callable
prefixes `c` to `real` and `imag` whatever the operand.

**Local fix.** `lower.ExpressionLowerer._math` writes each function in the
type numpy computes it in (`promotion._math_compiled`): of a complex operand
the library's call; of any other, the operand converted into numpy's type
first, `sqrt((double) (k[i]))`, and `real` and `conj` as the operand itself,
`imag` as a zero, in that type. A function numpy computes in `float16`, which
neither target has, is refused by the trace, naming `sqrt(1.0 * k[i])`.

**What it does not cover.** A function of a complex number is the target
library's (`csqrt`, `clog`, ... on C, pyopencl's `cdouble_sqrt`, ... on
OpenCL), and numpy computes its own: the two agree to the `approx` tolerance,
not bit for bit. On the real axis the OpenCL complex square root preserves
the sign of the imaginary zero, so `sqrt(complex(-4, -0.0))` gives `-2j`
and the positive-zero input gives `+2j` (#196). `sqrt`, `real`, `imag` and
`conj` of a real agree bit for bit. loopy's plain OpenCL target has no
complex functions at all; loopty's OpenCL target is pyopencl's.

## 28. loopy's invoker warns about a size it finds another way

**Symptom.** The first run of a kernel with an array of four axes over
`Fin[m]` three times, or a triangle boxed over `Fin[q] x Fin[q]`, prints
`ParameterFinderWarning: Unable to generate code to automatically find 'm'
from 'u': nonlinear expression`, and then runs and agrees with the native
run. A warm run prints nothing, since the invoker is cached.

**Cause.** loopy's invoker finds each size the caller does not pass from the
arrays, an equation per shape and stride, and warns about each equation it
cannot solve. `u`'s strides state `m` as `m * m` and `m * m * m`, which are
not affine, and its shape states it as `m`, which is solved.

**Local fix.** `executor._quiet_parameter_finder` silences the warning while
`LoopyExecutor` calls a kernel. A size no equation finds is an error when the
kernel is called, which it leaves alone.

## 29. loopy writes a non-finite initializer with macros it does not include, and a complex infinity as a nan

**Symptom.** A constant table (`loopty.table`) of `[1.0, inf]` lowers to
`static double S[2] = { 1.0, INFINITY };`, which does not compile on the C
target. A complex one of `complex(1, inf)` is written `1.0 + INFINITY * I`,
which is `nan + inf i`. A `nan` makes pytools warn about cache keys
(`NanKeyWarning`, `CollisionWarning`).

**Cause.** loopy writes a temporary's initializer value by value, with the
macros `NAN` and `INFINITY`, which `math.h` defines, and never includes
`math.h` (as for `pow`, note 2). It writes a complex value as `re + im * I`,
and `inf * I` multiplies the zero real part of `I` by an infinity. A `nan`
compares unequal to itself, so a kernel holding one is not equal to itself
as a cache key.

**Local fix.** A table containing a NaN or infinity stores unsigned words
in its compiled initializer. Each read restores the original dtype and bits.
C copies the words into the scalar representation, and OpenCL reinterprets
the words of each component. The words also preserve NaN payloads in Loopy's
cache keys.

## 30. loopy writes a window's remainder as a division, and keeps a private array on the stack

**Symptom.** A window kept with modulo addressing (`Schedule.contract`)
indexes `f_window[j % 3]`, and loopy's C reads `f_window[j + -3 * (j /
3)]`, and `f_window[1 + j + -3 * ((1 + j) / 3)]` for `f[j - 2]`.

**Cause.** loopy simplifies an index through isl, which has no remainder,
and writes `j - 3 * floor(j / 3)` back with C's `/`. C's division truncates,
which is floor division only for a numerator that is not negative; loopy
knows it is not from the loop's domain (`j >= 0`, and `j >= 2` under the
guard of the read of `f[j - 2]`, which isl moves to `(j + 1) % 3`). The value
is the remainder.

**Local fix.** None needed. A window along a loop with every access at a
fixed distance from it can be a shift register instead (`registers=True`,
the default on OpenCL), whose every index is a number: `f_window[0] =
f_window[1]` at each step, and `f_window[2]`, `f_window[0]` for the reads. A
window whose extents are numbers is a private temporary, on the stack on the
C target and in registers on a device; one whose extent is a size, a row of
`n` cells, is a variable-length array on the C target and a global temporary
on OpenCL, where a private array has to have a constant size.

## 31. loopy's atomic updates: none on the C target, four dtypes on OpenCL, and every access atomic

**Symptom.** A kernel whose update `y[cell[c, k]] = y[cell[c, k]] + yl[c, k]`
is given `atomicity=(lp.AtomicUpdate("y"),)` raises `NotImplementedError`
when its code is generated for the C target, and on OpenCL for a `complex128`
or an `int8` `y`. On OpenCL, with `y` declared for atomics
(`for_atomic=True`), an instruction that reads `y` or writes it without an
atomicity of its own fails loopy's check: "atomic variable(s) 'y' in
instruction ... used in non-atomic access". So does a sum of `y`, given
`AtomicLoad("y")`, with the same message about its accumulator,
`'acc_i_0' in instruction 'S2_i_0_init'`.

**Cause.** loopy's C builder (`CFamilyASTBuilder.emit_atomic_update`) has no
atomics: its C code runs in one thread. Its OpenCL builder writes an update
as a compare-and-swap loop, `atomic_cmpxchg` or `atom_cmpxchg` on the bits
of the value, for `int32`, `int64`, `float32` and `float64` alone, and
enables `cl_khr_int64_base_atomics` for the eight-byte ones. The loop reads
the cell, computes the right-hand side with the cell's read replaced by the
value read, and stores it if the cell still holds that value; it finds the
read by comparing the assignee with the right-hand side, so the two have to
be the same expression. `check_atomic_loads` asks every access to an array
declared for atomics to declare its atomicity. And loopy types an
expression of an atomic array as atomic: a sum's accumulator, typed by its
body, is declared for atomics, and its start is a plain assignment.

**Local fix.** `Schedule.atomic(k.y)` changes the kernel on OpenCL only.
`y` is declared for atomics; each update becomes `AtomicUpdate`, any other
write `AtomicInit` and any read `AtomicLoad`; and a read is cast to the
array's own dtype, `(double) (y[i_0])`, so that nothing computed from it is
typed as atomic. The lowering writes an update's right-hand side with the
cell's read as the assignee, which is how the trace records it
(`loopty.ir.term.Stmt`). On the C target the step changes the checks and not the
code, since one thread makes every update atomic. An array of any other
dtype is a `buildable` fact refuted on OpenCL, naming the four.

## 32. A sum's domain that names a loop puts the sum inside it, an `ilp` lane included

**Symptom.** `Schedule(along_s).split(along_s.q, 3).tag(along_s.q.inner, "ilp")`, with
`along_s` of `examples/hexahedra.py` summing `Fs[q, j, b] * v[q, e, k, b, i]`
over `b in Fs.dom[q, j]`, generated three loops over `b`, one per lane, each
updating its own accumulator and storing it before the next began:

```c
for (int b = 0; b <= 3; ++b)
  acc_b[0] = acc_b[0] + Fs[4 * lid(1) + b] * v[...];
vs[...] = acc_b[0];
for (int b = 0; b <= 3; ++b)
  acc_b[1] = acc_b[1] + Fs[16 + 4 * lid(1) + b] * v[...];
...
```

The same kernel in plain loopy, with one domain `{ [e, k, j, i, b, q_outer,
q_inner] : ... }`, has one loop over `b` with the three updates in it, which
is the instruction-level parallelism the tag asks for. On a GPU the weak
divergence at order 6 ran at 0.91 of plain loopy's throughput (#264).
sumpy's tile on the C target in `examples/layer_potential.py`, its 16 targets
an `ilp` loop, had a loop over the sources per target.

**Cause.** The tracer records a sum's domain with the loops around its
statement as leading dimensions, so that a ragged bound can read the row,
and `_domain_over` makes them parameters: `[e, k, j, i, q] -> { [b] : ...
}`. loopy nests a domain inside the loop of every iname its parameters name
(`parents_per_domain`), and `split_iname` rewrites `q` there into `q_outer`
and `q_inner`. A loop that runs in sequence holds the sum anyway, so nothing
showed until a loop that is not a loop, an `ilp` lane, was named: loopy
opens the sum's loop inside each lane it unrolls.

**Local fix.** `_Builder._loops_left_out` states a sum's domain over the loops
its bounds read and no others. isl's gist of the domain against its
statement's domain drops what the statement's loops already say, and a loop
the gist no longer names is left out (`_without_loops_ignored`); the result is
checked to be the same set wherever the statement's domain holds, which is
wherever loopy runs the sum's update, since the update carries the statement's
own predicates (`realize_reduction` gives it `insn.predicates`). Over a box,
`b` is `[n] -> { [b] : 0 <= b < n }` and its loop holds every lane. So does a
sum under an affine `if` on its row, which narrows the statement's domain,
and one bounded by a scalar, which a call fixes as it fixes a size. A bound
that reads a loop keeps it: a triangle's `j < i + 1`, or a clause the sum is
narrowed by, keeps the sum nested in that loop, a loop of the sum per lane
where the loop is an `ilp` one. A domain that names a ragged row's length,
which is assigned inside the row's loop, keeps every loop, as before, and so
does the sum of a statement that never runs (an `if` that holds nowhere):
within an empty set every set is the same one, and the gist would make the
domain unbounded. The facts are those of the term, and the device code of
every other shape the S1 driver times is the same as before.

## 33. A sum's body is evaluated at every term, operands that read none of its binders included

**Symptom.** `examples/l2p.py`'s `evaluate` computes each target's offset
from its box's centre as Python locals before the Taylor sum,

```python
x = (tx[box, target] - cx[box]) / rscale
y = (ty[box, target] - cy[box]) / rscale
pot[box, target] = SCALING * reduce_sum(
    R[box, a, b] * ipow(x, a) * ipow(y, b) * INV_FACT[a] * INV_FACT[b] ...
```

and the C and the OpenCL loopy generated computed both at every term of the
triangle, two divisions and four loads per term:

```c
acc_a_1_b_1 = acc_a_1_b_1 + R_window[11 * a_1 + b_1] * loopy_pow_float64_int64((tx[off_cnt[box] + target] + -1.0 * cx[box]) / rscale, a_1) * ...
```

The loop form of `contracted` was 1.37x plain loopy's on the H200 at order
10, and plain loopy with `x` and `y` written into the sum
(`benchmarks/l2p.py --variant inline`) was as slow; unrolled, the compilers
fold the repeated terms and the two were at parity (#270).

**Cause.** The trace reads a local into the summand: what loopty lowers is
the expression, not the name, and a loopy reduction evaluates its body as
written at each term. loopy moves nothing out of a sum, and neither GCC nor
the CUDA compiler took the loads and the divisions out of the triangle's
loops.

**Local fix.** `loopty.schedule.hoist.hoist_invariants` lowers an operand of a sum
that reads none of its binders, nor an enclosing sum's, into a private
temporary, assigned in the statement's loops before the sum, as a loopy
author writes `<> x = ...`:

```c
invariant_0 = (tx[off_cnt[box] + target] + -1.0 * cx[box]) / rscale;
invariant_1 = (ty[off_cnt[box] + target] + -1.0 * cy[box]) / rscale;
for (int32_t a_1 = 0; a_1 <= 10; ++a_1)
  for (int32_t b_1 = 0; b_1 <= 10 + -1 * a_1; ++b_1)
    acc_a_1_b_1 = acc_a_1_b_1 + R_window[11 * a_1 + b_1] * loopy_pow_float64_int64(invariant_0, a_1) * ...
```

It runs on the kernel code is generated from, `Schedule.kernel` after every
step and a kernel run without a schedule, so no step and no fact sees the
temporaries, and loopy privatizes one along an `ilp` loop as it does any
private temporary (`invariant_0[16]` in `layer_potential.py`'s tile). It keeps
the bits and the reads:

- Only a whole operand moves, or the leading operands of a real sum or
  product, which C computes first: `h * w[i] * f[j]` is `(h * w[i]) *
  f[j]`, and `f[j] * h * w[i]` keeps both products in the sum. A floating or
  complex one only, of the type every operation from the sum down to it is
  written in: loopy writes a Python number in the type context it is
  handed (note 25), and a temporary's context is its own type, so a
  `float32` operand of a double sum stays.
- Nothing moves out of a conditional, an `and` or an `or`, which evaluate a
  part only sometimes, out of a subscript, which loopy reads as affine, or
  out of a substitution, whose body loopy expands later. Nor out of a
  statement with a sum on a local axis: loopy runs that statement on the
  axis (`realize_reduction`) and refuses an instruction that does not run
  on every local axis of its kernel (`check_for_unused_hw_axes_in_insns`),
  as a temporary of the statement's loops alone would not.
- The temporary is assigned under the statement's predicates, after what the
  statement waits for, where the sum computed the operand at each of its
  terms, of which there may be none. An operand that reads arrays moves
  where loopy's own check of an instruction's reads finds every cell it
  reads inside its array at every instance of the statement, or where isl
  finds that the sum has a term at every instance. `x[i - 1]` in a sum over
  `Fin[i]` stays: `i = 0` has no term, and `x[-1]` is no cell.

An operand of an inner sum that reads an outer sum's binder stays: an
instruction cannot run inside another's sum.

## 34. The C target's compiler leaves its build directory in `$TMPDIR`

**Symptom.** Every process that made a C target left a `tmp_loopy*`
directory in `$TMPDIR` per target, each with the generated `code.c` and the
built `.so`, and an empty one where nothing was compiled: `loopty run
examples/l2p.py` left four, `lanky check` on it one, and a smoke test of the
five demos 136 (#335). They add up with every run, until a shared `/tmp`
runs out of inodes.

**Cause.** `lp.ExecutableCTarget()` makes a `CCompiler`
(`loopy/target/c/c_execution.py`), whose `__init__` calls
`tempfile.mkdtemp(prefix="tmp_loopy")` and keeps the path as `tempdir`.
codepy builds every kernel of the target there and keeps its cache there,
keyed by the source and the toolchain's command line. Nothing removes the
directory. loopty made a target with each kernel it lowers, and so a
compiler and a directory, whether anything was built or not.

**Local fix.** Every `InProcessCTarget` builds with the one compiler of its
process, `lower._ProcessCompiler`, a `CCompiler` whose directory the process
removes when it exits (`atexit`).

- Not earlier. A library a kernel was loaded from stays mapped into the
  process, so removing its file at exit takes nothing from a kernel still in
  use; but codepy, building into a cache directory that is gone, waits
  forever for a lock file it cannot create there.
- The kernels of every target share codepy's cache in the one directory,
  which its key makes safe: the command line it hashes holds the kernel's
  build options. A kernel built twice in a process is compiled once, where
  each target compiled it again before. For that, the compiler names the
  source `code.c`, relative, where loopy's `build` names it by its absolute
  path in the directory: codepy keeps a kernel's source in the entry of its
  cache by joining the name to the entry, an absolute path joins as itself,
  and every kernel's source went to one file. A kernel built again after
  another then failed codepy's check of the source it kept, warned "hash
  collision in compiler cache" and was compiled again.
- A forked process makes its own directory on its first build. A build in an
  application exit handler that runs after cleanup uses a temporary directory
  for that call.
- loopy's persistent caches (`preprocess_program`'s, the typed-and-scheduled
  one) pickle kernels with their targets, and a target with its compiler, so a
  target read back in a later process would build in the directory of the
  process that wrote it, which is gone. An `InProcessCTarget` is pickled
  without its compiler and read back with the reading process's, one pickled
  by loopty 0.4.0 or before included.

loopy itself is not patched: an `lp.ExecutableCTarget` made outside loopty,
as the benchmarks' plain-loopy baselines are, still leaves its directory. A
process that ends without running its exit handlers (a signal, `os._exit`, a
crash in compiled code) leaves its one directory too.

## 35. `-std=c99` keeps POSIX's Bessel functions out of `math.h`

**Symptom.** A kernel that calls `bessel_jn` on loopy's
`ExecutableCWithGNULibcTarget` does not compile with GCC 14 or later:
"implicit declaration of function 'jn'". With an older GCC it compiles with
a warning, and `jn` is taken to return an `int`, so the kernel computes
garbage.

**Cause.** loopy's C compiler builds with `-std=c99`, which defines
`__STRICT_ANSI__`, and glibc's `math.h` then declares only what ISO C99
has. `jn`, `yn`, `jnf` and `ynf` are POSIX's (X/Open's), declared under
`_DEFAULT_SOURCE` or `_XOPEN_SOURCE`, so the `#include <math.h>` loopy's
`GNULibcCallable` adds declares none of them. C99 has no implicit
declarations, and GCC 14 made that an error.

**Local fix.** A library function (`loopty.library`) that the C target
calls through `math.h` is declared after the include, from its sorts, as C's
`int` and `double` (`float` for its single-precision symbol): `double
jn(int, double);`. The declaration agrees with glibc's, so it is harmless
where `math.h` declares the function too, `expm1` say. A function declared
by a header of the user's own (`c_include=`) is left to that header. A
feature macro would not do: it has to come before the first system header,
and loopy's preambles include `stdint.h` before it.

loopy itself is not patched: its own `bessel_jn` and `bessel_yn` on the
GNU libc target still need the declaration given as a preamble, as
`tests/test_library.py` does for the kernel it compares loopty's with.

## 36. GCC keeps a loop scalar when a `where` holds a division

**Symptom.** A kernel whose value is
`where(ok, w[i] * (1.0 / sqrt(where(ok, r[i], 1.0))), 0.0)`, built with
`with_host_isa()`, runs one element at a time: `-fopt-info-vec-all` says "not
vectorized: unsupported control flow in loop". The same loop without the
`where` vectorizes. A plain ratio, `where(ok, w[i] / r[i], 0.0)`, depends on
the vector instructions: on an x86-64 CPU with AVX-512 GCC vectorized it
under its defaults (likely by dividing in masked lanes only), so there the
test of the ratio passes with or without the fix below; elsewhere it may
stay scalar as well.

**Cause.** loopy writes `where` as C's conditional expression, which
evaluates one arm. To use vector lanes GCC computes both arms and keeps one
per lane, which evaluates the division at points where the source does not.
Under GCC's default `-ftrapping-math` a floating-point operation may trap,
so GCC does not evaluate it where the source does not, and it leaves the
loop scalar.

**Local fix.** `Schedule.with_host_isa()` adds `-fno-trapping-math`. It tells
GCC that no floating-point operation traps, which holds in the default
floating-point environment every build runs in; it changes no value
(`-funsafe-math-optimizations` and the flags `loopty.verify.artifact` refuses are
other flags). A loop like the one above is then vectorized: on an x86-64 CPU
with AVX-512 the inverse-root form, over 2**20 elements on one thread, ran 5.7
times faster. A build without `with_host_isa()` keeps GCC's defaults; there
the branch-free form
`w[i] * (1.0 / sqrt(fmax(r[i], tiny))) * where(r[i] > tiny, 1.0, 0.0)` is
the one GCC vectorizes. `tests/test_host_isa_where.py` compiles the emitted
source with the build's flags and asks GCC.

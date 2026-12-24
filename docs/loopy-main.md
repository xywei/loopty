# Running on loopy main

loopy's main branch keeps a kernel's domains as
[namedisl](https://github.com/inducer/namedisl) sets (loopy #1023): isl
objects whose dimensions are known by name, which loopy's maintainers and
sumpy, pytato and arraycontext already run on. No release of loopy carries it
yet. One release of loopty runs on both loopies: loopy 2025.2, which is what
`pip install loopty` gets, and loopy's main branch, for a project that pins
it, such as a library whose own kernels need loopy main. loopty then installs
in that project's environment, next to its loopy.

Nothing a user writes changes. Every example prints the same ledger on both,
row for row, and the compiled runs agree with the native ones as before; the
code loopy generates differs in the ways listed below.

## Install next to loopy main

loopty's requirements admit both loopies: `loopy>=2025.2,<2026.2` (loopy main
calls itself 2026.1) and `islpy>=2025.2.5,<2026.2`, which both loopies run on.
loopty does not ask for namedisl; loopy main brings it. So a project that pins
loopy main can add loopty to its requirements, and its lock holds both. By
hand, in an environment that has loopty:

```sh
python -m pip install \
  "loopy @ git+https://github.com/inducer/loopy.git@24a2da6ad55c29cab8995d7adfa28d552f46ebb5" \
  "islpy==2026.1" "namedisl==2026.1.1"
loopty --version
```

`loopty --version` says which loopy loopty runs on, and whether its domains
are namedisl sets:

```text
loopty 0.16.1 on loopy 2026.1 (namedisl domains)
```

On loopy 2025.2 it says `(islpy domains)`. In a development checkout, put the
pair over the lock and keep uv from syncing it back:

```sh
uv sync --group dev --python 3.13
uv pip install \
  "loopy @ git+https://github.com/inducer/loopy.git@24a2da6ad55c29cab8995d7adfa28d552f46ebb5" \
  "islpy==2026.1" "namedisl==2026.1.1"
uv run --no-sync pytest -q
```

## The pairs loopty runs on

| loopy | islpy | loopty |
|---|---|---|
| 2025.2 | 2025.2.5 to 2026.1 | runs; domains are islpy sets |
| main (2026.1), with namedisl 2026.1.1 | 2025.2.5 to 2026.1 | runs; domains are namedisl sets |
| 2025.2 | 2026.2 or later | refuses when it first imports loopy |

loopy 2025.2 calls `Aff.is_equal` while it generates code for a tiled loop
nest, and islpy 2026.2 removed it (note 4 of [loopy-notes.md](loopy-notes.md)).
loopty's requirements keep pip from choosing that pair. Where an environment
has it anyway, the first name of loopty that needs loopy refuses, in words,
before loopy can fail from inside:

```text
loopty.verify.named.UnsupportedPair: loopy 2025.2 needs islpy below 2026.2, which
removed a method it calls; this environment has islpy 2026.2.2. Install
islpy<2026.2 (pip install 'islpy<2026.2'), or loopy from its main branch.
```

CI runs the suite on each pair it supports (`.github/workflows/ci.yml`):

- loopy 2025.2 with islpy 2025.2.5, on Python 3.12 and 3.13;
- loopy 2025.2 with islpy 2026.1, on Python 3.12 and 3.13, with the three
  commands of every example;
- loopy main at `24a2da6` with islpy 2026.1 and namedisl 2026.1.1, on Python
  3.13, with the three commands of every example;
- a smoke at loopy main's `8807bdd`, an earlier commit downstream projects pin:
  the tests of the crossing and the worked example;
- loopy main's head, which may fail without blocking a merge: a change
  upstream shows there before anyone meets it.

Each leg puts its pair over the lock with `uv pip install`, since one lock
cannot hold two loopies. The transcripts in the documentation are checked on
every leg but the smoke, and are the same on both loopies.

## How loopty tells which loopy it runs on

`loopty.verify.named.NAMEDISL` is decided once, when loopty first imports loopy:
loopy's version (2026.1 or later) and whether namedisl imports. When the two
disagree, or loopy's version cannot be read, a tiny kernel's domain is asked
for its type. namedisl is imported only when `NAMEDISL` holds.

## Where loopty meets namedisl

`loopty.verify.named` is the one module that does, and the one that asks which loopy
this is. loopty's own analysis (`flow`, `typing`, `hypotheses`, `oracle`,
`domain`, `dataflow`) stays on islpy: it builds isl objects from text, reasons
by position where it means to (the padded instance space, with the
statement's index in it), and wants a mismatch of dimensions to fail, where
namedisl aligns two objects by name and gives a name one side lacks an
unconstrained dimension. Its objects already keep namedisl's invariants,
every dimension named and no two alike (`loopty.ir.names`), so they cross without
loss.

| | what it does |
|---|---|
| `to_named(obj)`, `to_named_set(obj)` | an isl object loopty built, given to loopy: a domain, the assumptions, a set loopy writes as a condition |
| `as_isl(obj)`, `as_isl_set(obj)` | an object loopy keeps or computes, a domain or a loop's bounds, read by loopty |
| `domains_of(entry)`, `with_domains(entry, domains)` | a kernel's domains, read and written as islpy |
| `guarded_domain(entry, loops, guards)` | the domain loopy's bounds check reads a statement's accesses over, with the kernel's assumptions and the statement's guards |
| `param_names`, `with_params`, `universe_like`, `condition_to_set` | the steps of such a domain, in loopy's own kind of set |
| `aff_from_expr(space, expr)`, `reads_over(space)`, `slab(space, axis, extent)` | loopy's reader of an affine expression, asked over an islpy space, and an array's box on one axis read by it |

On loopy 2025.2 each of these gives its argument back as it is, or asks loopy
2025.2 what loopty asked it before there were two loopies (`slab` is its
`make_slab`). On loopy main each takes an object already on its side as it
is. A domain comes back as an `isl.Set` on loopy main, where loopy 2025.2
keeps an `isl.BasicSet`; `as_isl_set` gives a set on both.

Code that reads a kernel's domains or bounds, or calls loopy's reader, goes
through `loopty.verify.named`, and its tests run on both legs. A test that compares
generated code or a message loopy writes accepts each loopy's form, chosen by
`NAMEDISL`.

## What changes on loopy main, and what loopty does

1. **Domains and assumptions are namedisl sets**, and `lp.assume` deprecates
   a raw islpy set (to stop working in 2028). loopty crosses at
   `loopty.verify.named`, in `lower.lower_generic` (the kernel's domains, its
   assumptions, a narrowed statement's predicate), in the affine rewrite and
   the counted loops of `schedule`, in the buildability checks that read a
   kernel's domains, and in the hoisting of a sum's invariant operands
   (`loopty.schedule.hoist`, item 10).
2. **loopy's reader takes a mapping of names**, `aff_from_expr(vars_to_aff,
   expr)` where 2025.2 takes a space, and its guard,
   `with_aff_conversion_guard`, no longer catches a `TypeError`. On loopy
   main the readings of `loopty.verify.isl_reading` (note 23) decline with loopy's
   own `ExpressionToAffineConversionError`, as loopy declines a call, and a
   fourth reading turns the `TypeError` an operator isl has none of raises
   back into a decline: `if i < i ^ 1:` failed in loopy's bounds check
   without it. The guard is replaced only inside `declining()`, like the
   other three. On loopy 2025.2 the readings decline with a `TypeError`, which
   its guard catches, and loopty's check of a piecewise shape, `min(n, m)`,
   is installed in place of the guard, since loopy main's bounds check reads
   such a shape itself.
3. **The bounds check sees every size.** loopy main checks an access over its
   instruction's domain intersected with the kernel's assumptions, aligned by
   name, which brings in every parameter; 2025.2 leaves the assumptions out
   when they say nothing. So `off[0] = 0` in a scan, outside every loop, is
   checked against `off: Arr[Fin[n + 1], Nat]`, and holds only for `n >= 0`.
   loopty tells loopy, on both loopies, that every size is non-negative,
   always, which the contract enforces (`contract.sizes_not_negative`) and
   every fact assumes. It also tells loopy the length of a flat temporary
   whose box volume is affine and exact. A kernel whose own ledger refutes
   such an access, `y[0]` of `y: Arr[Fin[n], ...]`, is refused by loopy main
   too.
4. **`lp.map_domain` maps the diamond.** It takes a map that is not
   unimodular, and loops over every `b` with a parity test in the innermost
   loop; `lp.affine_map_inames` is gone. loopty keeps its own rewrite, whose
   map is the one the checker decided and whose counted loops have no parity
   test (note 13).
5. **Two vectorized schedules generate code.** A ragged row's length read in
   a `vec` loop, and a sum on a local axis inside one, make loopy 2025.2 raise
   from code generation; loopy main writes OpenCL for them that does not
   compile (a vector as a loop's bound; the vectorized loop's variable never
   declared). `buildable` refuses both on both loopies, and says "loopy cannot
   generate working code for it" (note 14).
6. **Messages.** loopy main names the index of an access `_lpy_s0` in its
   bounds check's message, where 2025.2 writes `i0`, and words an access
   outside a piecewise shape as out of bounds, where loopty's own check on
   2025.2 says it "reaches" cells "outside" the shape.
7. **The order of a domain's loops** is namedisl's, not the nest's: a tile
   of `r` and `c` gives `[r_inner, r_outer, c_outer, c_inner]`. loopty reads
   a domain's loops by name:
   - a stride's offset (`Schedule.strides`) names the loops outermost first
     on both loopies, `2*b_inner_step - a_outer - b_outer - a_inner` for the
     tiled diamond;
   - `fuse` cuts the producer's domain after the fused loops wherever they
     sit in it (#192; loopy 2025.2 puts the split loops last, `[j, i_outer,
     i_inner]`). So a fusion after a `split` or a `tile` of the producer's
     outer loop builds on both.
8. **Still one convex piece per domain.** loopy main keeps a domain as a set
   that may have several pieces, but its code generation still asks for one
   (`isl_helpers.convexify`), so loopty's one-basic-set restriction on the
   images of its maps stays, and a domain that is convex is given to loopy as
   its one piece.
9. **A loop over a product of sizes fails earlier.** loopy main's bounds
   check adds a size that only an array's shape names to the domain it
   checks an access over, where 2025.2 skips the access. So `y[i]` in a
   loop over `Fin[n * m]` is checked against the shape `n * m`, which isl
   cannot read, and code generation stops with isl's error
   (`isl_pw_aff_mul`). On loopy 2025.2 the code is generated and the run
   fails when it is called (#197). An access at an affine index inside loops
   that bring both sizes in fails in the same place on both (#245). loopty's
   own in-bounds fact for such an access is decided as before.
10. **`loopy.isl_helpers.make_slab` is gone**, and `get_access_map` takes
    and gives namedisl. The hoisting of a sum's invariant operands asks
    loopy's own question of its bounds check, whether every cell an operand
    reads is in its array at every instance of the statement (note 33 of
    [loopy-notes.md](loopy-notes.md)). It reads the instruction's domain,
    the kernel's assumptions and the loops' domains with `as_isl`, gives
    the instances to `get_access_map` with `to_named_set`, and builds the
    array's box with `loopty.verify.named.slab`, `0 <= cell < extent` on each axis,
    reading the extent with loopy's reader, which declines `n * m` as
    `make_slab`'s reading did. The same operands move on both loopies.

## What differs in the generated code

`loopty run FILE --emit-code` for each example, loopy main against loopy
2025.2:

- `composition`, `fusion`, `hexahedra`, `pairs`, `spmv`,
  `sum_factorization`, `travel`: the same text.
- `advection`, `assembly`, `calls`, `l2p`, `layer_potential`, `p2p`,
  `quadrature`, `reshape_layouts`, `stencil_skew`, `storage_layouts`,
  `taylor_reconstruction`, `wavefront_acoustic`:
  - the terms of an affine expression in another order, `x[-1 + n + -1 * i]`
    for `x[-1 + -1 * i + n]`, `cnt[t_in + 4 * t_out]` for
    `cnt[4 * t_out + t_in]` and `R[11 * a + b + 121 * i]` for
    `R[121 * i + 11 * a + b]`, which is how loopy main prints an affine
    expression over namedisl's order of names. It is the only difference in
    `advection` (`L[n + k_0]` for `L[k_0 + n]`) and `storage_layouts`;
  - and, where a split or a tile divides a size, plain division in place of
    loopy's floor-division helper, `(3 + n) / 4` for
    `loopy_floor_div_pos_b_int32(3 + n, 4)`, with the helper's definition
    gone: loopy main simplifies with `n >= 0` (item 3). Eight of the twelve,
    all but `advection`, `assembly`, `l2p` and `storage_layouts`, which
    divide no size;
  - and, in `wavefront_acoustic`'s tiled diamond only, the bounds of the two
    inner loops in other pieces, without the conditions the loops around
    them already imply (`-3 + nx >= 0` inside `if (-2 + nt >= 0 && -3 + nx
    >= 0)`). This is loopy main's code generation, with or without the
    sizes' assumption. Compiled and run, the two loop nests visit the same
    iterations in the same order for every `nt` and `nx` up to 40;
  - and, in `assembly` and `l2p`, a subscript simplified before a loop's
    value is put in: loopy main's C code generator simplifies a subscript
    and then puts in the value of an unrolled loop or the name of a
    hardware axis, where 2025.2 puts it in first and then simplifies. In
    `assembly`, constants are left unfolded in the subscripts of the
    unrolled loop, `cell[1 + 3 + 12 * c_outer]` and `cell[3 * 2 + 12 *
    c_outer]` for `cell[4 + 12 * c_outer]` and `cell[6 + 12 * c_outer]`. In
    `l2p`'s schedule for a GPU, whose loop over boxes is the group axis,
    loopy main folds a subscript 2025.2 leaves as written, `R[-20 + 11 * a_0
    + b_0 + 121 * gid(0)]` for `R[121 * gid(0) + 11 * (-2 + a_0) + 2 +
    b_0]`: 2025.2's reader declines `gid(0)`, a call, and so the whole
    subscript. The values are the same.

The ledgers (`lanky check --json`, `loopty run --json`) are the same for every
example, and so is everything `python FILE`, `lanky check FILE` and
`loopty run FILE` print, on standard output and on standard error, byte for
byte, with loopy 2025.2 and loopy main both on islpy 2026.1; and so is what
`loopty run FILE --target opencl` prints on PoCL's CPU device. Every
transcript in the documentation is the same on both. The hoisting moves the
same operands out of the same sums on both: `assembly`, `l2p` and
`layer_potential` assign their `invariant_` temporaries in 5, 8 and 32
statements, on each loopy.

## When the loopy 2025.2 side goes

When a loopy release whose domains are namedisl sets is on PyPI, loopty's
floor moves to it, the islpy ceiling and the 2025.2 legs of CI go, and
`loopty.verify.named` keeps only its loopy main side: `NAMEDISL` is then always true
and the identities go with it.

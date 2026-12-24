# The Lean checker, and models of shared memory

The first files say in core Lean what a kernel means, and prove that a legal
reordering leaves the same memory. [What the Lean checker
checks](../docs/lean-meaning.md) explains them and says what is outside. From
`Value.lean` to `Values.lean` they prove what a small kernel has to return: see [The
right value](../docs/right-values.md). The last three are about memory that is used
again, and belong to [Models of shared memory](../docs/plan-models.md).

| File | What it holds |
| --- | --- |
| `Program.lean` | The syntax and its meaning. Only definitions. |
| `Reorder.lean` | The theorems, and `check` with `check_sound`. |
| `Sums.lean` | Leaving out what nobody reads, adding a sum up where it is stored, and adding its terms in another order. |
| `Certificate.lean` | Reorderings for all sizes: what a certificate has to prove, and that it is enough. |
| `Certify.lean` | The tactic that proves it, with `omega`. `schedule.certify()` uses it. |
| `Kernels.lean` | Four Loopty kernels and one scheduled kernel, written by `export.py`. |
| `Examples.lean` | Reorderings that are accepted, and wrong ones that are refused. |
| `Value.lean` | The right value of a kernel: its program on fractions. Only definitions. |
| `Rounding.lean` | What a compiler may regroup and a machine may round. Only definitions. |
| `Run.lean` | A quick way to run a program in Lean's kernel, proved to be the same. |
| `Exact.lean` | When no step rounds, in any order of the sums. |
| `Judge.lean` | From a kernel and its inputs to the two statements, as `true` or `false`. |
| `Standard.lean` | The standard model of rounding, in words and as definitions: what a compiled calculation may return. |
| `Within.lean` | The interval that rounding leaves a calculation, for every order. The usual bounds for sums and dot products. |
| `Enclose.lean` | From a kernel and its inputs to an interval for each result, as `true` or `false`. |
| `Written.lean` | Long lists of numbers, written as they are read. |
| `Values.lean` | Right values and intervals of a few kernels, and wrong ones refused, written by `export_values.py`. |
| `Axioms.lean` | Prints what each theorem rests on. |
| `Storage.lean` | Arenas, rings, chunks, slots and barriers, proved for all sizes. |
| `Steps.tla` | What a TLA+ model of a plan means. |
| `plan_models.py` | Writes such a model from a plan. |

To check everything, install Lean 4.29.1 and run from this directory:

```sh
out=$(mktemp -d)
export LEAN_PATH="$out"
for file in Program Reorder Sums Certificate Certify Kernels Examples Storage \
    Value Rounding Run Exact Judge Standard Within Enclose Written Values Axioms; do
  lean +leanprover/lean4:v4.29.1 -o "$out/$file.olean" "$file.lean"
done
```

`Axioms.lean` prints the axioms. They are Lean's own: `propext`,
`Classical.choice` and `Quot.sound`. CI runs the same files through
`tests/test_lean_program.py`, which also runs the exported programs beside
Loopty's interpreter.

`python verified/export_values.py` writes `Values.lean`. To write `Kernels.lean`
again, run `PYTHONPATH=src python verified/export.py` from the root of the repository. The four sources come from `loopty.ir.lean_program`.
The scheduled Taylor kernel is read from its lowered Loopy kernel: its domain,
guards, addresses and operations. Only the labels that pair its instances with
the source's are supplied by hand, and a wrong label can only cause a refusal.

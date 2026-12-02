# Replaying Taylor schedule legality

The Lean artifact describes a bounded two-dimensional integer grid, affine
guards, and ordinary stores of one array read or its negation. Each artifact
has its own grid coordinates and affine map back to logical instance IDs.
The source executes rows, then columns, then statements in list order. Each
scheduled lane executes in increasing sequential-coordinate order. Distinct
lanes have no synchronization. Array names denote disjoint storage, addresses
are integer pairs, and integer arithmetic has unbounded precision. The checker
compares value operations syntactically and does not model device arithmetic,
aliasing, allocation, or hardware execution.

For each logical instance the checker compares both addresses and the value
operation. It rejects missing, extra, or duplicate instances and requires every
source-ordered read/write, write/read, and write/write conflict to stay ordered.
The theorem `check_sound` relates acceptance to instance correspondence and
the pairwise dependence-order judgment.

Replay the committed source and scheduled artifacts using Lean 4.29.1 and its
standard library. From this directory run:

```sh
out=$(mktemp -d)
export LEAN_PATH="$out"
lean +leanprover/lean4:v4.29.1 -o "$out/Affine.olean" Affine.lean
lean +leanprover/lean4:v4.29.1 -o "$out/Taylor.olean" Taylor.lean
lean +leanprover/lean4:v4.29.1 Replay.lean
```

Replay specializes the example to its declared order, 6. Lean reduces the
decision procedure in its kernel. The negative examples change a read address,
drop a row with a guard, and parallelize columns across a recurrence dependence.

To regenerate the artifacts in the repository's Python development environment,
run `PYTHONPATH=src:examples python verified/export_taylor.py` from the repository
root. The exporter reads both lowered Loopy kernels, specializes their actual
domains, and reads the predicates, addresses and negations from their instructions.
It uses the specified transformation's inverse to name the scheduled instances
and checks the expected parallel tag and axis names. The Lean theorem starts at
these exported artifacts. The exporter and the correspondence between Loopy and
a device executable are outside the theorem.

import Examples

/-!
What the theorems rest on. `tests/test_lean_program.py` reads these lines and
allows Lean's own three axioms only: `propext`, `Classical.choice`, `Quot.sound`.
A `sorry` or a proof by compiled code would show up here as an axiom.
-/

open Loopty

#print axioms Code.exec_eq
#print axioms Code.trace_linearisation
#print axioms same_memory
#print axioms Legal.same_memory
#print axioms Legal.same_exec
#print axioms checkCode_sound
#print axioms check_sound
#print axioms Examples.matvec_accepted
#print axioms Examples.waves_accepted
#print axioms Examples.triangle_accepted
#print axioms Examples.taylor_accepted
#print axioms Examples.taylor_same
#print axioms Examples.waves_legal

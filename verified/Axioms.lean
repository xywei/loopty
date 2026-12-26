import Batch
import Certificate
import Examples
import Remap
import Storage
import Values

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
#print axioms Code.mem_trace
#print axioms runAll_without
#print axioms Code.inPlace_same
#print axioms Certificate.reorders_sound
#print axioms Certificate.leavesOut_sound
#print axioms Certificate.one_at_a_time
#print axioms Certificate.same_memory_but
#print axioms Certificate.same_memory
#print axioms RemapCert.same_memory
#print axioms BatchCert.same_memory
#print axioms holds_of_open
#print axioms Examples.matvec_accepted
#print axioms Examples.waves_accepted
#print axioms Examples.triangle_accepted
#print axioms Examples.taylor_accepted
#print axioms Examples.taylor_same
#print axioms Examples.waves_legal
#print axioms Storage.shared_eq_apart
#print axioms Storage.arena_reads
#print axioms Storage.arena_reads_in_order
#print axioms Storage.ring_reads
#print axioms Storage.ring_too_short
#print axioms Storage.registers_read
#print axioms Storage.one_chunk
#print axioms Storage.halo_holds
#print axioms Storage.halo_too_short
#print axioms Storage.slot_is_free
#print axioms Storage.no_cycle
#print axioms Storage.some_step_is_ready
#print axioms Storage.exchange_reads
#print axioms Storage.exchange_goes_on
#print axioms Code.run_eq
#print axioms gives_sound
#print axioms sum_in_any_order
#print axioms Sums.regroups
#print axioms exact_in_any_order
#print axioms givesInAnyOrder_sound
#print axioms enclosed
#print axioms sum_within
#print axioms numbers_within
#print axioms dot_within
#print axioms numbers_diff_within
#print axioms dot_diff_within
#print axioms givesWithin_sound
#print axioms Values.dot_value
#print axioms Values.matvec_value
#print axioms Values.heat_value
#print axioms Values.lower_value
#print axioms Values.mean_value
#print axioms Values.mean_within
#print axioms Values.tenths_value
#print axioms Values.tenths_within
#print axioms Values.norm_within
#print axioms Values.rows_within

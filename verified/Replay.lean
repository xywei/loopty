import Taylor

open Loopty

set_option maxRecDepth 4000
set_option maxHeartbeats 2000000

-- Kernel reduction verifies the finite data. No native decision oracle.
theorem taylor_accepts : check source target diagonal = true := by decide

example : Legal diagonal source.instances :=
  (check_sound source target diagonal taylor_accepts).2

def changeStores (f : Store → Store) : Artifact :=
  { target with stores := target.stores.map f }

def changedRead := changeStores fun s =>
  { s with read := { s.read with row := { s.read.row with offset := 1 } } }

def changedGuard := changeStores fun s => { s with guards := ⟨0, 1, -1⟩ :: s.guards }

example : check source changedRead diagonal = false := by decide
example : check source changedGuard diagonal = false := by decide

-- R[2,0] reads the earlier R[0,2]. Parallelizing columns splits this pair.
def columns : Schedule := ⟨⟨0, 1, 0⟩, ⟨1, 0, 0⟩⟩
example : check source target columns = false := by decide

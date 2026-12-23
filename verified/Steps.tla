------------------------------- MODULE Steps -------------------------------
(* Steps that share memory, each waiting for some others.                  *)
(*                                                                         *)
(* This file is the whole meaning of the models that plan_models.py writes *)
(* from a plan. A generated module only fills in the constants. Steps are  *)
(* the numbers 1..Len(After). For step i,                                  *)
(*   After[i]   the steps that must have finished before i may run,        *)
(*   Reads[i]   pairs <<cell, value>>: i must find this value there,       *)
(*   Writes[i]  pairs <<cell, value>>: i leaves this value there,          *)
(*   Copies[i]  pairs <<to, from>>: i moves what it finds, whatever it is. *)
(* A value is the name of the step that made it, so "the right value" is   *)
(* the one that the same program finds when no two arrays share memory.    *)
EXTENDS Naturals, Sequences

CONSTANTS After, Reads, Writes, Copies, Cells

VARIABLES done, mem
vars == <<done, mem>>

Ids == 1..Len(After)
Ready(i) == i \notin done /\ After[i] \subseteq done

Of(pairs, cell) == {p \in pairs : p[1] = cell}
Left(i, cell) ==
  IF Of(Writes[i], cell) # {} THEN (CHOOSE p \in Of(Writes[i], cell) : TRUE)[2]
  ELSE IF Of(Copies[i], cell) # {}
       THEN mem[(CHOOSE p \in Of(Copies[i], cell) : TRUE)[2]]
       ELSE mem[cell]

Run(i) == /\ Ready(i)
          /\ done' = done \cup {i}
          /\ mem' = [cell \in Cells |-> Left(i, cell)]

Finished == done = Ids

Init == done = {} /\ mem = [cell \in Cells |-> "nothing"]
Step == \E i \in Ids : Run(i)
Next == Step \/ (Finished /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Step)

Puts(i) == {p[1] : p \in Writes[i] \cup Copies[i]}
Gets(i) == {p[1] : p \in Reads[i]} \cup {p[2] : p \in Copies[i]}

(* Safety. *)
RightReads == \A i \in Ids : Ready(i) => \A p \in Reads[i] : mem[p[1]] = p[2]
NoRace == \A i, j \in Ids : (i # j /\ Ready(i) /\ Ready(j)) =>
                              Puts(i) \cap (Puts(j) \cup Gets(j)) = {}

(* Progress. *)
Finishes == <>Finished
=============================================================================

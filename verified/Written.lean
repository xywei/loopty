import Lean
import Judge

/-!
Long lists of numbers, written as they are read.

`numbers![1, -2, 3]` is the list `[1, -2, 3]`, and `values!["y"[0] = 1, "y"[1] = 2/3]`
is a list of cells with their numbers. Lean takes milliseconds for each entry of an
ordinary list, and these are quick. Lean's kernel checks what they make.
-/

namespace Loopty

open Lean Elab Term

syntax whole := ("-")? num
syntax "numbers![" whole,* "]" : term
syntax value := str "[" whole,* "]" " = " whole ("/" num)?
syntax "values![" value,* "]" : term

def readWhole : TSyntax ``whole → TermElabM Int
  | `(whole| $n:num) => return n.getNat
  | `(whole| -$n:num) => return -n.getNat
  | _ => throwUnsupportedSyntax

elab_rules : term
  | `(numbers![$ns,*]) => return toExpr (← ns.getElems.toList.mapM readWhole)

elab_rules : term
  | `(values![$vs,*]) => do
    let one : TSyntax ``value → TermElabM Lean.Expr := fun v => do
      let (name, subscript, number) ← match v with
        | `(value| $a:str[$is,*] = $n:whole) =>
          pure (a, is.getElems, mkApp (mkConst ``Rat.ofInt) (toExpr (← readWhole n)))
        | `(value| $a:str[$is,*] = $n:whole / $d:num) =>
          pure (a, is.getElems, mkApp2 (mkConst ``mkRat) (toExpr (← readWhole n))
            (toExpr d.getNat))
        | _ => throwUnsupportedSyntax
      let cell := mkApp2 (mkConst ``Cell.mk) (toExpr name.getString)
        (toExpr (← subscript.toList.mapM readWhole))
      return mkApp4 (mkConst ``Prod.mk [0, 0]) (mkConst ``Cell) (mkConst ``Rat) cell number
    let type := mkApp2 (mkConst ``Prod [0, 0]) (mkConst ``Cell) (mkConst ``Rat)
    let mut list := mkApp (mkConst ``List.nil [0]) type
    for v in vs.getElems.reverse do
      list := mkApp3 (mkConst ``List.cons [0]) type (← one v) list
    return list

example : numbers![1, -2, 0] = [1, -2, 0] := rfl
example : values!["y"[0, 1] = -3, "z"[] = 2/6] = [(⟨"y", [0, 1]⟩, -3), (⟨"z", []⟩, 1/3)] := by
  decide +kernel

end Loopty

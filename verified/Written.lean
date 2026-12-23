import Lean
import Judge
import Enclose

/-!
Long lists of numbers, written as they are read.

`numbers![1, -2, 3]` is the list `[1, -2, 3]`, and `values!["y"[0] = 1, "y"[1] = 2/3]`
is a list of cells with their numbers. `bounds!["y"[0] = 1/3 .. 2/3]` gives each cell the
ends of an interval. Lean takes milliseconds for each entry of an
ordinary list, and these are quick. Lean's kernel checks what they make.
-/

namespace Loopty

open Lean Elab Term

syntax whole := ("-")? num
syntax "numbers![" whole,* "]" : term
syntax value := str "[" whole,* "]" " = " whole ("/" num)?
syntax "values![" value,* "]" : term

syntax ratio := whole ("/" num)?
syntax bound := str "[" whole,* "]" " = " ratio " .. " ratio
syntax "bounds![" bound,* "]" : term

def readWhole : TSyntax ``whole → TermElabM Int
  | `(whole| $n:num) => return n.getNat
  | `(whole| -$n:num) => return -n.getNat
  | _ => throwUnsupportedSyntax

elab_rules : term
  | `(numbers![$ns,*]) => return toExpr (← ns.getElems.toList.mapM readWhole)

def readRatio : TSyntax ``ratio → TermElabM Lean.Expr
  | `(ratio| $n:whole) => return mkApp (Lean.mkConst ``Rat.ofInt) (toExpr (← readWhole n))
  | `(ratio| $n:whole / $d:num) =>
    return mkApp2 (Lean.mkConst ``mkRat) (toExpr (← readWhole n)) (toExpr d.getNat)
  | _ => throwUnsupportedSyntax

elab_rules : term
  | `(bounds![$bs,*]) => do
    let rat := Lean.mkConst ``Rat
    let ends := mkApp2 (Lean.mkConst ``Prod [0, 0]) rat rat
    let type := mkApp2 (Lean.mkConst ``Prod [0, 0]) (Lean.mkConst ``Cell) ends
    let one : TSyntax ``bound → TermElabM Lean.Expr := fun
      | `(bound| $a:str[$is,*] = $low .. $high) => do
        let cell := mkApp2 (Lean.mkConst ``Cell.mk) (toExpr a.getString)
          (toExpr (← is.getElems.toList.mapM readWhole))
        let pair := mkApp4 (Lean.mkConst ``Prod.mk [0, 0]) rat rat (← readRatio low)
          (← readRatio high)
        return mkApp4 (Lean.mkConst ``Prod.mk [0, 0]) (Lean.mkConst ``Cell) ends cell pair
      | _ => throwUnsupportedSyntax
    let mut list := mkApp (Lean.mkConst ``List.nil [0]) type
    for b in bs.getElems.reverse do
      list := mkApp3 (Lean.mkConst ``List.cons [0]) type (← one b) list
    return list

elab_rules : term
  | `(values![$vs,*]) => do
    let one : TSyntax ``value → TermElabM Lean.Expr := fun v => do
      let (name, subscript, number) ← match v with
        | `(value| $a:str[$is,*] = $n:whole) =>
          pure (a, is.getElems, mkApp (Lean.mkConst ``Rat.ofInt) (toExpr (← readWhole n)))
        | `(value| $a:str[$is,*] = $n:whole / $d:num) =>
          pure (a, is.getElems, mkApp2 (Lean.mkConst ``mkRat) (toExpr (← readWhole n))
            (toExpr d.getNat))
        | _ => throwUnsupportedSyntax
      let cell := mkApp2 (Lean.mkConst ``Cell.mk) (toExpr name.getString)
        (toExpr (← subscript.toList.mapM readWhole))
      return mkApp4 (Lean.mkConst ``Prod.mk [0, 0]) (Lean.mkConst ``Cell) (Lean.mkConst ``Rat) cell number
    let type := mkApp2 (Lean.mkConst ``Prod [0, 0]) (Lean.mkConst ``Cell) (Lean.mkConst ``Rat)
    let mut list := mkApp (Lean.mkConst ``List.nil [0]) type
    for v in vs.getElems.reverse do
      list := mkApp3 (Lean.mkConst ``List.cons [0]) type (← one v) list
    return list

example : numbers![1, -2, 0] = [1, -2, 0] := rfl
example : values!["y"[0, 1] = -3, "z"[] = 2/6] = [(⟨"y", [0, 1]⟩, -3), (⟨"z", []⟩, 1/3)] := by
  decide +kernel
example : bounds!["y"[0] = -1/3 .. 2] = [(⟨"y", [0]⟩, -1/3, 2)] := by decide +kernel

end Loopty

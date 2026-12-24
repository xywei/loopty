import Lean
import Certificate

/-!
The tactic that proves what a certificate leaves: one linear statement after another,
each by `omega`. Lean's kernel checks the proof it finds, so nothing here is trusted.
-/

namespace Loopty

open Lean Meta Elab Tactic

private def int : Lean.Expr := mkConst ``Int

private def ix (xs : Array Lean.Expr) : Ix → MetaM Lean.Expr
  | .var k => return xs[k]?.getD (toExpr (0 : Int))
  | .const c => return toExpr c
  | .add a b => do mkAdd (← ix xs a) (← ix xs b)
  | .mul c a => do mkMul (toExpr c) (← ix xs a)
  | .div a d => do mkAppM ``HDiv.hDiv #[← ix xs a, toExpr (d : Int)]
  | .mod a d => do mkAppM ``HMod.hMod #[← ix xs a, toExpr (d : Int)]
  | .min a b => do mkAppM ``Min.min #[← ix xs a, ← ix xs b]
  | .max a b => do mkAppM ``Max.max #[← ix xs a, ← ix xs b]

private def cond (xs : Array Lean.Expr) : Cond → MetaM Lean.Expr
  | .le a b => do mkLE (← ix xs a) (← ix xs b)
  | .eq a b => do mkEq (← ix xs a) (← ix xs b)
  | .and p q => return mkAnd (← cond xs p) (← cond xs q)
  | .or p q => return mkOr (← cond xs p) (← cond xs q)
  | .not p => return mkNot (← cond xs p)

private def implied (xs : Array Lean.Expr) (given : List Cond) (goal : Lean.Expr) :
    MetaM Lean.Expr :=
  given.foldrM (fun c out => do mkArrow (← cond xs c) out) goal

/-- The statement in plain arithmetic, which is `Obligation.Open` unfolded. -/
private def statement (o : Obligation) : MetaM Lean.Expr :=
  let rec go : Nat → Array Lean.Expr → MetaM Lean.Expr
    | 0, xs => do
      let mut out := mkConst ``True
      for x in o.claims.reverse do
        out := mkAnd (← implied xs x.given (← cond xs x.goal)) out
      mkForallFVars xs (← implied xs o.given out)
    | n + 1, xs => withLocalDeclD `x int fun x => go n (xs.push x)
  go o.vars #[]

private unsafe def evalObligationsUnsafe (e : Lean.Expr) : MetaM (List Obligation) := do
  evalExpr (List Obligation) (← mkAppM ``List #[mkConst ``Obligation]) e

@[implemented_by evalObligationsUnsafe]
private opaque evalObligations (e : Lean.Expr) : MetaM (List Obligation)

/-- Proves `AllOpen (c.obligations source target)`, or names what it cannot prove. -/
elab "certify" : tactic => do
  let goal ← getMainGoal
  let (``AllOpen, #[list]) := (← instantiateMVars (← goal.getType)).consumeMData.getAppFnArgs
    | throwError "certify proves AllOpen"
  let mut proofs := #[]
  let mut failed := #[]
  for o in ← evalObligations list do
    let proof ← mkFreshExprSyntheticOpaqueMVar (← statement o)
    let mut (_, rest) ← proof.mvarId!.intros
    for x in o.claims do
      let [here, more] ← rest.apply (mkConst ``And.intro)
        | throwError "certify lost a claim"
      rest := more
      try
        let left ← Tactic.run here do evalTactic (← `(tactic| intros; omega))
        unless left.isEmpty do failed := failed.push x.about
      catch _ => failed := failed.push x.about
    rest.assign (mkConst ``True.intro)
    proofs := proofs.push (← instantiateMVars proof)
  unless failed.isEmpty do
    throwError "not proved:\n{"\n".intercalate failed.toList}"
  let mut out := mkConst ``True.intro
  for proof in proofs.reverse do
    out := mkApp4 (mkConst ``And.intro) (← inferType proof)
      (← inferType out) proof out
  goal.assign out

end Loopty

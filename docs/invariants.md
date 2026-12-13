# What can change?

Picture a recipe for a sandwich. You can slice the bread or wash the lettuce first. Putting lettuce in the sandwich requires the lettuce to be ready. If the same knife is also in use, you have one more constraint. A recipe, its available tools and the order someone follows are three different things.

The [two-worker exercise](causality.md) shows this distinction for numbers. In a program we call a condition that must survive a change an **invariant**.

## Three graphs answer different questions

A graph is a set of points linked by lines or arrows. The meaning of an arrow matters.

```text
Values                    Execution                 Transformations

 a ─┐                     A writes a ─┐                     start
    ├─ add → total                    ├─ A adds             /   \
 b ─┘                     B writes b ─┘                 swap ab  swap cd
                                                            \   /
                                                           result
```

1. The value graph describes what contributes to an answer.
2. The execution graph describes who has to finish or publish something before another worker can use it. A shared knife, or a buffer reused for two values, can add an edge here.
3. The transformation graph records ways to change a program. Each arrow needs a reason that the change is valid.

An **intermediate representation** (IR) is a form of the program that tools can examine and change. Loopty lets you ask different questions of its computation, schedule and execution plan. Combining all three graphs into one would make a change of work order look like a change to the mathematics.

## A change of coordinates

Imagine stacking cards numbered 0 through 11 into trays of four. Card 9 has coordinates (tray 2, position 1), counting from zero. You recover its number by computing `4 * tray + position`. A loop split uses the same idea. If the last tray is incomplete, its empty positions must stay empty.

An analogy with relativity helps explain why two schedules can disagree about the order of independent events. An observer can list those events differently while preserving which events could influence others. [Leslie Lamport’s account of event ordering](https://lamport.azurewebsites.net/pubs/time-clocks.pdf) connects this idea to computer programs. If neither event must precede the other, we say they are **concurrent**. They might execute hours apart.

There are limits to the analogy. A Lorentz transformation preserves the spacetime interval. Loopty assigns no such distance to program events. A schedule can introduce extra dependencies. Fusion can remove intermediate events. Recomputing a value can introduce new ones. A change of coordinates only describes some of those operations.

| Change | What would justify it? |
| --- | --- |
| Split a loop | Cover each original point exactly once and preserve required order. |
| Move a copy ahead | Establish that its inputs are ready and its destination is free. |
| Narrow a barrier | Preserve all required communication paths among affected workers. |
| Replace an addition tree | Justify the resulting rounding behavior under the chosen numerical contract. |
| Fuse or duplicate work | Relate the old and new values at the boundary, then check storage and ordering. |

## Do independent changes commute?

Take four writes to separate cells, followed by a sum. Exchange the first two writes and the last two writes. Either route reaches the same plan.

```text
           a b c d
           /     \
      b a c d   a b d c
           \     /
           b a d c
```

Now give a sender two ways to publish `x` to a reader. One goes through a ready signal, the other goes straight to the read.

```text
              ready
              ↗   ↘
         send ────→ use
```

Remove either handoff from the sender. The other one still works. Remove both and the reader can start too early. The edits touch different arrows, yet depend on the same guarantee.

Run `python -m examples.execution.diamond` in a checkout to try [both examples](../examples/execution/diamond.py). The second produces a witness for `send → use` on `x`. Two agents proposing changes separately should recheck their combined result. Even an edit far from the reader can break the last path that protected it.

## What graph rewriting suggests

[Yves Lafont’s interaction combinators](https://www.sciencedirect.com/science/article/pii/S0890540197926432) describe computation with three symbols and six local rules. An interaction net connects nodes by ports. When two principal ports meet, a rule can replace the pair while reconnecting the surrounding wires. [HVM2](https://github.com/HigherOrderCO/HVM2/blob/main/paper/HVM2.typst) uses this structure to evaluate many interactions in parallel.

A useful idea for a Loopty recipe is to describe its boundary. What values come in and go out? Which storage can it overwrite? Which workers must take part? What facts justify each rewrite? Two parts of a program can look separate while using the same storage. The handoff example shows why Loopty cannot assume the same order independence as an interaction net.

[Stephen Wolfram’s multiway systems](https://wolframphysics.org/technical-introduction/the-updating-process-for-string-substitution-systems/causal-foliations-and-causal-cones/) draw alternative histories together. His [Ruliad](https://writings.stephenwolfram.com/2021/11/the-concept-of-the-ruliad/) considers all possible rules and histories. For engineering, a finite record of the alternatives actually tried is enough. Keep a failed branch and its witness. When two branches meet, say what agrees. Two schedules with the same answers can still differ in memory use, timing and proof assumptions.

The examples above compare exact plans. For different observations try [comparing loop orders](laws.md), [exploring equal expressions](egraphs.md) or [measuring several implementations](exchange.md).

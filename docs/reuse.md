# Reuse a schedule check

Suppose you want to try two ways of arranging the loops inside a tile.
Both start by splitting the rows into blocks of four. The second attempt
asks the same question as the first. Does every row have exactly one
block and position, and can we recover the original row?

From a [development checkout](setup.md), try repeating the split.

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.verify.oracle import reuse_decisions

base = Schedule(k)
with reuse_decisions(capacity=64) as stats:
    blocked = base.split(k.i, 4)
    other = base.split(k.i, 4).interchange(k.i.outer, k.j, k.i.inner)
    assert stats.hits > 0

    previous = stats.misses
    wider = base.split(k.i, 8)
    assert stats.misses > previous
```

A **hit** means Loopty reused a successful isl answer. A **miss** means it
ran the check. Counts include nested checks, so they can differ from the
number of schedule steps. Changing the block size changes the coordinate
map and requires a fresh check.

## What can be reused?

| Question | Inputs that must match |
| --- | --- |
| Is the set or map empty? | The set or map |
| Is every accessed cell in bounds? | Accessed set and allowed set |
| Is a map one-to-one in both directions? | Map and any required domain |
| Does every dependence run forward? | Schedule map and dependence relation |

The key includes the question and all of its isl arguments in the same
isl context. A matching hash only selects candidates. Structural equality
checks the operands, including parameter constraints. Two equivalent
formulas written differently can miss.

Each schedule still builds its obligations and records its own evidence.
Failed checks run again to give each caller a fresh counterexample.
This scope stores no kernels, assumptions, user callbacks or numerical
test results.

Reuse is opt-in. Each scope holds up to 128 successful answers by default
and replaces the least recently used entry when full. Nested scopes have
independent counts. Tasks inheriting the same context on the same thread
can share entries until exit. Other threads bypass the scope. Leaving the
block releases its entries, even if a schedule step raised an exception.
The counts remain available. Measure elapsed time for your workload,
since looking up a simple question can cost more than solving it.

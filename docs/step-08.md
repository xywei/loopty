# Step 08 · Decide when to stop

[All walkthroughs](showcases.md) · [Previous · Smooth readings](step-07.md) · [Next · Heat diffusion](step-09.md)

An iterative solver improves a guess until its errors are small enough.
Four workers each see one row of errors. Each thinks it is done. Can the
whole team stop?

[Download the program](../examples/steps/step_08.py) and run
`python step_08.py` with Loopty, Lanky and NumPy. One computer simulates
all four workers. Compare the local sums with the final answer.

## Try the stopping rule

Measure the length of the error vector. To avoid a square root, compare
the sum of squares with the **square** of the tolerance. A tolerance of
six gives a budget of 36 for the entire team.

| Worker | Five errors | Sum of squares |
| --- | --- | ---: |
| a | 3, 4, 0, 0, 0 | 25 |
| b | 0, 0, −2, 0, 0 | 4 |
| c | 1, −1, 1, −1, 1 | 5 |
| d | 0, 2, 0, −2, 0 | 8 |
| **Team** | | **42** |

All four local sums fit within 36. Their combined sum exceeds the
budget, so everyone must keep working.

## Send one number per worker

A **reduction** combines values until one worker has the answer. A
**broadcast** distributes an answer to everyone. Use both to give
every worker the same total. This is called an *all-reduce*.

```text
Reduce                          Broadcast

a 25 ─┐                         ┌─ a 42 ─┬─ a 42
      ├─ a 29 ─┐                │        └─ b 42
b  4 ─┘        │                │
               ├─ a 42 ─────────┤
c  5 ─┐        │                │
      ├─ c 13 ─┘                │        ┌─ c 42
d  8 ─┘                         └─ c 42 ─┴─ d 42
```

Try it from a [development checkout](setup.md). Leave off
`.broadcast()` if only the first worker needs the result.

```python
from operator import add
from loopty.instructions import Group
from loopty.stdlib.collectives import reduce

workers = Group("rows", ("a", "b", "c", "d"))
totals = dict(a=25, b=4, c=5, d=8)
ordered = reduce(workers, add)
tree = reduce(workers, add, tree=True, reassociate=True)
assert ordered.evaluate(totals) == tree.evaluate(totals) == {"a": 42}

everywhere = tree.broadcast()
assert everywhere.evaluate(totals) == dict.fromkeys(workers.members, 42)
print(everywhere.transfers)
everywhere.protocol.check().require()
```

Choose **Execution · Tree and broadcast**. Press **Next** and watch
which buffers a worker may still be reading or writing. Compare the
worker performing each merge with **Execution · Left fold and broadcast**.

<div id="trace"></div>

The left fold makes worker a add three incoming values in sequence.
The tree allows a and c to start adding independently. Its longest
chain has two additions. With four workers, both methods send three
numbers up and three back.

Gathering all the raw errors from b, c and d would send 15 numbers
to a. Returning the answer takes three more. Summing locally reduces
the total payload from 18 to six doubles, or **144 to 48 bytes**.
This count excludes message headers. It is a communication comparison.
Elapsed time also depends on latency and the transport.

## What does the arithmetic permit?

The ordered fold computes `((a + b) + c) + d`. The tree computes
`(a + b) + (c + d)`. Each intermediate value covers a contiguous
interval of workers. Merging adjacent intervals preserves their order.
An odd last interval advances unchanged. This works even for operations
where swapping two operands would change the answer, such as joining
strings.

Changing parentheses needs associativity or explicit permission to
accept regrouping. `reassociate=True` records that permission. In this
example all sums are small integers exactly representable as doubles.
For general floating-point inputs, rounding near a stopping threshold
may change the decision. Use the ordered fold when that distinction
matters and keep the local summation order fixed too.

## Try local vectors or real workers

```sh
python step_08.py --vector
mpiexec -n 4 python step_08.py --mpi
```

The first option uses a C compiler and [four vector lanes](host-vectors.md)
to sum each row. The fifth term occupies just one lane of a second
group. A mask keeps the other three lanes out of the sum. This separate
regrouping needs permission on the local schedule.

The second option uses mpi4py and MPI. Each rank follows its own
[protocol events](hierarchy.md). The example checks the result against
MPI's built-in sum. The two options can be combined.

When composing with other work, `everywhere.slot("b")` names b's local
storage. Use it in an event before or after the collective. Give each
invocation a distinct `name=` so its messages have distinct identities.
For a standalone broadcast, `broadcast(workers, root="c")` in
[the collective library](../src/loopty/stdlib/collectives.py) takes
only c's value.

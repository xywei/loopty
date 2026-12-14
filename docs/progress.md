# Can both workers finish?

Two workers exchange numbers. Each starts a send and waits for a receipt before opening its inbox. Both wait forever. Their data is safe, yet neither worker can finish.

In MPI, a worker is called a **rank**. Each rank starts a synchronous send (`Issend`). It can continue working, but the send can only finish once the other rank has started a matching receive (`Irecv`). A wait returns the use of a buffer to the program.

<div id="protocol-lab">
<label>Order on both ranks <select id="ordering"><option value="early">Wait immediately</option><option value="fixed">Post both requests first</option></select></label>
<div id="workers"></div>
<div><button id="rewind">Reset</button> <button id="back">Back</button> <button id="advance">Next event →</button></div>
<p id="verdict" role="status"></p>
</div>

Try the first two events, then change the order. The second version can have four outstanding requests at once. Rank 0 can reuse its outgoing buffer after its send wait, even if rank 1 has yet to finish its receive wait.

The [local copy and message guide](hierarchy.md) uses the same checker
for a pipeline with both kinds of operation and a bounded queue.

## Check a schedule edit

Run this in a [development checkout](setup.md). The edit moves both send waits earlier. All declared memory conflicts remain ordered. The progress check finds the missing opportunity to post a receive.

```python
from examples.distributed.exchange import MATCHES, exchange
from loopty.stdlib.progress import check_progress

original = exchange()
check_progress(original, MATCHES).require()
edited = original.transform(lambda plan: exchange(early_wait=True))
print(check_progress(edited, MATCHES).cycle)
```

Read the cycle as arrows from prerequisite to dependent. On rank 0, `sent0` must finish before `receive0` can start. Across ranks, `receive0` must start before `sent1` can finish. The same two arrows in reverse rank order close the cycle.

[Run the actual exchange](../examples/distributed/exchange.py) with mpi4py and an MPI installation. Only the working order is sent to MPI.

```bash
mpiexec -n 2 python -m examples.distributed.exchange --mpi
```

Rank 0 should receive 11 and rank 1 should receive 10. See [MPI’s nonblocking communication rules](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node71.htm) for the distinction between starting and completing an operation.

## Three questions for a distributed schedule

| Question | Useful tool | What to check here |
| --- | --- | --- |
| Can I reuse this buffer? | [Linear logic and session types](https://www.cs.cmu.edu/~fp/papers/concur10.pdf) | Treat each request as a ticket. Posting creates one ticket and completion consumes it once. A pending send forbids writes. A pending receive forbids reads and writes. |
| Can we eventually finish? | [TLA+ and TLC](https://lamport.azurewebsites.net/tla/tools.html) | Explore the possible orders and ask whether every fair execution reaches completion. |
| Where could a wait go? | [Constraint logic programming](https://www.swi-prolog.org/pldoc/man?section=clpfd) | Assign integer positions to events. Constrain prerequisites to smaller positions. An external search can propose new orders for Loopty to recheck. |

The [effects checker](effects.md) already enforces the ticket discipline for declared asynchronous events. The extra [progress check](../src/loopty/stdlib/progress.py) adds the peer’s post as a prerequisite for completion. It assumes each request has one fixed match and completes on its own serial agent. Every event runs once. Once enabled it stays enabled. Removing ready events therefore suffices here. A cycle leaves a blocked remainder. The displayed trace is one possible order.

This model takes the supplied message pairs on trust. It cannot establish tag, communicator or type agreement, predict eager buffering, or cover wildcard receives, wait-any choices, failures, collectives or unbounded loops. Such choices can change which events are enabled. They call for a richer state model before making claims about progress.

## Reproduce the model check

The [exporter](../scripts/export_tla.py) numbers the same events and writes their prerequisite sets. With Java and `tla2tools.jar` in the checkout root, run each model separately.

```bash
python -m scripts.export_tla good
python -m scripts.export_tla blocked --early-wait
(cd good && java -cp ../tla2tools.jar tlc2.TLC Exchange)
(cd blocked && java -cp ../tla2tools.jar tlc2.TLC Exchange)
```

The variable `done` records completed events. Weak fairness of `Step` rules out pausing forever while a step remains enabled. The property `<>Complete` means “eventually all events finish.” TLC 1.7.4 explored 17 distinct states in the working version and found a deadlock after exploring four distinct states in the early-wait version. These counts describe this eight-event model. The MPI run separately checks one implementation and input.

## How many ranks need to change?

The working example moves both waits. Could we repair the deadlock by
editing just one rank? [This optional Prolog program](../examples/distributed/order.pl)
assigns positions 1 through 8 to the original events. It keeps the send
first and the receive wait last on each rank. The two middle events can
trade places. Each trade costs one. The solver looks for a feasible order
with the fewest trades.

With SWI-Prolog installed, run the following from the checkout root.

```bash
swipl -q -s examples/distributed/order.pl -g main -t halt | python -m examples.distributed.propose
```

One solution leaves rank 0 alone. Rank 1 posts its receive early. Now rank
0 can finish its send and post the receive that lets rank 1 finish too.

```text
0 send0 sent0 receive0 received0
1 send1 receive1 sent1 received1
```

The [Python side](../examples/distributed/propose.py) accepts only a
permutation. It keeps the original events and their buffers, discards
incidental ordering between ranks, and checks both memory effects and
progress. Try piping `echo '[1,2,3,4,5,6,7,8]'` into the same Python
command. It rejects the original order. Zero edits fail and one works,
so one is minimal for this choice of edits. This says nothing about which
order runs fastest.

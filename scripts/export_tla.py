"""Emit a finite TLC model from the same checked communication prerequisites."""

import argparse
from pathlib import Path

from examples.distributed.exchange import MATCHES, exchange

from loopty.stdlib.progress import prerequisites


def model(plan, matches):
    edges = prerequisites(plan, matches)
    # Numeric IDs avoid interpreting user-supplied event names as TLA+.
    ids = {name: i for i, name in enumerate(edges, 1)}
    rows = ["{" + ", ".join(str(ids[p]) for p in reqs) + "}" for reqs in edges.values()]
    return r"""---- MODULE Exchange ----
EXTENDS Naturals, Sequences
VARIABLE done
Requires == <<ROWS>>
Events == 1..Len(Requires)
Init == done = {}
Ready(i) == /\ i \notin done
            /\ Requires[i] \subseteq done
Step == \E i \in Events : Ready(i) /\ done' = done \cup {i}
Complete == done = Events
Next == Step \/ (Complete /\ UNCHANGED done)
Spec == Init /\ [][Next]_done /\ WF_done(Step)
Terminates == <>Complete
====
""".replace("ROWS", ", ".join(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--early-wait", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = exchange(args.early_wait)
    (args.directory / "Exchange.tla").write_text(model(plan, MATCHES))
    (args.directory / "Exchange.cfg").write_text(
        "SPECIFICATION Spec\nPROPERTY Terminates\n"
    )
    for i, e in enumerate(plan.events, 1):
        print(i, e.name)

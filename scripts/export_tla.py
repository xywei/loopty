"""Emit a finite TLC model from the same checked communication prerequisites."""

import argparse
from pathlib import Path

from examples.distributed.exchange import MATCHES, exchange

from loopty.stdlib.progress import Protocol


def model(plan, matches):
    return protocol_model(Protocol(plan, matches))


def protocol_model(protocol):
    """Preserve local completions, matched waits and bounded slot pools."""
    edges = protocol.dependencies()
    # Numeric IDs avoid interpreting user-supplied event names as TLA+.
    ids = {name: i for i, name in enumerate(edges, 1)}
    rows = ["{" + ", ".join(str(ids[p]) for p in reqs) + "}" for reqs in edges.values()]
    releases = protocol.completions()
    guards = []
    for pool in protocol.pools:
        # A wait may also post a new request. Return its old slot first.
        for issue in pool.issues:
            live = [
                rf"(IF {ids[x]} \in done /\ "
                rf"{ids[releases[x]]} \notin done THEN 1 ELSE 0)"
                for x in pool.issues
                if releases[x] != issue
            ]
            if len(live) >= pool.slots:
                guards.append(
                    rf"            /\ (i = {ids[issue]} => "
                    f"{' + '.join(live)} < {pool.slots})"
                )
    return r"""---- MODULE Exchange ----
EXTENDS Naturals, Sequences
VARIABLE done
Requires == <<ROWS>>
Events == 1..Len(Requires)
Init == done = {}
Ready(i) == /\ i \notin done
            /\ Requires[i] \subseteq doneGUARDS
Step == \E i \in Events : Ready(i) /\ done' = done \cup {i}
Complete == done = Events
Next == Step \/ (Complete /\ UNCHANGED done)
Spec == Init /\ [][Next]_done /\ WF_done(Step)
Terminates == <>Complete
====
""".replace("ROWS", ", ".join(rows)).replace(
        "GUARDS", "".join("\n" + g for g in guards)
    )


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

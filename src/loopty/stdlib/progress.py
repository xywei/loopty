"""Finite rendezvous protocols over execution plans with fixed matching."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from loopty.execution import ExecutionPlan


@dataclass(frozen=True)
class Progress:
    """A complete order or the events reaching a stalled state.

    The graph check reports a cycle with its repeated endpoint. With credits,
    states counts distinct states discovered and blocked names the reasons
    each unfinished agent stalls at the end of a shortest deadlock trace.
    """

    prefix: tuple[str, ...]
    cycle: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    states: int | None = None

    @property
    def ok(self) -> bool:
        return not self.cycle and not self.blocked

    def require(self) -> None:
        if self.cycle:
            raise ValueError("cyclic rendezvous: " + " -> ".join(self.cycle))
        if self.blocked:
            raise ValueError(
                f"deadlock after {self.prefix!r}: " + "; ".join(self.blocked)
            )


def prerequisites(plan: ExecutionPlan, matches: Iterable[tuple[str, str]]):
    """Predecessors when completing a request requires both ends to be posted.

    Every asynchronous event in this model is a point-to-point request.
    Entries in matches are (send, receive) issue names. Other operations
    and explicit synchronization edges have the plan's usual semantics.
    """
    plan.check().require()
    events = {e.name: e for e in plan.events}
    partners = {}
    for send, receive in matches:
        for name, peer in ((send, receive), (receive, send)):
            if name not in events or not events[name].asynchronous:
                raise ValueError(f"expected asynchronous issue {name}")
            if name in partners:
                raise ValueError(f"request {name} matched twice")
            partners[name] = peer
        a, b = events[send], events[receive]
        if not a.reads or a.writes or not b.writes or b.reads:
            raise ValueError("pair a read-only send with a write-only receive")

    needed = {name: set() for name in events}
    last = {}
    for e in plan.events:
        if e.agent in last:
            needed[e.name].add(last[e.agent])
        last[e.agent] = e.name
        if e.asynchronous and e.name not in partners:
            raise ValueError(f"unmatched request {e.name}")
        for issue in e.completes:
            if events[issue].agent != e.agent:
                raise ValueError(f"request {issue} must complete on its own agent")
            if issue not in partners:
                raise ValueError(f"unmatched request {issue}")
            needed[e.name].update((issue, partners[issue]))
    for edge in plan.syncs:
        needed[edge.after].add(edge.before)
    return MappingProxyType({k: tuple(sorted(v)) for k, v in needed.items()})


def check_progress(plan: ExecutionPlan, matches: Iterable[tuple[str, str]]) -> Progress:
    """Check progress for finite, one-shot actions with monotone prerequisites.

    Each step removes one event. Every maximal execution finishes exactly
    when this graph has no cycle, assuming enabled operations can execute.
    This statement excludes unmodeled waits, wildcard matching and loops.
    """
    graph = TopologicalSorter(prerequisites(plan, matches))
    cycle = ()
    try:
        graph.prepare()
    except CycleError as error:
        cycle = tuple(error.args[1])
    prefix = []
    while graph.is_active():
        ready = graph.get_ready()
        prefix.extend(ready)
        graph.done(*ready)
    return Progress(tuple(prefix), cycle)


@dataclass(frozen=True)
class Credits:
    """Requests sharing a finite number of slots from issue to completion.

    A request may occupy one slot in each of several pools. The caller
    chooses which requests compete, e.g. just sends on a particular link.
    """

    name: str
    slots: int
    issues: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name the credit pool")
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("expected a positive slot count")
        if isinstance(self.issues, str):
            raise TypeError("pass a sequence of request names")
        object.__setattr__(self, "issues", tuple(self.issues))
        if any(not isinstance(i, str) or not i.strip() for i in self.issues):
            raise ValueError("expected nonempty request names")
        if not self.issues or len(self.issues) != len(set(self.issues)):
            raise ValueError("a pool needs distinct request names")


@dataclass(frozen=True)
class Rendezvous:
    """A plan with fixed message pairs. Fragments can leave requests open.

    Join fragments before checking. Each transform may permute events and
    edit explicit edges, preserving request identities and rank assignments.
    Use distinct message tags or other guarantees to realize the given pairs.
    """

    plan: ExecutionPlan
    matches: tuple[tuple[str, str], ...] = ()
    pools: tuple[Credits, ...] = ()

    def __post_init__(self):
        pairs = []
        for pair in self.matches:
            if isinstance(pair, str):
                raise TypeError("pass pairs of request names")
            send, receive = pair
            pairs.append((send, receive))
        object.__setattr__(self, "matches", tuple(pairs))
        object.__setattr__(self, "pools", tuple(self.pools))

    def then(self, other: Rendezvous, *, syncs=()) -> Rendezvous:
        return Rendezvous(
            self.plan.then(other.plan, syncs=syncs),
            self.matches + other.matches,
            self.pools + other.pools,
        )

    def limited(self, *pools: Credits) -> Rendezvous:
        """Attach bounds that persist through later edits and joins."""
        return replace(self, pools=self.pools + pools)

    def check(self, *, max_states: int = 10_000) -> Progress:
        """Use the graph check unless finite credits require exploration."""
        if type(max_states) is not int or max_states < 1:
            raise ValueError("expected a positive state limit")
        if self.pools:
            return self._explore(max_states)
        return check_progress(self.plan, self.matches)

    def transform(self, *edits, max_states: int = 10_000) -> Rendezvous:
        current = self
        for edit in edits:
            plan = current.plan.transform(edit)
            if set(plan.events) != set(current.plan.events):
                raise ValueError("rendezvous edits must preserve events and endpoints")
            current = replace(current, plan=plan)
            current.check(max_states=max_states).require()
        return current

    def _explore(self, max_states: int) -> Progress:
        """Explore all finite interleavings with blocking request allocation.

        A wait returns its slots before a new issue in the same event.
        A slot stays occupied until explicit completion, even if data has
        arrived. This models bounded request handles, not MPI buffering.
        No choices of peer or wait-any semantics are inferred. Exceeding
        the search bound raises OverflowError, never a successful proof.
        """
        pools = self.pools
        deps = prerequisites(self.plan, self.matches)
        completed_at = {
            issue: e.name for e in self.plan.events for issue in e.completes
        }
        if len({p.name for p in pools}) != len(pools):
            raise ValueError("pool names must be unique")
        for p in pools:
            unknown = set(p.issues) - completed_at.keys()
            if unknown:
                raise ValueError(f"{p.name} names unknown requests {sorted(unknown)}")

        # Each agent is serial. A counter per agent therefore determines
        # both the executed events and the outstanding claims. Paths that
        # reach the same counters have identical futures.
        programs = {}
        for e in self.plan.events:
            programs.setdefault(e.agent, []).append(e.name)
        agents = tuple(programs.values())
        at = {
            name: (a, i) for a, seq in enumerate(agents) for i, name in enumerate(seq)
        }

        def past(state, name):
            a, i = at[name]
            return state[a] > i

        first = (0,) * len(agents)
        last = tuple(map(len, agents))
        todo = deque([first])
        parent = {first: None}

        def report(state, blocked=()):
            path = []
            while parent[state] is not None:
                state, event = parent[state]
                path.append(event)
            return Progress(
                tuple(reversed(path)), blocked=tuple(blocked), states=len(parent)
            )

        while todo:
            state = todo.popleft()
            if state == last:
                continue
            blocked = []
            moved = False
            for a, seq in enumerate(agents):
                if state[a] == len(seq):
                    continue
                name = seq[state[a]]
                missing = [n for n in deps[name] if not past(state, n)]
                if missing:
                    blocked.append(f"{name} needs {', '.join(missing)}")
                    continue
                for p in pools:
                    if name not in p.issues:
                        continue
                    holders = [
                        i
                        for i in p.issues
                        if past(state, i)
                        and not past(state, completed_at[i])
                        and completed_at[i] != name
                    ]
                    if len(holders) >= p.slots:
                        blocked.append(f"{name} needs {p.name} held by {holders}")
                        break
                else:
                    moved = True
                    nxt = (*state[:a], state[a] + 1, *state[a + 1 :])
                    if nxt not in parent:
                        if len(parent) >= max_states:
                            raise OverflowError(f"search exceeded {max_states} states")
                        parent[nxt] = state, name
                        todo.append(nxt)
            if not moved:
                return report(state, blocked)
        return report(last)

"""Finite progress and buffer lifetimes for local and paired operations."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.runtime._common import check_int, check_name


@dataclass(frozen=True)
class Progress:
    """A complete order or the events reaching a stalled state."""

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


def prerequisites(plan: ExecutionPlan, matches: Iterable[tuple[str, str]], *, local=()):
    """Predecessors when completing a request requires both ends to be posted."""
    plan.check().require()
    events = {e.name: e for e in plan.events}
    if isinstance(local, str):
        raise TypeError("pass a sequence of local issue names")
    partners: dict[str, str | None] = {}

    def register(name, peer):
        if name not in events or not events[name].asynchronous:
            raise ValueError(f"expected asynchronous issue {name}")
        if name in partners:
            raise ValueError(f"request {name} matched twice")
        partners[name] = peer

    for name in local:
        register(name, None)
    for send, receive in matches:
        register(send, receive)
        register(receive, send)
        a, b = events[send], events[receive]
        if not a.reads or a.writes or not b.writes or b.reads:
            raise ValueError("pair a read-only send with a write-only receive")

    needed, last = {name: set() for name in events}, {}
    for e in plan.events:
        if e.agent in last:
            needed[e.name].add(last[e.agent])
        last[e.agent] = e.name
        if e.asynchronous and e.name not in partners:
            raise ValueError(f"unmatched request {e.name}")
        for issue in e.completes:
            if partners.get(issue) is not None and events[issue].agent != e.agent:
                raise ValueError(f"request {issue} must complete on its own agent")
            if issue not in partners:
                raise ValueError(f"unmatched request {issue}")
            needed[e.name].add(issue)
            if partners[issue] is not None:
                needed[e.name].add(partners[issue])
    for edge in plan.syncs:
        needed[edge.after].add(edge.before)
    return MappingProxyType({k: tuple(sorted(v)) for k, v in needed.items()})


def check_progress(
    plan: ExecutionPlan, matches: Iterable[tuple[str, str]], *, local=()
) -> Progress:
    """Check progress for finite, one-shot actions with monotone prerequisites."""
    graph = TopologicalSorter(prerequisites(plan, matches, local=local))
    cycle: tuple[str, ...] = ()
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
    """Requests sharing a finite number of slots from issue to completion."""

    name: str
    slots: int
    issues: tuple[str, ...]

    def __post_init__(self):
        check_name(self.name, "name the credit pool")
        check_int(self.slots, "expected a positive slot count", lo=1)
        if isinstance(self.issues, str):
            raise TypeError("pass a sequence of request names")
        issues = tuple(self.issues)
        object.__setattr__(self, "issues", issues)
        for i in issues:
            check_name(i, "expected nonempty request names")
        if not issues or len(issues) != len(set(issues)):
            raise ValueError("a pool needs distinct request names")


@dataclass(frozen=True)
class Protocol:
    """A plan with explicit local issues, fixed message pairs, and credit pools."""

    plan: ExecutionPlan
    matches: tuple[tuple[str, str], ...] = ()
    pools: tuple[Credits, ...] = ()
    local: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if isinstance(self.local, str):
            raise TypeError("pass a sequence of local issue names")
        object.__setattr__(self, "local", tuple(self.local))
        pairs = []
        for pair in self.matches:
            if isinstance(pair, str):
                raise TypeError("pass pairs of request names")
            send, receive = pair
            pairs.append((send, receive))
        object.__setattr__(self, "matches", tuple(pairs))
        object.__setattr__(self, "pools", tuple(self.pools))

    def then(self, other: Protocol, *, syncs=()) -> Protocol:
        return Protocol(
            self.plan.then(other.plan, syncs=syncs),
            self.matches + other.matches,
            self.pools + other.pools,
            local=self.local + other.local,
        )

    def limited(self, *pools: Credits) -> Protocol:
        """Attach bounds that persist through later edits and joins."""
        return replace(self, pools=self.pools + pools)

    def check(self, *, max_states: int = 10_000) -> Progress:
        """Use the graph check unless finite credits require exploration."""
        check_int(max_states, "expected a positive state limit", lo=1)
        if self.pools:
            return self._explore(max_states)
        return check_progress(self.plan, self.matches, local=self.local)

    def transform(self, *edits, max_states: int = 10_000) -> Protocol:
        current = self
        for edit in edits:
            plan = current.plan.transform(edit)
            if set(plan.events) != set(current.plan.events):
                raise ValueError("rendezvous edits must preserve events and endpoints")
            current = replace(current, plan=plan)
            current.check(max_states=max_states).require()
        return current

    def completions(self):
        """Issue to release event. Call dependencies() first for validation."""
        return {issue: e.name for e in self.plan.events for issue in e.completes}

    def dependencies(self):
        """Static prerequisites. Credit availability also depends on runtime state."""
        deps = prerequisites(self.plan, self.matches, local=self.local)
        completed_at = self.completions()
        if len({p.name for p in self.pools}) != len(self.pools):
            raise ValueError("pool names must be unique")
        for p in self.pools:
            if unknown := set(p.issues) - completed_at.keys():
                raise ValueError(f"{p.name} names unknown requests {sorted(unknown)}")
        return deps

    def lower(self, adapter, *, max_states=10_000):
        """Pass the whole checked protocol, including matches, to an adapter."""
        self.check(max_states=max_states).require()
        return adapter(self)

    def trace(self, *, max_states=10_000):
        """Show the live borrows after each action of one feasible execution."""
        progress = self.check(max_states=max_states)
        events = {e.name: e for e in self.plan.events}
        deps = self.dependencies()
        peers = {x: y for a, b in self.matches for x, y in ((a, b), (b, a))}
        held, steps = {}, []
        for name in progress.prefix:
            e = events[name]
            for issue in e.completes:
                del held[issue]
            if e.asynchronous:
                held[name] = Borrow(name, peers.get(name), e.reads, e.writes)
            steps.append(Action(e, deps[name], tuple(held.values())))
        return Timeline(progress, tuple(steps))

    def _explore(self, max_states: int) -> Progress:
        pools, deps, completed_at = self.pools, self.dependencies(), self.completions()
        programs: dict[str, list[str]] = {}
        for e in self.plan.events:
            programs.setdefault(e.agent, []).append(e.name)
        agents = tuple(programs.values())
        at = {
            name: (a, i) for a, seq in enumerate(agents) for i, name in enumerate(seq)
        }
        past = lambda state, name: state[at[name][0]] > at[name][1]  # noqa: E731
        first, last = (0,) * len(agents), tuple(map(len, agents))
        todo, parent = deque([first]), {first: None}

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
            blocked, moved = [], False
            for a, seq in enumerate(agents):
                if state[a] == len(seq):
                    continue
                name = seq[state[a]]
                if missing := [n for n in deps[name] if not past(state, n)]:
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


Rendezvous = Protocol


@dataclass(frozen=True)
class Borrow:
    issue: str
    peer: str | None
    reads: tuple[str, ...]
    writes: tuple[str, ...]


@dataclass(frozen=True)
class Action:
    event: Event
    needs: tuple[str, ...]
    held: tuple[Borrow, ...]


@dataclass(frozen=True)
class Timeline:
    progress: Progress
    steps: tuple[Action, ...]

    def to_dict(self):
        return asdict(self)


def handoff(move: Event, *, receiver: str | None = None) -> Protocol:
    """Implement an asynchronous copy as a local issue or paired posts."""
    if not move.asynchronous or move.completes or not move.reads or not move.writes:
        raise ValueError("expected a pure asynchronous copy issue")
    if set(move.reads) & set(move.writes):
        raise ValueError("source and destination must be disjoint")
    name = move.name
    done = Event(f"{name}.done", move.agent, completes=(name,))
    if receiver is None:
        return Protocol(ExecutionPlan((move, done)), local=(name,))
    receive = Event(f"{name}.receive", receiver, writes=move.writes, asynchronous=True)
    ready = Event(f"{name}.ready", receiver, completes=(receive.name,))
    return Protocol(
        ExecutionPlan((replace(move, writes=()), receive, done, ready)),
        ((name, receive.name),),
    )

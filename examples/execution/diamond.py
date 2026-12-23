"""Compare both orders of two plan transformations under a chosen observation."""

from dataclasses import replace

from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.synchronization import substitute


def swap(left, right):
    """Interchange two neighboring events, retaining all the existing syncs."""

    def apply(plan):
        events = list(plan.events)
        i = [e.name for e in events].index(left)
        if i + 1 == len(events) or events[i + 1].name != right:
            raise ValueError("expected adjacent events in the requested order")
        events[i], events[i + 1] = events[i + 1], events[i]
        return replace(plan, events=tuple(events))

    return apply


def diamond():
    writes = tuple(Event(k, "worker", writes=(k,)) for k in "abcd")
    total = Event("sum", "worker", reads=tuple("abcd"), writes=("result",))
    source = ExecutionPlan((*writes, total))
    f, g = swap("a", "b"), swap("c", "d")
    return source.transform(f, g), source.transform(g, f)


def competing_removals():
    source = Event("send", "p", writes=("x",))
    ready = Event("ready", "q")
    use = Event("use", "q", reads=("x",))
    early = Sync("send", "ready", participants=("p", "q"))
    late = replace(early, after="use")
    base = ExecutionPlan((source, ready, use), (early, late))
    return base, substitute((early,)), substitute((late,))


if __name__ == "__main__":
    a, b = diamond()
    print("Same plan:", a == b, [e.name for e in a.events])
    p, f, g = competing_removals()
    print("Individually valid:", p.transform(f).check().ok, p.transform(g).check().ok)
    print("Together:", g(f(p)).check().witness)

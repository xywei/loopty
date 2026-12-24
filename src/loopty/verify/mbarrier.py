"""Hopper barriers: one description that writes the CUDA and is checked.

A kernel with a producer warp and consumer warpgroups hands tiles over through
``mbarrier`` objects. A :class:`Protocol` lists what each role does in one round of
its loop. :meth:`Protocol.setup_code` and :meth:`Protocol.role_code` print the CUDA
of that list, and :func:`check` runs the same list under the rules of the PTX manual.
Neither has a second copy of the protocol, so the check is about the code that is
emitted. :func:`check_source` then reads the finished source once more.

The rules are those of the PTX ISA 9.5 manual (docs.nvidia.com/cuda/
parallel-thread-execution). A comment beside each rule names its section.

- A phase completes when the pending arrivals and the tx-count are both zero. The
  pending count then starts again from the count of ``mbarrier.init``.
- ``cp.async.mbarrier.arrive`` adds one to the pending count and takes it away when
  the copies are done. It is **not** an arrival. With ``.noinc`` it is one.
- ``mbarrier.try_wait.parity`` returns true when the current phase has the other
  parity.
- ``wgmma.mma_async`` reads shared memory through the async proxy. It sees what
  ordinary stores and ``cp.async`` wrote only after ``fence.proxy.async``.

The check runs the roles once and keeps what each thread can know from its waits. If
every arrival is sure of its phase, and every wait of the phase that it means, then
arrivals and waits pair up in the same way in every order of the threads, and one run
decides about all orders. Both conditions are checked. The rounds are run until the
state repeats, with the conditions and parities evaluated for "round ``2*S*t + r``, any
``t >= 1``", so the answer holds for every number of rounds.

What the check takes for granted: the statements in a ``run`` step touch the buffers
that the step names, the pointers point where the names say, and the device follows the
manual.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from lanky.ledger import Fact


__all__ = [
    "Barrier",
    "BarrierProtocolError",
    "BarrierReport",
    "Protocol",
    "Role",
    "Step",
    "arrive",
    "arrive_after_copies",
    "bulk_copy",
    "check",
    "check_source",
    "commit_group",
    "expect_bytes",
    "fence_registers",
    "fence_shared_memory",
    "leave",
    "require",
    "run",
    "wait",
    "wait_group",
]

# PTX 9.7.15.16.3, table 43: the limits of the counts of an mbarrier (layout v0).
MAX_COUNT = 2**20 - 1


class BarrierProtocolError(ValueError):
    """The emitted threads would hang, or read or overwrite a tile at a wrong time."""

    def __init__(self, message: str, report: BarrierReport | None = None) -> None:
        super().__init__(message)
        self.report = report


# {{{ the steps


@dataclass(frozen=True)
class Step:
    """One thing that every thread of a role does in a round (or lane 0, ``once``)."""

    kind: str
    barrier: str = ""
    slot: str = "st"
    parity: str = ""
    when: str = ""
    count: int = 0  # bytes, or the N of wgmma.wait_group
    noinc: bool = False
    once: bool = False
    copies: tuple[str, ...] = ()  # buffers filled with cp.async
    stores: tuple[str, ...] = ()  # buffers filled with ordinary stores
    multiplies: tuple[str, ...] = ()  # buffers read by wgmma.mma_async
    text: str = field(default="", repr=False)

    def ptx(self) -> str:
        """The PTX instruction of the step."""
        return _PTX_OF[self.kind](self)

    def cuda(self) -> str:
        """The CUDA statement of the step."""
        if self.kind == "run":
            return self.text
        call = _CALL_OF[self.kind](self)
        guards = [g for g in (("lane == 0" if self.once else ""), self.when) if g]
        if guards:
            return f"if ({' && '.join(guards)})\n    {call}"
        return call


def wait(barrier: str, *, parity: str, slot: str = "st", when: str = "",
         once: bool = False) -> Step:
    """Wait until the phase of this parity has completed."""
    return Step("wait", barrier, slot, parity=parity, when=when, once=once)


def arrive(barrier: str, *, slot: str = "st") -> Step:
    """Arrive. Whoever waits for the phase sees this thread's earlier stores."""
    return Step("arrive", barrier, slot)


def arrive_after_copies(barrier: str, *, slot: str = "st", noinc: bool = False) -> Step:
    """Let the phase wait for this thread's ``cp.async`` copies.

    Without ``noinc`` this is not an arrival: follow it with :func:`arrive`.
    """
    return Step("arrive_after_copies", barrier, slot, noinc=noinc)


def expect_bytes(barrier: str, nbytes: int, *, slot: str = "st") -> Step:
    """Lane 0 arrives and makes the phase wait for ``nbytes`` of bulk copies."""
    return Step("expect_bytes", barrier, slot, count=nbytes, once=True)


def bulk_copy(buffer: str, barrier: str, nbytes: int, *, slot: str = "st",
              text: str = "") -> Step:
    """Lane 0 starts a TMA copy of ``nbytes`` that signals ``barrier``."""
    return Step("bulk_copy", barrier, slot, count=nbytes, once=True,
                copies=(buffer,), text=text)


def fence_shared_memory() -> Step:
    """Make generic writes to shared memory visible to ``wgmma``."""
    return Step("fence_shared_memory")


def fence_registers() -> Step:
    return Step("fence_registers")


def commit_group() -> Step:
    return Step("commit_group")


def wait_group(pending: int = 0) -> Step:
    """Wait until at most ``pending`` of the latest ``wgmma`` groups still run."""
    return Step("wait_group", count=pending)


def leave(when: str) -> Step:
    """Leave the loop early."""
    return Step("leave", when=when)


def run(
    text: str,
    *,
    copies: Iterable[str] = (),
    stores: Iterable[str] = (),
    multiplies: Iterable[str] = (),
    slot: str = "st",
) -> Step:
    """Any other CUDA statements, with the shared buffers that they touch."""
    return Step("run", slot=slot, copies=tuple(copies), stores=tuple(stores),
                multiplies=tuple(multiplies), text=text)


def _at(s: Step) -> str:
    return f"&{s.barrier}[{s.slot}]"


_CALL_OF: dict[str, Callable[[Step], str]] = {
    "wait": lambda s: (
        f"mbarrier_wait_parity({_at(s)}, static_cast<uint32_t>({s.parity}));"),
    "arrive": lambda s: f"mbarrier_arrive({_at(s)});",
    "arrive_after_copies": lambda s: (
        f"cp_async_mbarrier_arrive{'_noinc' if s.noinc else ''}({_at(s)});"),
    "expect_bytes": lambda s: f"mbarrier_arrive_expect_tx({_at(s)}, {s.count}u);",
    "bulk_copy": lambda s: s.text or f"/* TMA copy, {s.count} bytes */;",
    "fence_shared_memory": lambda s: "fence_proxy_async();",
    "fence_registers": lambda s: "wgmma_fence();",
    "commit_group": lambda s: "wgmma_commit_group();",
    "wait_group": lambda s: f"wgmma_wait_group<{s.count}>();",
    "leave": lambda s: "break;",
}

_PTX_OF: dict[str, Callable[[Step], str]] = {
    "wait": lambda s: "mbarrier.try_wait.parity.shared.b64",
    "arrive": lambda s: "mbarrier.arrive.shared.b64",
    "arrive_after_copies": lambda s: (
        f"cp.async.mbarrier.arrive{'.noinc' if s.noinc else ''}.shared.b64"),
    "expect_bytes": lambda s: "mbarrier.arrive.expect_tx.shared.b64",
    "bulk_copy": lambda s: "cp.async.bulk.tensor.shared.global",
    "fence_shared_memory": lambda s: "fence.proxy.async.shared::cta",
    "fence_registers": lambda s: "wgmma.fence.sync.aligned",
    "commit_group": lambda s: "wgmma.commit_group.sync.aligned",
    "wait_group": lambda s: "wgmma.wait_group.sync.aligned",
    "leave": lambda s: "break",
    "run": lambda s: "",
}

_ADDRESS = "    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));\n"


def _helper(head: str, body: str) -> str:
    return f"__device__ __forceinline__ void {head}\n{{\n{body}}}"


def _on_barrier(name: str, ptx: str, more: str = "", operand: str = "") -> str:
    return _helper(
        f"{name}(uint64_t *bar{more})",
        f'{_ADDRESS}    asm volatile("{ptx} [%0]{", %1" if operand else ""};\\n"\n'
        f'                 :: "r"(addr){operand} : "memory");\n',
    )


def _wait_helper(limit: int | None) -> str:
    """The wait loop; with ``limit``, one that stops the kernel after so many cycles."""
    # PTX 9.7.15.16.19: the predicate is false for the current phase.
    watch = "" if limit is None else "    const long long begin = clock64();\n"
    stop = (
        "" if limit is None
        else f"        if (!done && clock64() - begin > {limit}LL) __trap();\n"
    )
    return _helper(
        "mbarrier_wait_parity(uint64_t *bar, uint32_t phase)",
        f"{_ADDRESS}{watch}    uint32_t done = 0u;\n    while (!done) {{\n"
        '        asm volatile("{\\n.reg .pred p;\\n"\n'
        '            "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n"\n'
        '            "selp.u32 %0, 1, 0, p;\\n}\\n"\n'
        '            : "=r"(done) : "r"(addr), "r"(phase) : "memory");\n'
        f"{stop}    }}\n",
    )


def helpers(wait_limit: int | None = None) -> dict[str, str]:
    """The CUDA helper that each step calls, by its name."""
    return {
        "mbarrier_init": _on_barrier(
            "mbarrier_init", "mbarrier.init.shared.b64",
            ", uint32_t arrive_count", ', "r"(arrive_count)'),
        "cp_async_mbarrier_arrive": _on_barrier(
            "cp_async_mbarrier_arrive", "cp.async.mbarrier.arrive.shared.b64"),
        "cp_async_mbarrier_arrive_noinc": _on_barrier(
            "cp_async_mbarrier_arrive_noinc",
            "cp.async.mbarrier.arrive.noinc.shared.b64"),
        "mbarrier_arrive": _helper(
            "mbarrier_arrive(uint64_t *bar)",
            f"{_ADDRESS}    uint64_t state;\n"
            '    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\\n"\n'
            '                 : "=l"(state) : "r"(addr) : "memory");\n'),
        "mbarrier_arrive_expect_tx": _helper(
            "mbarrier_arrive_expect_tx(uint64_t *bar, uint32_t nbytes)",
            f"{_ADDRESS}    uint64_t state;\n"
            '    asm volatile("mbarrier.arrive.expect_tx.shared.b64 %0, [%1], %2;\\n"\n'
            '                 : "=l"(state) : "r"(addr), "r"(nbytes) : "memory");\n'),
        "mbarrier_wait_parity": _wait_helper(wait_limit),
        "fence_proxy_async": _helper(
            "fence_proxy_async()",
            '    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n'),
        "wgmma_fence": _helper(
            "wgmma_fence()",
            '    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n'),
        "wgmma_commit_group": _helper(
            "wgmma_commit_group()",
            '    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n'),
        "wgmma_wait_group": "template <int N>\n" + _helper(
            "wgmma_wait_group()",
            '    asm volatile("wgmma.wait_group.sync.aligned %0;\\n"'
            ' :: "n"(N) : "memory");\n'),
    }


# }}}


# {{{ the description


@dataclass(frozen=True)
class Barrier:
    """``stages`` barriers in a ring, each made for ``count`` arrivals a phase."""

    name: str
    count: int


@dataclass(frozen=True)
class Role:
    """The threads ``first`` to ``first + threads - 1`` and their round."""

    name: str
    first: int
    threads: int
    body: tuple[Step, ...]
    loop: tuple[str, str] | None = None  # its own bounds, if not the protocol's

    def without(self, *kinds: str) -> Role:
        """The role with the steps of these kinds left out."""
        return replace(self, body=tuple(s for s in self.body if s.kind not in kinds))


@dataclass(frozen=True)
class Protocol:
    """Who waits for whom in a ring of ``stages`` slots.

    ``names`` are the integers that a round defines from ``iter``, its number.
    Conditions, parities and slots are C expressions in them. ``stages`` is
    ``STAGES`` there.
    """

    name: str
    stages: int
    barriers: tuple[Barrier, ...]
    roles: tuple[Role, ...]
    loop: tuple[str, str] = ("blk_start", "blk_end")
    names: tuple[tuple[str, str], ...] = (
        ("st", "iter % STAGES"), ("epoch", "iter / STAGES"))
    init_before_sync: bool = True

    def barrier(self, name: str) -> Barrier:
        for one in self.barriers:
            if one.name == name:
                return one
        raise BarrierProtocolError(
            f"{self.name}: a step uses the barrier {name!r}, which is not declared")

    def role(self, name: str) -> Role:
        return next(r for r in self.roles if r.name == name)

    def change(self, name: str, edit: Callable[[Role], Role]) -> Protocol:
        """The protocol with one role edited."""
        return replace(self, roles=tuple(
            edit(r) if r.name == name else r for r in self.roles))

    # the CUDA

    def setup_code(self, indent: str = "    ") -> str:
        """Thread 0 makes the barriers. ``__syncthreads()`` must follow."""
        lines = [
            "if (tid == 0) {", "    #pragma unroll",
            "    for (int st = 0; st < STAGES; ++st) {",
            *(f"        mbarrier_init(&{b.name}[st], {b.count}u);"
              for b in self.barriers),
            "    }", "}",
        ]
        return "\n".join(indent + line for line in lines)

    def role_code(self, name: str, indent: str = "    ") -> str:
        """The loop of one role."""
        role = self.role(name)
        start, end = role.loop or self.loop
        lets = ", ".join(f"{n} = {text}" for n, text in self.names)
        lines = [f"for (int blk = {start}; blk < {end}; ++blk) {{",
                 f"    const int iter = blk - {start}, {lets};"]
        lines = [indent + line for line in lines]
        for step in role.body:
            # The text of a run step comes with its own indentation.
            lines += [step.text] if step.kind == "run" else [
                f"{indent}    {line}" for line in step.cuda().split("\n")]
        return "\n".join([*lines, indent + "}"])


# }}}


# {{{ C expressions, for one round and for all late rounds


class _Line(NamedTuple):
    """``a*t + b`` for every integer ``t >= 1``."""

    a: int
    b: int


class _NotDecided(ValueError):
    pass


def _c_mod(left: Any, m: int) -> int:
    if isinstance(left, _Line):
        if left.a % m:
            raise _NotDecided(f"remainder by {m}")
        left = left.b % m if left.a >= 0 and left.a + left.b >= 0 else left
    if isinstance(left, _Line) or left < 0:
        raise _NotDecided("a remainder of a negative number")
    return left % m


def _c_div(left: Any, m: int) -> Any:
    if isinstance(left, _Line):
        if left.a % m or left.a < 0 or left.a + left.b < 0:
            raise _NotDecided(f"quotient by {m}")
        return _Line(left.a // m, left.b // m)
    if left < 0:
        raise _NotDecided("a quotient of a negative number")
    return left // m


def _sign(value: Any) -> tuple[bool, bool]:
    """Whether ``value`` is negative and whether it is zero, for every ``t``."""
    if not isinstance(value, _Line):
        return value < 0, value == 0
    a, b = value
    if a == 0:
        return b < 0, b == 0
    if a > 0 and a + b > 0:
        return False, False
    if a < 0 and a + b < 0:
        return True, False
    raise _NotDecided("a comparison that changes with the round")


def _evaluate(node: ast.AST, env: Mapping[str, Any]) -> Any:
    """The value of a C integer expression."""
    match node:
        case ast.Constant(value=int() as v):
            return int(v)
        case ast.Name(id=name):
            if name not in env:
                raise _NotDecided(f"the unknown name {name}")
            return env[name]
        case ast.UnaryOp(op=ast.USub(), operand=x):
            return _evaluate(ast.BinOp(ast.Constant(0), ast.Sub(), x), env)
        case ast.BinOp(left=lhs, op=op, right=rhs):
            x, y = _evaluate(lhs, env), _evaluate(rhs, env)
            if isinstance(op, ast.Add | ast.Sub):
                sign = 1 if isinstance(op, ast.Add) else -1
                if isinstance(x, _Line) or isinstance(y, _Line):
                    p = x if isinstance(x, _Line) else _Line(0, x)
                    q = y if isinstance(y, _Line) else _Line(0, y)
                    return _Line(p.a + sign * q.a, p.b + sign * q.b)
                return x + sign * y
            if isinstance(y, _Line):
                raise _NotDecided("this expression")
            if isinstance(op, ast.Mod) and y > 0:
                return _c_mod(x, y)
            if isinstance(op, ast.Div) and y > 0:
                return _c_div(x, y)
            if isinstance(op, ast.BitAnd) and y == 1:
                if isinstance(x, _Line):
                    if x.a % 2:
                        raise _NotDecided("a parity")
                    return x.b & 1
                return x & 1
        case ast.Compare(left=lhs, ops=[op], comparators=[rhs]):
            diff = _evaluate(ast.BinOp(lhs, ast.Sub(), rhs), env)
            below, same = _sign(diff)
            answer = {ast.Lt: below, ast.GtE: not below,
                      ast.LtE: below or same, ast.Gt: not (below or same),
                      ast.Eq: same, ast.NotEq: not same}
            return answer[type(op)]
    raise _NotDecided(f"the expression {ast.unparse(node)!r}")


@lru_cache(maxsize=256)
def _parsed(text: str) -> ast.expr:
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise _NotDecided(f"the expression {text!r}") from exc


class _Rounds:
    """The values of expressions in round ``k``, for a period of rounds.

    ``k < period`` stands for itself, and ``period + r`` for every later round
    that leaves the remainder ``r``.
    """

    def __init__(self, protocol: Protocol) -> None:
        self.protocol = protocol
        self.period = 2 * protocol.stages
        self._memo: dict[tuple[str, int], Any] = {}

    def fold(self, k: int) -> int:
        return k if k < self.period else self.period + k % self.period

    def __call__(self, text: str, k: int) -> Any:
        k = self.fold(k)
        if (text, k) not in self._memo:
            here: Any = k if k < self.period else _Line(self.period, k - self.period)
            env: dict[str, Any] = {"iter": here, "STAGES": self.protocol.stages}
            for name, value in self.protocol.names:
                env[name] = _evaluate(_parsed(value), env)
            self._memo[text, k] = _evaluate(_parsed(text), env)
        return self._memo[text, k]

    def slot(self, step: Step, k: int) -> int:
        try:
            value = self(step.slot, k)
        except _NotDecided as exc:
            raise BarrierProtocolError(
                f"{self.protocol.name}: the slot {step.slot!r} is not decided by the "
                f"round: {exc}") from exc
        if isinstance(value, _Line) or not 0 <= value < self.protocol.stages:
            raise BarrierProtocolError(
                f"{self.protocol.name}: {step.barrier or 'a buffer'}[{step.slot}] is "
                f"outside the {self.protocol.stages} slots in round {k}")
        return value


# }}}


# {{{ the run


class _Wrong(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class BarrierReport:
    """What :func:`check` found."""

    protocol: Protocol
    ok: bool
    rounds: int  # how many rounds were run until they repeat, or until the fault
    kind: str = ""
    reason: str = ""
    trace: tuple[str, ...] = ()

    def __str__(self) -> str:
        p = self.protocol
        if self.ok:
            return (
                f"{p.name}: every wait is answered, and every tile is read after it is "
                "written and before it is overwritten, for any number of rounds")
        if not self.trace:
            return f"{p.name}: {self.reason}"
        steps = "\n".join(f"  {i}. {line}" for i, line in enumerate(self.trace, 1))
        return (f"{p.name}: {self.reason}\nHow it gets there, with {self.rounds} "
                f"round{'s' * (self.rounds != 1)} of the loops:\n{steps}")

    @property
    def fact(self) -> Fact:
        statement = (
            f"the barriers of {self.protocol.name} neither hang nor hand over a tile "
            "at a wrong time, for any number of rounds")
        from lanky.ledger import Fact, Status, fact_id

        return Fact(
            id=fact_id("mbarrier-protocol", self.protocol.name),
            kind="mbarrier-protocol", statement=statement, term=None,
            status=Status.DECIDED if self.ok else Status.REFUTED,
            decided_by="loopty.verify.mbarrier",
            provenance={
                "trust_class": "decision-procedure",
                **({"rounds_until_repeat": self.rounds} if self.ok else {
                    "witness": self.trace, "reason": self.reason, "kind": self.kind}),
            },
            owner=self.protocol.name,
        )


# What a thread knows to have happened: ("steps", g) to the number of steps of group g,
# ("copies", g) to the number of steps whose cp.async copies are done, ("bulk", g, pc)
# to the last bulk copy of that step that is done, ("phase", b) to the last phase of
# barrier b that is complete. Waiting for a phase adds what its arrivals knew.
Known = dict[tuple, int]


def _join(into: Known, other: Known) -> None:
    for key, value in other.items():
        if into.get(key, -1) < value:
            into[key] = value


@dataclass
class _Group:
    """One thread of a role, or all the others of it. They run the same program."""

    role: Role
    threads: int
    first: bool
    round: int = 0
    pc: int = 0
    left: bool = False
    known: Known = field(default_factory=dict)
    fenced_memory: bool = False
    fenced_registers: bool = False
    running: list[list[tuple]] = field(default_factory=lambda: [[]])
    waited: dict[int, tuple[int, int]] = field(default_factory=dict)  # last phase

    @property
    def steps(self) -> int:
        return self.round * len(self.role.body) + self.pc


@dataclass
class _Bar:
    count: int
    phase: int = 0
    pending: int = 0
    bytes: int = 0
    carries: Known = field(default_factory=dict)  # of the current phase
    latest: int = -1  # the latest round that arrived in it
    done: Known = field(default_factory=dict)  # of the phase before
    done_latest: int = -1


class _Run:
    """One order of the steps, with what each thread knows.

    If every arrival is sure of its phase and every wait of the phase that it means,
    then all orders pair arrivals and waits in the same way. What a thread knows is
    then the same in every order, and one run decides about all of them. So these two
    things are checked at each step (:meth:`arrivals`, :meth:`wait`, :meth:`complete`).
    """

    def __init__(
        self, protocol: Protocol, rounds: int | None, leave_at: int | None = None
    ) -> None:
        self.p = protocol
        self.rounds = rounds
        self.leave_at = leave_at
        self.at = _Rounds(protocol)
        self.groups: list[_Group] = []
        for role in protocol.roles:
            self.groups.append(_Group(role, 1, True))
            if role.threads > 1:
                self.groups.append(_Group(role, role.threads - 1, False))
        self.bars = [_Bar(b.count, pending=b.count)
                     for b in protocol.barriers for _ in range(protocol.stages)]
        self.names = [f"{b.name}[{i}]" for b in protocol.barriers
                      for i in range(protocol.stages)]
        self.index = {b.name: i * protocol.stages
                      for i, b in enumerate(protocol.barriers)}
        # (buffer, slot, group, kind, pc) to (round, steps): the latest writes.
        self.writes: dict[tuple, tuple[int, int]] = {}
        # (buffer, slot, group, pc) to [round, steps when it was finished].
        self.reads: dict[tuple, list] = {}
        self.lines: list[list] = []

    def say(self, group: _Group | None, text: str, n: int = 0) -> None:
        """Add a line, or join it with the same step of the role's other threads."""
        key = None if group is None else (group.role.name, group.round, group.pc)
        if key is not None and self.lines and self.lines[-1][0] == key:
            self.lines[-1][1:] = [text, self.lines[-1][2] + n]
        else:
            self.lines.append([key, text, n])

    def trace(self) -> tuple[str, ...]:
        return tuple(
            ("" if key is None else f"{key[0]}, round {key[1]}: ")
            + text.replace("@@", str(n)) for key, text, n in self.lines)

    # barriers

    def wants(self, bar: _Bar) -> str:
        parts = [f"{bar.pending} arrival{'s' * (bar.pending != 1)}"] * bool(bar.pending)
        if bar.bytes > 0:
            parts.append(f"{bar.bytes} bytes that were announced")
        elif bar.bytes < 0:
            parts.append(f"the announcement of {-bar.bytes} bytes that came")
        return " and ".join(parts)

    def complete(self, b: int) -> bool:
        """PTX 9.7.15.16.8: a phase completes at zero arrivals and zero bytes."""
        bar = self.bars[b]
        if bar.pending or bar.bytes:
            return False
        waiters = [
            (g, group) for g, group in enumerate(self.groups)
            if any(s.kind == "wait" and s.barrier == self.names[b].split("[")[0]
                   and (group.first or not s.once) for s in group.role.body)]
        # PTX 9.7.15.16.19: a wait can tell only the current phase and the one before
        # apart. Whoever waits for the last phase has to be done when this one ends.
        for g, group in waiters:
            seen = group.waited.get(b)
            if bar.phase and (seen is None or seen[0] < bar.phase - 1
                              or bar.carries.get(("steps", g), -1) < seen[1]):
                raise _Wrong("missed phase", (
                    f"phase {bar.phase} of {self.names[b]} can complete before "
                    f"{group.role.name} has seen the end of phase {bar.phase - 1}. A "
                    "parity cannot tell the two apart from then on"))
        bar.carries[("phase", b)] = bar.phase
        bar.done, bar.done_latest = bar.carries, bar.latest
        bar.phase, bar.pending = bar.phase + 1, bar.count
        bar.carries, bar.latest = {}, -1
        return True

    def sure_of_phase(self, group: _Group, b: int) -> None:
        # PTX 9.7.15.16.5.1: a wait for each phase comes before the next arrival.
        bar = self.bars[b]
        if group.known.get(("phase", b), -1) < bar.phase - 1:
            raise _Wrong("unseen phase", (
                f"{group.role.name} arrives at {self.names[b]} in round {group.round} "
                f"without having seen the end of phase {bar.phase - 1}, for which the "
                "barrier has all its arrivals. In another order this arrival counts "
                "for that phase"))

    def arrivals(self, b: int, n: int, known: Known, round_: int) -> bool:
        bar = self.bars[b]
        if n > bar.pending:
            raise _Wrong("arrival count", (
                f"{self.names[b]} is made for {bar.count} arrivals a phase and gets "
                "more. The surplus counts for the next phase, which then completes "
                "too early"))
        bar.pending -= n
        _join(bar.carries, known)
        bar.latest = max(bar.latest, round_)
        return self.complete(b)

    # steps

    def write(self, g: int, buf: str, slot: int, kind: str) -> None:
        me = self.groups[g]
        name, k = me.role.name, me.round
        for r, other in enumerate(self.groups):
            for pc, s in enumerate(other.role.body):
                if buf not in s.multiplies:
                    continue
                old = max((w[0] for key, w in self.writes.items()
                           if key[:2] == (buf, slot) and w[0] < k), default=None)
                if old is None:
                    continue
                at, end = self.reads.get((buf, slot, r, pc), (-1, None))
                if at == old and end is None:
                    raise _Wrong("overwritten", (
                        f"{name} fills slot {slot} of {buf} for round {k} while the "
                        f"wgmma of {other.role.name} in round {old} may still read it"))
                if at < old or me.known.get(("steps", r), -1) < end:
                    raise _Wrong("overwritten", (
                        f"{name} fills slot {slot} of {buf} for round {k}, and no "
                        f"barrier tells it that {other.role.name} is done with round "
                        f"{old} in that slot"))
        self.writes[buf, slot, g, kind, me.pc] = (k, me.steps + 1)

    def read(self, g: int, buf: str, slot: int) -> None:
        me = self.groups[g]
        name, k = me.role.name, me.round
        if not me.fenced_registers:  # PTX 9.7.17.7.1
            raise _Wrong("register fence", (
                f"{name} starts wgmma after touching registers, without wgmma.fence"))
        for w, other in enumerate(self.groups):
            for pc, s in enumerate(other.role.body):
                if s.once and not other.first:
                    continue
                kinds = (["bulk"] if s.kind == "bulk_copy" and buf in s.copies else [
                    *(["copies"] if buf in s.copies else []),
                    *(["stores"] if buf in s.stores else [])])
                for kind in kinds:
                    at, steps = self.writes.get((buf, slot, w, kind, pc), (-1, 0))
                    key = {"copies": ("copies", w), "stores": ("steps", w),
                           "bulk": ("bulk", w, pc)}[kind]
                    if at != k or me.known.get(key, -1) < steps:
                        what = {"copies": "the cp.async copies",
                                "stores": "the ordinary stores",
                                "bulk": "the bulk copy"}[kind]
                        raise _Wrong("read too early", (
                            f"{name} reads slot {slot} of {buf} in round {k}, and no "
                            f"barrier has handed over {what} of {other.role.name} for "
                            "that round"))
                    if kind != "bulk" and not me.fenced_memory:
                        # PTX 9.7.17 and 9.7.17.7.1: another proxy, so a fence.
                        raise _Wrong("proxy fence", (
                            f"{name} starts wgmma on {buf} without fence.proxy.async "
                            f"after its wait, so wgmma may miss what {other.role.name} "
                            "wrote"))
        key = (buf, slot, g, me.pc)
        self.reads[key] = [k, None]
        me.running[-1].append(key)

    def wait(self, g: int, b: int, parity: int) -> bool:
        """PTX 9.7.15.16.19: true if the current phase has the other parity."""
        me, bar = self.groups[g], self.bars[b]
        if bar.phase % 2 == parity:
            return False
        phase, name = bar.phase - 1, me.role.name
        last = me.waited.get(b, (phase - 1, 0) if phase <= 0 else (-1, 0))[0]
        if me.known.get(("phase", b), -1) < phase - 1 or phase != last + 1:
            raise _Wrong("parity", (
                f"{name} waits at {self.names[b]} for parity {parity} in round "
                f"{me.round}. That is phase {phase}, and the last one that it has "
                f"seen is {last}. The wait returns at once, or at a phase that is not "
                "meant"))
        if bar.done_latest > me.round:
            raise _Wrong("last rounds", (
                f"{name} waits at {self.names[b]} in round {me.round} for an arrival "
                f"of round {bar.done_latest}, which does not come in the last rounds"))
        _join(me.known, bar.done)
        me.waited[b] = (phase, me.steps + 1)
        me.fenced_memory = False
        self.say(me, f"the wait at {self.names[b]} for parity {parity} ends")
        return True

    def step(self, g: int) -> bool:
        """Let group ``g`` do its next step, if it can."""
        me = self.groups[g]
        if me.left:
            return False
        if not me.role.body or (me.pc == 0 and me.round == self.rounds):
            me.left = True
            return True
        s, k, n = me.role.body[me.pc], me.round, me.threads
        me.known[("steps", g)] = me.steps  # everything before this step
        if not (s.once and not me.first) and self.applies(s, k):
            if s.kind == "leave":
                self.say(me, "leaves the loop early" + f" ({s.when})" * bool(s.when))
                me.left = True
                return True
            if s.kind == "wait":
                try:
                    parity = self.at(f"({s.parity}) & 1", k)
                except _NotDecided as exc:
                    raise BarrierProtocolError(
                        f"{self.p.name}: the parity {s.parity!r} of a wait at "
                        f"{s.barrier} is not decided by the round: {exc}") from exc
                if not self.wait(g, self.index[s.barrier] + self.at.slot(s, k), parity):
                    return False
            else:
                self.act(g, me, s, k, n)
        me.pc += 1
        if me.pc == len(me.role.body):
            me.pc, me.round = 0, k + 1
        return True

    def applies(self, s: Step, k: int) -> bool:
        if s.kind == "leave" and self.leave_at is not None:
            return k == self.leave_at
        try:
            return not s.when or bool(self.at(s.when, k))
        except _NotDecided as exc:
            if s.kind == "leave":
                return False
            raise BarrierProtocolError(
                f"{self.p.name}: the condition {s.when!r} of a {s.kind} is not decided "
                f"by the round, so the check cannot tell who waits: {exc}") from exc

    def act(self, g: int, me: _Group, s: Step, k: int, n: int) -> None:
        slot = self.at.slot(s, k) if (
            s.barrier or s.copies or s.stores or s.multiplies) else 0
        b = self.index[s.barrier] + slot if s.barrier else -1
        bar = self.bars[b]
        match s.kind:
            case "arrive" | "expect_bytes":
                self.sure_of_phase(me, b)
                bar.bytes += s.count  # PTX 9.7.15.16.16: before the arrival
                done = self.arrivals(b, n, me.known, k)
                self.say(me, f"{s.ptx()} at {self.names[b]}, " + (
                    "and the phase completes" if done
                    else f"which still lacks {self.wants(bar)}"))
            case "arrive_after_copies":
                self.sure_of_phase(me, b)
                if not s.noinc:
                    # PTX 9.7.15.16.18: "a zero-net change for the pending count".
                    if bar.pending + n > MAX_COUNT:
                        raise _Wrong("arrival count", (
                            f"the pending count of {self.names[b]} exceeds "
                            f"{MAX_COUNT}"))
                    bar.pending += n
                landed = {("copies", g): me.steps}
                self.arrivals(b, n, landed, k)
                self.say(me, f"{s.ptx()} at {self.names[b]}: " + (
                    "@@ arrivals once the copies are done" if s.noinc else
                    "the pending count goes up by @@ now and down by @@ when the "
                    f"copies are done. It still lacks {self.wants(bar)}"), n)
            case "bulk_copy":
                self.write(g, s.copies[0], slot, "bulk")
                bar.bytes -= s.count
                bar.carries[("bulk", g, me.pc)] = me.steps + 1
                bar.latest = max(bar.latest, k)
                self.complete(b)
                self.say(me, f"copies {s.count} bytes to {s.copies[0]}[{slot}], "
                             f"counted at {self.names[b]}")
            case "fence_shared_memory":
                me.fenced_memory = True
            case "fence_registers":
                me.fenced_registers = True
            case "commit_group":
                me.running.append([])
            case "wait_group":
                groups, last = me.running[:-1], me.running[-1]
                split = max(0, len(groups) - s.count)
                for key in (key for one in groups[:split] for key in one):
                    self.reads[key][1] = me.steps + 1
                me.running = [*groups[split:], last]
            case "run":
                for kind, bufs in (("copies", s.copies), ("stores", s.stores)):
                    for buf in bufs:
                        self.write(g, buf, slot, kind)
                for buf in s.multiplies:
                    self.read(g, buf, slot)
                if s.copies or s.stores:
                    names = " and ".join(dict.fromkeys(s.copies + s.stores))
                    self.say(me, f"fills slot {slot} of {names}")
                if s.multiplies:
                    names = " and ".join(s.multiplies)
                    self.say(me, f"wgmma reads slot {slot} of {names}")
                elif any(me.running):
                    raise _Wrong("wgmma not finished", (
                        f"{me.role.name} goes on to other work in round {k} while its "
                        "wgmma may still use the registers. wgmma.commit_group and "
                        "wgmma.wait_group 0 are missing"))
                else:
                    me.fenced_registers = False

    # what a stop means

    def stuck(self) -> str:
        out = []
        for group in self.groups:
            if group.left:
                continue
            s = group.role.body[group.pc]
            b = self.index[s.barrier] + self.at.slot(s, group.round)
            bar = self.bars[b]
            out.append((f"{group.role.name} waits at {self.names[b]} in round "
                        f"{group.round}, whose phase {bar.phase} still lacks "
                        f"{self.wants(bar)}", s.barrier))
        text = "the kernel hangs: " + "; ".join(dict.fromkeys(t for t, _ in out)) + "."
        for name in dict.fromkeys(name for _, name in out):
            for role in self.p.roles:
                kinds = [s.kind for s in role.body if s.barrier == name and not s.noinc]
                if "arrive_after_copies" in kinds and not {
                        "arrive", "expect_bytes"} & set(kinds):
                    text += (
                        f" cp.async.mbarrier.arrive of {role.name} at {name} is no "
                        "arrival: it adds one to the pending count and takes it away "
                        "again. Put mbarrier.arrive after it, or use .noinc.")
        return text

    def key(self) -> tuple:
        """The state, with rounds, steps and phases counted from the present ones."""
        base = min((g.round for g in self.groups if not g.left), default=0)

        def known(facts: Known) -> frozenset:
            return frozenset(
                (key, value - (self.bars[key[1]].phase if key[0] == "phase" else
                               base * len(self.groups[key[1]].role.body)))
                for key, value in facts.items())

        length = [len(g.role.body) for g in self.groups]
        return (
            self.at.fold(base),
            tuple((
                g.left, 0 if g.left else g.round - base, g.pc, known(g.known),
                g.fenced_memory, g.fenced_registers,
                tuple(tuple(one) for one in g.running),
                frozenset((b, phase - self.bars[b].phase, at - base * length[i])
                          for b, (phase, at) in g.waited.items()),
            ) for i, g in enumerate(self.groups)),
            tuple((b.phase % 2, b.phase > 0, b.pending, b.bytes, known(b.carries),
                   b.latest - base if b.latest >= 0 else None, known(b.done),
                   b.done_latest - base if b.done_latest >= 0 else None)
                  for b in self.bars),
            frozenset((key, k - base, at - base * length[key[2]])
                      for key, (k, at) in self.writes.items()),
            frozenset((key, k - base,
                       None if at is None else at - base * length[key[2]])
                      for key, (k, at) in self.reads.items()),
        )

    def go(self) -> None:
        """Run to the end, or, without an end, until the state comes again."""
        seen = set()
        while not all(g.left for g in self.groups):
            if self.rounds is None:
                key = self.key()
                if key in seen:
                    return
                seen.add(key)
                if len(seen) > 50 * self.p.stages:
                    raise BarrierProtocolError(
                        f"{self.p.name}: the rounds do not repeat, so the check cannot "
                        "decide about any number of them")
            moved = False
            for role in self.p.roles:
                mine = [g for g, x in enumerate(self.groups) if x.role is role]
                going = True
                # The threads of a role go side by side, each until it has to wait,
                # or is far ahead because it waits for nobody.
                while going:
                    far = 4 * self.p.stages + min(
                        (x.round for x in self.groups if not x.left), default=0)
                    going = any([
                        self.groups[g].round < far and self.step(g) for g in mine])
                    moved |= going
            if not moved:
                raise _Wrong("hang", self.stuck())


def _run(protocol: Protocol, rounds: int | None,
         leave_at: int | None = None) -> tuple[_Run, _Wrong | None]:
    run_ = _Run(protocol, rounds, leave_at)
    try:
        run_.go()
    except _Wrong as wrong:
        return run_, wrong
    return run_, None


@lru_cache(maxsize=64)
def _explore(protocol: Protocol) -> BarrierReport:
    problem = _at_a_glance(protocol)
    if problem:
        return BarrierReport(protocol, False, 0, *problem)
    endless, wrong = _run(protocol, None)
    reached = max(g.round for g in endless.groups)
    leaves: list[int | None] = [None]
    if any(s.kind == "leave" for r in protocol.roles for s in r.body):
        leaves += range(2 * protocol.stages)
    if wrong is None and len(leaves) == 1:
        return BarrierReport(protocol, True, reached)
    # The smallest number of rounds that shows it makes the shortest explanation.
    for rounds in range(1, reached + 2 * protocol.stages + 2):
        for leave_at in leaves:
            shown, why = _run(protocol, rounds, leave_at)
            if why is not None:
                return _refused(protocol, shown, why, rounds)
    if wrong is None:
        return BarrierReport(protocol, True, reached)
    return _refused(protocol, endless, wrong, reached + 1)


def _refused(protocol: Protocol, shown: _Run, why: _Wrong,
             rounds: int) -> BarrierReport:
    text = str(why).rstrip(".")
    return BarrierReport(protocol, False, rounds, why.kind, f"{text}.",
                         (*shown.trace(), text))


# }}}


# {{{ what needs no run


_HIDDEN = re.compile(
    r"mbarrier|\bbreak\b|\bcontinue\b|\breturn\b|\bgoto\b|__syncthreads|"
    r"fence_proxy|wgmma_(?:fence|commit_group|wait_group)|cp\.async\.bulk")
_PER_THREAD = re.compile(r"\b(tid\w*|lane|threadIdx|wg_id|warp_in_wg|group_id)\b")


def _without_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)


def _at_a_glance(p: Protocol) -> tuple[str, str, tuple[str, ...]] | None:
    """What needs no search: counts, warpgroups, the loops, and hidden steps."""
    def no(kind: str, text: str) -> tuple[str, str, tuple[str, ...]]:
        return kind, text, (text,)

    if not p.init_before_sync:
        return no("init", "a thread may use a barrier before thread 0 has made it. "
                          "__syncthreads() has to follow mbarrier.init")
    for b in p.barriers:
        if not 1 <= b.count <= MAX_COUNT:  # PTX 9.7.15.16.12
            return no("arrival count", f"mbarrier.init of {b.name} with {b.count}: the "
                                       f"count has to lie in 1..{MAX_COUNT}")
    bounds = {r.loop or p.loop for r in p.roles}
    if len(bounds) > 1:
        return no("loops differ", "the roles run different loops: " + ", ".join(
            f"{r.name} from {(r.loop or p.loop)[0]} to {(r.loop or p.loop)[1]}"
            for r in p.roles))
    if any(_PER_THREAD.search(text) for text in p.loop):
        return no("loops differ", f"the loop bounds {p.loop} depend on the thread")
    end = 0
    for r in sorted(p.roles, key=lambda r: r.first):
        if r.first != end:
            return no("threads", f"{r.name} starts at thread {r.first}, not at {end}")
        end += r.threads
        # PTX 9.7.17.1: four warps, the first one with a rank that 4 divides.
        if any(s.multiplies for s in r.body) and (r.first % 128 or r.threads % 128):
            return no("warpgroup", (
                f"{r.name} runs wgmma on threads {r.first} to {end - 1}. A warpgroup "
                "is 128 threads and starts at a multiple of 128"))
        for s in r.body:
            if s.barrier:
                p.barrier(s.barrier)
            hidden = s.kind == "run" and _HIDDEN.search(_without_comments(s.text))
            if hidden:
                return no("hidden step", (
                    f"the text of a run() step of {r.name} has {hidden.group()!r}. "
                    "Write it as a step, or the check does not see it"))
    return None


def check(protocol: Protocol) -> BarrierReport:
    """Run the protocol in every order, for any number of rounds."""
    return _explore(protocol)


def require(protocol: Protocol) -> BarrierReport:
    """:func:`check`, and raise :class:`BarrierProtocolError` if something is wrong."""
    report = check(protocol)
    if not report.ok:
        raise BarrierProtocolError(str(report), report)
    return report


# }}}


# {{{ reading the source back

_CALL = re.compile(
    r"\b(mbarrier_\w+|cp_async_mbarrier_\w+|fence_proxy_async|"
    r"wgmma_(?:fence|commit_group|wait_group)(?:<\d+>)?)\s*\(([^;]*)\);")


def _calls(text: str) -> list[str]:
    return [re.sub(r"\s+", "", m.group()) for m in _CALL.finditer(
        _without_comments(text))]


def check_source(source: str, protocol: Protocol, entry: str,
                 wait_limit: int | None = None) -> None:
    """Refuse a source whose barrier calls are not those of ``protocol``.

    ``entry`` is the name of the kernel. Its barrier calls, in the order of the text,
    have to be those of the setup and of the roles, and every helper that it calls
    has to be the one of this module.
    """
    at = source.find(f" {entry}(")
    body = source[at:]
    want = _calls(protocol.setup_code() + "\n" + "\n".join(
        protocol.role_code(r.name) for r in protocol.roles))
    got = _calls(body)
    if at < 0 or got != want:
        wrong = next((i for i, (a, b) in enumerate(zip(got, want, strict=False))
                      if a != b), min(len(got), len(want)))
        raise BarrierProtocolError(
            f"{protocol.name}: the source does not follow the checked protocol. Call "
            f"{wrong + 1} is {got[wrong] if wrong < len(got) else 'missing'}, and the "
            f"protocol has {want[wrong] if wrong < len(want) else 'nothing there'}")
    sync, first = body.find("__syncthreads();"), body.find(protocol.role_code(
        protocol.roles[0].name).strip().split("\n")[0])
    init = body.rfind("mbarrier_init(")
    if not init < sync < first:
        raise BarrierProtocolError(
            f"{protocol.name}: __syncthreads() has to stand between mbarrier_init and "
            "the loops")
    plain = _without_comments(body)
    leaves = sum(s.kind == "leave" for r in protocol.roles for s in r.body)
    if "mbarrier." in plain or len(
            re.findall(r"\b(?:break|return|goto)\b", plain)) != leaves:
        raise BarrierProtocolError(
            f"{protocol.name}: the kernel has a barrier instruction or an early exit "
            "that is not a step of the protocol")
    for name in protocol.loop:
        for text in re.findall(rf"\b{re.escape(name)} = ([^;]*);", plain):
            if _PER_THREAD.search(text):
                raise BarrierProtocolError(
                    f"{protocol.name}: the loop bound {name} = {text} depends on the "
                    "thread, so the roles may run different numbers of rounds")
    for name, text in helpers(wait_limit).items():
        if re.search(rf"\b{name}(<\d+>)?\(", body) and source.count(text) != 1:
            raise BarrierProtocolError(
                f"{protocol.name}: the source has another {name} than the check knows")


# }}}

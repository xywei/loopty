"""What loopy's kernel needs after its sums became loops, and before it is ordered.

:func:`prepared` is the last step of loopy's preprocessing for loopty's targets.
Neither part changes what a kernel computes. Each says something that loopy needs and
that only the finished list of instructions shows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import islpy as isl

__all__ = ["prepared"]


def prepared(kernel: Any) -> Any:
    """``kernel`` with its loops nested and its unordered statements marked."""
    return _parts_of_unordered(_nested(kernel))


def _parts_of_unordered(kernel: Any) -> Any:
    """``kernel`` with two statements that need no order needing none in their parts.

    loopty found that no instance of the two depends on one of the other, as for the
    two branches of an ``if``, and says so on both. loopy copies that to each
    instruction it makes of a sum in one of them, and not to the other statement,
    which its check of the order asks for.
    """
    said = {insn.id: set(insn.no_sync_with) for insn in kernel.instructions}
    if not any(said.values()):
        return kernel
    needed_by: dict[str, set[str]] = {}
    for insn in kernel.instructions:
        for other in insn.depends_on:
            needed_by.setdefault(other, set()).add(insn.id)

    def part_of_one(part: str, other: str, scope: str) -> bool:
        """Whether a statement ``part`` is computed for is unordered with ``other``."""
        seen, left = {part}, [part]
        while left:
            for user in needed_by.get(left.pop(), set()) - seen:
                if (user, scope) in said[other] and (other, scope) in said[user]:
                    return True
                seen.add(user)
                left.append(user)
        return False

    more: dict[str, set[tuple[str, str]]] = {}
    for part, pairs in said.items():
        for other, scope in pairs:
            if (
                other in said
                and (part, scope) not in said[other]
                and part_of_one(part, other, scope)
            ):
                more.setdefault(other, set()).add((part, scope))
    if not more:
        return kernel
    return kernel.copy(instructions=[
        insn.copy(no_sync_with=insn.no_sync_with | frozenset(more[insn.id]))
        if insn.id in more else insn
        for insn in kernel.instructions
    ])


def _nested(kernel: Any) -> Any:
    """``kernel`` with two loops that run together one inside the other for loopy.

    In ``for i: for j in Fin[n]: y[j] = reduce_sum(b[k] for k in Fin[i])`` the sum over
    ``k`` runs inside the loop over ``j``. Its domain names only ``i``. Where the
    domain of ``j`` names ``i`` too, loopy sees two loops inside ``i`` of which
    neither is inside the other, and refuses a statement that is in both. So the
    domain of ``k`` is given ``j`` as a parameter, which no constraint of it uses.
    """
    from loopty.backends.lower import _nest_domains
    from loopty.verify.named import domains_of, with_domains

    together = {frozenset(insn.within_inames) for insn in kernel.instructions}
    domains = domains_of(kernel)
    changed = False
    for _ in range(len(domains) ** 2):
        pair = _apart(domains, sorted(together, key=sorted), kernel.loop_priority)
        if pair is None:
            break
        inner, outer = pair
        position = domains[inner].dim(isl.dim_type.param)
        domains[inner] = domains[inner].add_dims(isl.dim_type.param, 1).set_dim_name(
            isl.dim_type.param, position, _loops(domains[outer])[0]
        )
        domains = _nest_domains(domains)
        changed = True
    return with_domains(kernel, domains) if changed else kernel


def _loops(domain: isl.Set) -> list[str]:
    return domain.get_var_names(isl.dim_type.set)


def _apart(
    domains: Sequence[isl.Set],
    together: Sequence[frozenset[str]],
    priority: Any,
) -> tuple[int, int] | None:
    """Two domains that loopy would not nest, the one to put inside first."""
    # loopy's rule: a domain is inside the last one before it that it names a loop of
    paths: list[tuple[int, ...]] = []
    for k, domain in enumerate(domains):
        named = set(domain.get_var_names(isl.dim_type.param))
        above = next(
            (i for i in range(k - 1, -1, -1) if named & set(_loops(domains[i]))), None
        )
        paths.append((k,) if above is None else (*paths[above], k))

    def users(k: int) -> set[int]:
        loops = set(_loops(domains[k]))
        return {n for n, names in enumerate(together) if names & loops}

    def asked_around(outer: int, inner: int) -> bool:
        """Whether a loop order of the schedule has ``outer`` around ``inner``."""
        return any(
            a in names and b in names and names.index(a) < names.index(b)
            for names in priority
            for a in _loops(domains[outer])
            for b in _loops(domains[inner])
        )

    for names in together:
        used = [k for k in range(len(domains)) if names & set(_loops(domains[k]))]
        for n, first in enumerate(used):
            for second in used[n + 1 :]:
                one, two = paths[first], paths[second]
                shared = sum(a == b for a, b in zip(one, two, strict=False))
                if shared == 0 or shared == min(len(one), len(two)):
                    continue
                # Every statement in the loop inside has to be in the loop around it.
                fits = [
                    (inner, outer)
                    for inner, outer in ((two[shared], first), (one[shared], second))
                    if users(inner) <= users(outer) and not asked_around(inner, outer)
                ]
                if fits:
                    return fits[0]
    return None

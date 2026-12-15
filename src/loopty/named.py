"""Where loopty's isl objects meet loopy's, on either of the two loopies.

One release of loopty runs on two loopies:

* loopy 2025.2, the release on PyPI, which keeps a kernel's domains and
  assumptions as islpy objects and takes islpy objects at its interface;
* loopy's main branch, which keeps them, and takes and gives every isl object
  of its interface, as namedisl objects (loopy #1023): an isl object paired
  with the names of its dimensions, which namedisl's operations align by name.
  A raw islpy object passed to ``lp.assume`` is deprecated there, and most of
  loopy's helpers (``set_to_cond_expr``, ``pw_aff_to_expr``,
  ``aff_from_expr``, ``condition_to_set``) take only namedisl's.

:data:`NAMEDISL` says which one this is. It is decided once, when this module
is imported: loopy's version (2026.1 or later) and whether namedisl imports,
with a tiny kernel's domain asked for its type when the two disagree. namedisl
is imported only when :data:`NAMEDISL` holds.

loopty stays on islpy. Its analysis, :mod:`loopty.flow`, :mod:`loopty.typing`,
:mod:`loopty.hypotheses`, :mod:`loopty.oracle` and :mod:`loopty.domain`, builds
isl objects from text, reasons by position where it means to (the padded
instance space and the statement index in it), and wants a mismatch of
dimensions to fail rather than to broadcast, which is what aligning by name
does. Its objects already keep namedisl's invariants (:mod:`loopty.names`), so
each one converts to namedisl without loss, and back.

This module is the one place the two meet, and the one place that asks which
loopy this is, so that loopty's own modules never import namedisl:

* :func:`to_named` and :func:`to_named_set` give loopy an isl object loopty
  built: a domain, the kernel's assumptions, a set loopy writes as a
  condition;
* :func:`as_isl` and :func:`as_isl_set` take back an object loopy keeps or
  computes, a domain or a loop's bounds, as islpy;
* :func:`domains_of` reads a kernel's domains, and :func:`with_domains` gives
  it new ones, in loopy's order;
* :func:`guarded_domain` is the domain loopy's bounds check reads a statement's
  accesses over: its loops, the kernel's assumptions and its guards;
  :func:`param_names`, :func:`with_params`, :func:`universe_like` and
  :func:`condition_to_set` build one on loopy's side, in loopy's own kind of
  set;
* :func:`aff_from_expr` is loopy's reader of an affine expression, asked over
  an islpy space (:func:`reads_over`); :func:`slab` is ``0 <= cell <
  extent`` on one axis of a space, with the extent read by that reader.

On loopy 2025.2 each of these gives its argument back as it is, or asks
loopy 2025.2 what loopty asked it before there were two loopies. On loopy
main a namedisl object handed to :func:`to_named`, and an islpy object
handed to :func:`as_isl`, come back as they are, so a caller need not know
which side an object it was given is on.

:func:`pair_problem` names a pair of loopy and islpy loopty cannot run on,
loopy 2025.2 with islpy 2026.2 or later, and importing this module refuses
one in those words (:class:`UnsupportedPair`), before loopy can fail on it
from inside. :func:`describe` is the line ``loopty --version`` prints.

The loopy 2025.2 side goes when a loopy release whose domains are namedisl
sets is on PyPI: loopty's floor moves to it, :data:`NAMEDISL` is then always
true, and the identities here go with it. docs/loopy-main.md has the long
form, with the ten ways the two loopies differ.
"""

from __future__ import annotations

import functools
import importlib.util
import re
import warnings
from collections.abc import Iterable, Sequence
from importlib import metadata
from typing import Any

import islpy as isl

__all__ = [
    "NAMEDISL",
    "UnsupportedPair",
    "aff_from_expr",
    "as_isl",
    "as_isl_set",
    "condition_to_set",
    "describe",
    "domains_of",
    "guarded_domain",
    "is_named",
    "pair_problem",
    "param_names",
    "reads_over",
    "slab",
    "to_named",
    "to_named_set",
    "universe_like",
    "with_domains",
    "with_params",
]


# {{{ which loopy this is


class UnsupportedPair(ImportError):
    """The installed loopy and islpy are a pair loopty cannot run on.

    Raised when this module is imported, with what to install instead
    (:func:`pair_problem`).
    """


#: The first loopy whose domains are namedisl sets: the version loopy's main
#: branch carries. No release of loopy carries namedisl yet.
FIRST_NAMED_LOOPY = (2026, 1)

#: The first islpy without the method loopy 2025.2 calls during code
#: generation, ``Aff.is_equal`` (docs/loopy-notes.md, note 4).
FIRST_ISLPY_WITHOUT_IS_EQUAL = (2026, 2)


def _release(text: str | None) -> tuple[int, ...] | None:
    """The numbers a version starts with, ``(2026, 2, 2)`` of ``2026.2.2``."""
    if text is None:
        return None
    match = re.match(r"\d+(\.\d+)*", text.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(0).split("."))


def _installed(name: str) -> str | None:
    """The installed version of the distribution ``name``, or ``None``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def pair_problem(loopy_version: str | None, islpy_version: str | None) -> str | None:
    """What is wrong with running loopty on this loopy and islpy, or ``None``.

    loopy 2025.2 calls a method islpy 2026.2 removed, so the pair fails from
    inside loopy during code generation; loopy's main branch runs on either
    islpy. A version that cannot be read is not judged.
    """
    loopy = _release(loopy_version)
    islpy = _release(islpy_version)
    if loopy is None or islpy is None:
        return None
    if loopy >= FIRST_NAMED_LOOPY or islpy < FIRST_ISLPY_WITHOUT_IS_EQUAL:
        return None
    return (
        f"loopy {loopy_version} needs islpy below 2026.2, which removed a method "
        f"it calls; this environment has islpy {islpy_version}. "
        "Install islpy<2026.2 (pip install 'islpy<2026.2'), "
        "or loopy from its main branch."
    )


def _probe() -> bool:
    """Whether a tiny kernel loopy makes keeps its domain as a namedisl set."""
    import loopy as lp
    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        knl = lp.make_kernel(
            "{ [i] : 0 <= i < 1 }",
            "out[i] = 0",
            [lp.GlobalArg("out", np.int32, shape=(1,))],
            target=lp.CTarget(),
            lang_version=(2018, 2),
        )
    (domain,) = knl.default_entrypoint.domains
    return type(domain).__module__.split(".")[0] == "namedisl"


@functools.cache
def probe() -> bool:
    """:func:`_probe`, asked once: whether loopy's domains are namedisl sets."""
    return _probe()


def _decide() -> bool:
    """Whether loopy's domains are namedisl sets (:data:`NAMEDISL`).

    loopy's version says so when it is 2026.1 or later and namedisl imports,
    and says not when it is older and namedisl does not. When the two
    disagree, or loopy's version cannot be read, a tiny kernel's domain is
    asked for its type (:func:`probe`).
    """
    release = _release(_installed("loopy"))
    by_version = None if release is None else release >= FIRST_NAMED_LOOPY
    by_module = importlib.util.find_spec("namedisl") is not None
    if by_version is not None and by_version == by_module:
        return by_version
    return probe()


_PROBLEM = pair_problem(_installed("loopy"), _installed("islpy"))
if _PROBLEM is not None:
    raise UnsupportedPair(_PROBLEM)

#: Whether the installed loopy keeps a kernel's domains as namedisl sets, as
#: loopy's main branch does; false on loopy 2025.2. Decided once, here.
NAMEDISL: bool = _decide()

if NAMEDISL:
    import namedisl as nisl

    #: Every namedisl type loopy's interface takes or gives.
    _NAMED: tuple[type, ...] = (
        nisl.Aff,
        nisl.BasicMap,
        nisl.BasicSet,
        nisl.Constraint,
        nisl.Map,
        nisl.MultiAff,
        nisl.PwAff,
        nisl.PwMultiAff,
        nisl.PwQPolynomial,
        nisl.QPolynomial,
        nisl.Set,
    )
else:
    _NAMED = ()


def describe() -> str:
    """The loopy loopty runs on, in words: ``loopy 2025.2 (islpy domains)``."""
    kind = "namedisl" if NAMEDISL else "islpy"
    version = _installed("loopy") or "of an unknown version"
    return f"loopy {version} ({kind} domains)"


# }}}


# {{{ crossing


def is_named(obj: Any) -> bool:
    """Whether ``obj`` is a namedisl object, which loopy main keeps and takes."""
    return isinstance(obj, _NAMED)


def to_named(obj: Any) -> Any:
    """``obj``, an isl object loopty built, as loopy takes it.

    On loopy main, the namedisl object over it: its dimensions keep their
    order and their names, and namedisl refuses an object with an unnamed
    dimension or two of one name, which loopty's objects never have
    (:func:`loopty.names.check_names`). A namedisl object comes back as it
    is. On loopy 2025.2, ``obj`` itself.
    """
    if not NAMEDISL or is_named(obj):
        return obj
    return nisl.to_named(obj)


def to_named_set(obj: Any) -> Any:
    """:func:`to_named`, as what loopy wants a domain and assumptions to be.

    loopy main keeps every domain as a ``namedisl.Set``, and refuses a basic
    set for the assumptions of a kernel it makes. On loopy 2025.2, ``obj``
    itself.
    """
    if not NAMEDISL:
        return obj
    named = to_named(obj)
    if isinstance(named, nisl.BasicSet):
        return named.as_set()
    return named


def as_isl(obj: Any) -> Any:
    """The islpy object under ``obj``, an object loopy keeps or computes.

    On loopy main its dimensions carry their names, in the order namedisl
    keeps them in. An islpy object, or anything that is no namedisl object
    (an ``int`` bound, say), comes back as it is, as everything does on loopy
    2025.2.
    """
    if is_named(obj):
        return obj.as_isl()
    return obj


def as_isl_set(obj: Any) -> Any:
    """:func:`as_isl`, as an ``isl.Set``: loopy 2025.2 keeps a basic set."""
    out = as_isl(obj)
    if isinstance(out, isl.BasicSet):
        return out.to_set()
    return out


def domains_of(entry: Any) -> list[Any]:
    """The domains of a loopy kernel (not a translation unit), as islpy.

    In loopy's order, which is the one loopy reads their nesting from: sets on
    loopy main, the basic sets loopy 2025.2 keeps.
    """
    return [as_isl(domain) for domain in entry.domains]


def with_domains(entry: Any, new: Iterable[Any], **changes: Any) -> Any:
    """``entry`` over the domains ``new``, isl or namedisl, and ``changes``.

    ``entry.copy(domains=..., **changes)``, with each domain made what loopy
    keeps (:func:`to_named_set`).
    """
    return entry.copy(domains=[to_named_set(domain) for domain in new], **changes)


def guarded_domain(entry: Any, inames: Iterable[str], predicates: Sequence[Any]) -> Any:
    """The points of the loops ``inames`` where every one of ``predicates`` holds.

    Within the kernel's assumptions: the domain loopy's bounds check reads a
    statement's accesses over, as loopy's own kind of set, which is what
    ``loopy.symbolic.get_access_map`` takes. ``None`` when a predicate is one
    isl cannot read, an array's value, say. loopy main aligns the
    assumptions by name and reads a predicate over the domain's names; loopy
    2025.2 reads it over the domain's space.
    """
    domain = entry.get_inames_domain(frozenset(inames))
    if NAMEDISL:
        domain = domain & entry.assumptions
    else:
        domain = domain.to_set().intersect_params(entry.assumptions.to_set())
    for predicate in predicates:
        condition = condition_to_set(domain, predicate)
        if condition is None:
            return None
        domain = domain & condition
    return domain


def param_names(domain: Any) -> set[str]:
    """The names of the parameters of ``domain``, a set loopy keeps."""
    if NAMEDISL:
        return set(domain.space.param_names)
    return set(domain.get_var_names(isl.dim_type.param))


def with_params(domain: Any, names: Sequence[str]) -> Any:
    """``domain``, a set loopy keeps, with the parameters ``names`` after its own."""
    if NAMEDISL:
        return domain.add_dims(nisl.DimType.param, list(names))
    for name in names:
        position = domain.dim(isl.dim_type.param)
        domain = domain.add_dims(isl.dim_type.param, 1)
        domain = domain.set_dim_name(isl.dim_type.param, position, name)
    return domain


def universe_like(domain: Any) -> Any:
    """Every point of the space of ``domain``, a set loopy keeps, as a set."""
    if NAMEDISL:
        return domain.universe_like_me()
    return isl.Set.universe(domain.space)


def condition_to_set(domain: Any, expr: Any) -> Any:
    """loopy's reading of the condition ``expr`` over the names of ``domain``.

    A set of loopy's own kind over the space of ``domain``, a set loopy
    keeps, or ``None`` when ``expr`` names what that space does not have (an
    array's value, a real scalar) or isl cannot read it. loopy 2025.2 reads a
    condition over a space, loopy main over each name's affine expression.
    """
    from loopy import symbolic

    if NAMEDISL:
        return symbolic.condition_to_set(domain.var_pw_affs, expr)
    return symbolic.condition_to_set(domain.space, expr)


# }}}


# {{{ loopy's reader


def reads_over(space: isl.Space) -> Any:
    """What loopy's reader reads an expression over, for the names of ``space``.

    ``space`` itself on loopy 2025.2; on loopy main, a mapping from each name
    to its affine expression, namedisl's.
    """
    if not NAMEDISL:
        return space
    return to_named(isl.Set.universe(space)).var_affs


def aff_from_expr(space: isl.Space, expr: Any, *, guarded: bool = False) -> isl.Aff:
    """loopy's reading of ``expr`` as one affine expression over ``space``.

    loopy 2025.2 reads an expression over a space; loopy main reads it over a
    mapping from each name to its affine expression, and this asks it over
    the names of ``space``, in its order, and gives the expression back as
    islpy. ``guarded`` asks loopy's guarded reader, which raises only
    ``ExpressionToAffineConversionError``; otherwise raises what loopy's
    ``aff_from_expr`` raises.
    """
    from loopy import symbolic

    reader = symbolic.guarded_aff_from_expr if guarded else symbolic.aff_from_expr
    return as_isl(reader(reads_over(space), expr))


def slab(space: isl.Space, axis: int, extent: Any) -> Any:
    """The cells of ``space`` from 0 to below ``extent`` on its ``axis``-th axis.

    loopy 2025.2's ``make_slab``, which loopy main no longer has: ``extent``
    is a shape's axis, read by loopy's reader over ``space``
    (:func:`aff_from_expr`), which declines one that is not affine,
    ``n * m``, as loopy's bounds check does.
    """
    if not NAMEDISL:
        from loopy.isl_helpers import make_slab

        return make_slab(space, (isl.dim_type.in_, axis), 0, extent)
    local = isl.LocalSpace.from_space(space)
    cell = isl.Aff.var_on_domain(local, isl.dim_type.set, axis)
    zero = isl.Aff.zero_on_domain(local)
    return cell.ge_set(zero) & cell.lt_set(aff_from_expr(space, extent))


# }}}

# vim: foldmethod=marker

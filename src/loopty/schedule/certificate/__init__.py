"""A schedule as a statement about every size, which Lean checks.

A step of a schedule says where each new instance comes from
(:class:`~loopty.schedule.rewrites.Rewrite`). From that record alone,
:func:`written` makes a :class:`Certificate`: both programs in the syntax of
``verified/Program.lean``, the map from new to old instances and back, and for
each pair of statements that share an array the loops that keep its order. isl
finds the maps and the loops. ``verified/Certificate.lean`` turns all of it into
linear statements about integers with the sizes left open, and proves that they
are enough. Lean's ``omega`` has to prove each one, so a wrong proposal of isl is
refused, not believed.

:func:`certify` does this for a schedule, one step after another. A step no rule
covers is *not certified*, by name. ``docs/lean-meaning.md`` says what this rests
on: that the programs written here are the kernel and its schedule, and that the
generated code runs the schedule.
"""

from __future__ import annotations

from loopty.schedule.certificate.certify import (
    _MODULES as _MODULES,
)
from loopty.schedule.certificate.certify import (
    AXIOMS as AXIOMS,
)
from loopty.schedule.certificate.certify import (
    TRUSTED as TRUSTED,
)
from loopty.schedule.certificate.certify import (
    Certified,
    RoundingBound,
    Verdict,
    certify,
    check,
)
from loopty.schedule.certificate.certify import (
    _classify_sum_body as _classify_sum_body,
)
from loopty.schedule.certificate.certify import (
    _compiled as _compiled,
)
from loopty.schedule.certificate.certify import (
    _dtype_name as _dtype_name,
)
from loopty.schedule.certificate.certify import (
    _loose_flags as _loose_flags,
)
from loopty.schedule.certificate.certify import (
    _reduction_terms_text as _reduction_terms_text,
)
from loopty.schedule.certificate.certify import (
    _rounding_bounds_for as _rounding_bounds_for,
)
from loopty.schedule.certificate.certify import (
    _run as _run,
)
from loopty.schedule.certificate.certify import (
    _run_c_readback_for_schedule as _run_c_readback_for_schedule,
)
from loopty.schedule.certificate.certify import (
    _theorems as _theorems,
)
from loopty.schedule.certificate.reader import (
    _TOKEN as _TOKEN,
)
from loopty.schedule.certificate.reader import (
    _added_to as _added_to,
)
from loopty.schedule.certificate.reader import (
    _adds as _adds,
)
from loopty.schedule.certificate.reader import (
    _arrays as _arrays,
)
from loopty.schedule.certificate.reader import (
    _in_place as _in_place,
)
from loopty.schedule.certificate.reader import (
    _Node as _Node,
)
from loopty.schedule.certificate.reader import (
    _read as _read,
)
from loopty.schedule.certificate.reader import (
    _said as _said,
)
from loopty.schedule.certificate.reader import (
    _Site as _Site,
)
from loopty.schedule.certificate.reader import (
    _sites as _sites,
)
from loopty.schedule.certificate.reader import (
    _splits as _splits,
)
from loopty.schedule.certificate.reader import (
    _without as _without,
)
from loopty.schedule.certificate.steps import (
    _CELLS as _CELLS,
)
from loopty.schedule.certificate.steps import (
    _CHOICE as _CHOICE,
)
from loopty.schedule.certificate.steps import (
    _CUDA as _CUDA,
)
from loopty.schedule.certificate.steps import (
    _LOOP_STEPS as _LOOP_STEPS,
)
from loopty.schedule.certificate.steps import (
    _OTHER as _OTHER,
)
from loopty.schedule.certificate.steps import (
    _PARTS as _PARTS,
)
from loopty.schedule.certificate.steps import (
    _SPELLING_STEPS as _SPELLING_STEPS,
)
from loopty.schedule.certificate.steps import (
    _STORAGE_STEPS as _STORAGE_STEPS,
)
from loopty.schedule.certificate.steps import (
    NO_RULE as NO_RULE,
)
from loopty.schedule.certificate.steps import (
    RULES as RULES,
)
from loopty.schedule.certificate.steps import (
    SHORTHAND as SHORTHAND,
)
from loopty.schedule.certificate.steps import (
    _loop_steps as _loop_steps,
)
from loopty.schedule.certificate.steps import (
    _loop_text as _loop_text,
)
from loopty.schedule.certificate.steps import (
    _loops_moved as _loops_moved,
)
from loopty.schedule.certificate.steps import (
    _named as _named,
)
from loopty.schedule.certificate.steps import (
    _own_map as _own_map,
)
from loopty.schedule.certificate.types import (
    Certificate,
    Image,
    Move,
    NoRule,
    Place,
    Reason,
    Seen,
)
from loopty.schedule.certificate.types import (
    _lines as _lines,
)
from loopty.schedule.certificate.writer import (
    _ALWAYS as _ALWAYS,
)
from loopty.schedule.certificate.writer import (
    _all as _all,
)
from loopty.schedule.certificate.writer import (
    _any as _any,
)
from loopty.schedule.certificate.writer import (
    _assigns as _assigns,
)
from loopty.schedule.certificate.writer import (
    _binders as _binders,
)
from loopty.schedule.certificate.writer import (
    _chooses as _chooses,
)
from loopty.schedule.certificate.writer import (
    _conjuncts as _conjuncts,
)
from loopty.schedule.certificate.writer import (
    _earlier as _earlier,
)
from loopty.schedule.certificate.writer import (
    _move as _move,
)
from loopty.schedule.certificate.writer import (
    _name as _name,
)
from loopty.schedule.certificate.writer import (
    _pieces as _pieces,
)
from loopty.schedule.certificate.writer import (
    _put as _put,
)
from loopty.schedule.certificate.writer import (
    _text as _text,
)
from loopty.schedule.certificate.writer import (
    _Unordered as _Unordered,
)
from loopty.schedule.certificate.writer import (
    _uses_below as _uses_below,
)
from loopty.schedule.certificate.writer import (
    _Writer as _Writer,
)
from loopty.schedule.certificate.writer import (
    written,
)

__all__ = [
    "Certificate",
    "Certified",
    "Image",
    "Move",
    "NoRule",
    "Place",
    "Reason",
    "RoundingBound",
    "Seen",
    "Verdict",
    "certify",
    "check",
    "written",
]

"""The one way to make a kernel from another kernel, and what it has to say.

A transform builds the new term and says how it follows from the old one, in a
:class:`Rewrite`: where each new statement comes from, by which law its
expression may differ, and what became of each array. :func:`rewritten` checks
the record against both terms before anything is made from the new one:

1. every instance of the old kernel runs once, or its removal is justified;
2. two instances that share a cell run in the order the old ones did;
3. a read sees the write it saw before, also where its array was contracted;
4. the new term is well formed and none of its facts is refuted.

A kernel that computes something else, a gradient or a translation operator, is
:func:`derived`: only 4 can be checked, and it says what it is derived from.

What is recorded is data: the maps are affine expressions in the new loops and
the sizes, so a certificate can be written from the record alone.
"""

from __future__ import annotations

from loopty.schedule.rewrites.check import _Check as _Check
from loopty.schedule.rewrites.constructors import (
    _checked as _checked,
)
from loopty.schedule.rewrites.constructors import (
    _ensure_loopy_base as _ensure_loopy_base,
)
from loopty.schedule.rewrites.constructors import (
    _stamped as _stamped,
)
from loopty.schedule.rewrites.constructors import (
    derived,
    kernel_of,
    made_kernel,
    rescheduled,
    rewritten,
    scheduled,
)
from loopty.schedule.rewrites.helpers import (
    _another_dtype as _another_dtype,
)
from loopty.schedule.rewrites.helpers import (
    _array_of as _array_of,
)
from loopty.schedule.rewrites.helpers import (
    _both_nan as _both_nan,
)
from loopty.schedule.rewrites.helpers import (
    _covers as _covers,
)
from loopty.schedule.rewrites.helpers import (
    _dims as _dims,
)
from loopty.schedule.rewrites.helpers import (
    _equal_index as _equal_index,
)
from loopty.schedule.rewrites.helpers import (
    _extracted as _extracted,
)
from loopty.schedule.rewrites.helpers import (
    _indices_of as _indices_of,
)
from loopty.schedule.rewrites.helpers import (
    _integral as _integral,
)
from loopty.schedule.rewrites.helpers import (
    _is_index as _is_index,
)
from loopty.schedule.rewrites.helpers import (
    _params as _params,
)
from loopty.schedule.rewrites.helpers import (
    _parts as _parts,
)
from loopty.schedule.rewrites.helpers import (
    _same_field as _same_field,
)
from loopty.schedule.rewrites.helpers import (
    _same_number as _same_number,
)
from loopty.schedule.rewrites.helpers import (
    _same_subscript as _same_subscript,
)
from loopty.schedule.rewrites.helpers import (
    _same_type as _same_type,
)
from loopty.schedule.rewrites.helpers import (
    _substituted as _substituted,
)
from loopty.schedule.rewrites.helpers import (
    _text as _text,
)
from loopty.schedule.rewrites.helpers import (
    _with_loops as _with_loops,
)
from loopty.schedule.rewrites.types import (
    _ANOTHER as _ANOTHER,
)
from loopty.schedule.rewrites.types import (
    _LANE as _LANE,
)
from loopty.schedule.rewrites.types import (
    INTEGER,
    SAME,
    Added,
    Evidence,
    Law,
    Origin,
    Refuted,
    Rewrite,
    bounded,
    decided,
    evidence_of,
    kept,
    reassociated,
    replaced,
)
from loopty.schedule.rewrites.types import (
    _loops_map as _loops_map,
)
from loopty.schedule.rewrites.types import (
    _loops_of as _loops_of,
)
from loopty.schedule.rewrites.types import (
    _refuse as _refuse,
)
from loopty.schedule.rewrites.types import (
    _restated as _restated,
)
from loopty.schedule.rewrites.types import (
    _unchanged as _unchanged,
)
from loopty.schedule.rewrites.types import (
    _undisputed as _undisputed,
)

__all__ = [
    "INTEGER",
    "SAME",
    "Added",
    "Evidence",
    "Law",
    "Origin",
    "Refuted",
    "Rewrite",
    "bounded",
    "decided",
    "derived",
    "evidence_of",
    "kept",
    "kernel_of",
    "made_kernel",
    "reassociated",
    "replaced",
    "rescheduled",
    "rewritten",
    "scheduled",
]

"""Precompute and recompute: a part of a statement's value stored in a table, or not."""

from __future__ import annotations

from .facts import (
    BITS,
    KIND,
    PrecomputeRows,
    RecomputeRows,
)
from .facts import (
    _compiled as _compiled,
)
from .facts import (
    _equality_words as _equality_words,
)
from .facts import (
    _fill_problems as _fill_problems,
)
from .facts import (
    _lean_term as _lean_term,
)
from .facts import (
    _stored_word as _stored_word,
)
from .facts import (
    _subscript_nodes as _subscript_nodes,
)
from .facts import (
    _ulps as _ulps,
)
from .facts import (
    bits_fact as bits_fact,
)
from .facts import (
    table_facts as table_facts,
)
from .rewrite import (
    _inlined as _inlined,
)
from .rewrite import (
    _part_dtype as _part_dtype,
)
from .rewrite import (
    _table_read as _table_read,
)
from .rewrite import (
    count_parts,
    fresh_names,
    inline_term,
    precompute_term,
    same,
    structural_check,
)
from .rewrite import (
    same_statements as same_statements,
)
from .rewrite import (
    statement_of as statement_of,
)
from .selection import (
    _SHOWN as _SHOWN,
)
from .selection import (
    Axis,
    IllegalPrecompute,
    Part,
    Precomputed,
    Table,
)
from .selection import (
    _cell as _cell,
)
from .selection import (
    _computes as _computes,
)
from .selection import (
    _filled as _filled,
)
from .selection import (
    _Group as _Group,
)
from .selection import (
    _holds_a_sum as _holds_a_sum,
)
from .selection import (
    _index_tuple as _index_tuple,
)
from .selection import (
    _is_difference as _is_difference,
)
from .selection import (
    _key as _key,
)
from .selection import (
    _over_words as _over_words,
)
from .selection import (
    _Reads as _Reads,
)
from .selection import (
    _Selection as _Selection,
)
from .selection import (
    _short as _short,
)
from .selection import (
    _shown as _shown,
)
from .selection import (
    _sum_class as _sum_class,
)
from .selection import (
    axes_of as axes_of,
)

__all__ = [
    "BITS",
    "KIND",
    "Axis",
    "IllegalPrecompute",
    "Part",
    "Precomputed",
    "PrecomputeRows",
    "RecomputeRows",
    "Table",
    "count_parts",
    "fresh_names",
    "inline_term",
    "precompute_term",
    "same",
    "structural_check",
]

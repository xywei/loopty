"""Typing rules: from a term to a list of facts."""

from __future__ import annotations

from .assemble import (
    _settled_where as _settled_where,
)
from .assemble import (
    build_facts as build_facts,
)
from .assemble import (
    decided_facts,
    facts_for,
    refuted_text,
)
from .assemble import (
    evaluation_bounds as evaluation_bounds,
)
from .assemble import (
    size_condition_facts as size_condition_facts,
)
from .bounds import (
    _cell_bounds as _cell_bounds,
)
from .bounds import (
    _conjuncts_of as _conjuncts_of,
)
from .bounds import (
    _distinct_places as _distinct_places,
)
from .bounds import (
    _early_reads as _early_reads,
)
from .bounds import (
    _exact_guard_places as _exact_guard_places,
)
from .bounds import (
    _fiber_access as _fiber_access,
)
from .bounds import (
    _filled as _filled,
)
from .bounds import (
    _gathered_over_unrolled as _gathered_over_unrolled,
)
from .bounds import (
    _guard_bounds_axis as _guard_bounds_axis,
)
from .bounds import (
    _guard_conjuncts as _guard_conjuncts,
)
from .bounds import (
    _holed as _holed,
)
from .bounds import (
    _justified_by_guard as _justified_by_guard,
)
from .bounds import (
    _layout_clause as _layout_clause,
)
from .bounds import (
    _layout_roles as _layout_roles,
)
from .bounds import (
    _masked_reads as _masked_reads,
)
from .bounds import (
    _mixed_axes as _mixed_axes,
)
from .bounds import (
    _mixed_fact as _mixed_fact,
)
from .bounds import (
    _offset_fact as _offset_fact,
)
from .bounds import (
    _progression as _progression,
)
from .bounds import (
    _where as _where,
)
from .bounds import (
    _where_it_runs as _where_it_runs,
)
from .bounds import (
    in_bounds_facts,
)
from .calls import (
    _argument_fact as _argument_fact,
)
from .calls import (
    _call_facts as _call_facts,
)
from .calls import (
    _call_text as _call_text,
)
from .calls import (
    _call_unnarrowed as _call_unnarrowed,
)
from .calls import (
    _distinct_fact as _distinct_fact,
)
from .calls import (
    _gather_fact as _gather_fact,
)
from .calls import (
    _reads_of as _reads_of,
)
from .calls import (
    call_facts,
)
from .common import (
    _INTRINSIC_INDEX_BOUNDS as _INTRINSIC_INDEX_BOUNDS,
)
from .common import (
    _access_text as _access_text,
)
from .common import (
    _align_both as _align_both,
)
from .common import (
    _by_type_rests_on as _by_type_rests_on,
)
from .common import (
    _element_sort_id as _element_sort_id,
)
from .common import (
    _element_sort_ids as _element_sort_ids,
)
from .common import (
    _fin_sort as _fin_sort,
)
from .common import (
    _in_cells as _in_cells,
)
from .common import (
    _index_type as _index_type,
)
from .common import (
    _integral as _integral,
)
from .common import (
    _is_widened as _is_widened,
)
from .common import (
    _justified_by_type as _justified_by_type,
)
from .common import (
    _listed as _listed,
)
from .common import (
    _names as _names,
)
from .common import (
    _sort_reason as _sort_reason,
)
from .common import (
    _typed_by as _typed_by,
)
from .common import (
    _unasked as _unasked,
)
from .common import (
    _unnarrowed as _unnarrowed,
)
from .common import (
    _within as _within,
)
from .common import (
    definedness_id as definedness_id,
)
from .common import (
    instance_labels,
    postcondition_id,
    render_instance,
    requirement_id,
    restatement_id,
)
from .contracts import (
    AfterCall,
    postcondition_facts,
    postcondition_statement,
    requirement_facts,
    scoped_in_bounds_facts,
)
from .contracts import (
    RestatedPostcondition as RestatedPostcondition,
)
from .contracts import (
    _definedness_fact as _definedness_fact,
)
from .contracts import (
    _program_definedness_statement as _program_definedness_statement,
)
from .contracts import (
    _rests_on as _rests_on,
)
from .contracts import (
    definedness_facts as definedness_facts,
)
from .disjoint import (
    _EXTREME_WORDS as _EXTREME_WORDS,
)
from .disjoint import (
    _declared_inside as _declared_inside,
)
from .disjoint import (
    _defined_text as _defined_text,
)
from .disjoint import (
    _leaves_a_read as _leaves_a_read,
)
from .disjoint import (
    _once_over_unrolled as _once_over_unrolled,
)
from .disjoint import (
    _overwrites_fact as _overwrites_fact,
)
from .disjoint import (
    _own_arrays as _own_arrays,
)
from .disjoint import (
    _private_arrays as _private_arrays,
)
from .disjoint import (
    _unwritten_read as _unwritten_read,
)
from .disjoint import (
    accumulating as accumulating,
)
from .disjoint import (
    kernel_definedness_facts,
    ordering_facts,
    reduction_facts,
    write_disjointness_facts,
)
from .disjoint import (
    nonempty_fact as nonempty_fact,
)
from .layouts import (
    _INDUCTION_RULE as _INDUCTION_RULE,
)
from .layouts import (
    _beyond_the_order as _beyond_the_order,
)
from .layouts import (
    _fixed_starts as _fixed_starts,
)
from .layouts import (
    _layout_by_induction as _layout_by_induction,
)
from .layouts import (
    _may_write_a_read as _may_write_a_read,
)
from .layouts import (
    _read_behind as _read_behind,
)
from .layouts import (
    _restates_start as _restates_start,
)
from .layouts import (
    _rewritten_layouts as _rewritten_layouts,
)
from .layouts import (
    _row_starts_question as _row_starts_question,
)
from .layouts import (
    _row_starts_rule as _row_starts_rule,
)
from .layouts import (
    layout_fact_ids,
    layout_facts,
)
from .sorts import (
    _published_stores as _published_stores,
)
from .sorts import (
    _settled_stores as _settled_stores,
)
from .sorts import (
    element_sort_facts,
)
from .sorts import (
    established_element_writes as established_element_writes,
)

__all__ = [
    "AfterCall",
    "call_facts",
    "decided_facts",
    "element_sort_facts",
    "facts_for",
    "in_bounds_facts",
    "instance_labels",
    "kernel_definedness_facts",
    "layout_fact_ids",
    "layout_facts",
    "ordering_facts",
    "postcondition_facts",
    "postcondition_id",
    "postcondition_statement",
    "reduction_facts",
    "refuted_text",
    "render_instance",
    "requirement_facts",
    "requirement_id",
    "restatement_id",
    "scoped_in_bounds_facts",
    "write_disjointness_facts",
]

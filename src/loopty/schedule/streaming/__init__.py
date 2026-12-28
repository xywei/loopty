"""Streaming, derived: a sum split into blocks, kept running, and offset."""

from __future__ import annotations

from loopty.schedule.streaming.derivation import (
    _MATCH_SUMS as _MATCH_SUMS,
)
from loopty.schedule.streaming.derivation import (
    CITED as CITED,
)
from loopty.schedule.streaming.derivation import (
    DECIDED as DECIDED,
)
from loopty.schedule.streaming.derivation import (
    KIND as KIND,
)
from loopty.schedule.streaming.derivation import (
    Derived as Derived,
)
from loopty.schedule.streaming.derivation import (
    DerivedRewrite as DerivedRewrite,
)
from loopty.schedule.streaming.derivation import (
    Step as Step,
)
from loopty.schedule.streaming.derivation import (
    U as U,
)
from loopty.schedule.streaming.derivation import (
    _args as _args,
)
from loopty.schedule.streaming.derivation import (
    _cell_text as _cell_text,
)
from loopty.schedule.streaming.derivation import (
    _conjuncts as _conjuncts,
)
from loopty.schedule.streaming.derivation import (
    _described_expr as _described_expr,
)
from loopty.schedule.streaming.derivation import (
    _described_set as _described_set,
)
from loopty.schedule.streaming.derivation import (
    _described_term as _described_term,
)
from loopty.schedule.streaming.derivation import (
    _guard_position as _guard_position,
)
from loopty.schedule.streaming.derivation import (
    _merged_starts as _merged_starts,
)
from loopty.schedule.streaming.derivation import (
    _offset_parts as _offset_parts,
)
from loopty.schedule.streaming.derivation import (
    _predicate as _predicate,
)
from loopty.schedule.streaming.derivation import (
    _premises as _premises,
)
from loopty.schedule.streaming.derivation import (
    _real_sorts as _real_sorts,
)
from loopty.schedule.streaming.derivation import (
    _renamed_arrays as _renamed_arrays,
)
from loopty.schedule.streaming.derivation import (
    _running_parts as _running_parts,
)
from loopty.schedule.streaming.derivation import (
    _split_parts as _split_parts,
)
from loopty.schedule.streaming.derivation import (
    _state_facts as _state_facts,
)
from loopty.schedule.streaming.derivation import (
    _store_equation as _store_equation,
)
from loopty.schedule.streaming.derivation import (
    _walk_claim as _walk_claim,
)
from loopty.schedule.streaming.derivation import (
    cited_fact as cited_fact,
)
from loopty.schedule.streaming.derivation import (
    cited_facts_for as cited_facts_for,
)
from loopty.schedule.streaming.helpers import (
    _NAME as _NAME,
)
from loopty.schedule.streaming.helpers import (
    AFTER_LAST as AFTER_LAST,
)
from loopty.schedule.streaming.helpers import (
    BEFORE_FIRST as BEFORE_FIRST,
)
from loopty.schedule.streaming.helpers import (
    EACH_BLOCK as EACH_BLOCK,
)
from loopty.schedule.streaming.helpers import (
    FIRST_BLOCK as FIRST_BLOCK,
)
from loopty.schedule.streaming.helpers import (
    Blocks as Blocks,
)
from loopty.schedule.streaming.helpers import (
    IllegalStreaming as IllegalStreaming,
)
from loopty.schedule.streaming.helpers import (
    RunningMax as RunningMax,
)
from loopty.schedule.streaming.helpers import (
    SplitReduce as SplitReduce,
)
from loopty.schedule.streaming.helpers import (
    State as State,
)
from loopty.schedule.streaming.helpers import (
    Walk as Walk,
)
from loopty.schedule.streaming.helpers import (
    _addends as _addends,
)
from loopty.schedule.streaming.helpers import (
    _block_axis_extent as _block_axis_extent,
)
from loopty.schedule.streaming.helpers import (
    _block_extent as _block_extent,
)
from loopty.schedule.streaming.helpers import (
    _condition_at as _condition_at,
)
from loopty.schedule.streaming.helpers import (
    _constrained as _constrained,
)
from loopty.schedule.streaming.helpers import (
    _constraints_text as _constraints_text,
)
from loopty.schedule.streaming.helpers import (
    _dense_arr as _dense_arr,
)
from loopty.schedule.streaming.helpers import (
    _depends as _depends,
)
from loopty.schedule.streaming.helpers import (
    _describe_if_statable_expr as _describe_if_statable_expr,
)
from loopty.schedule.streaming.helpers import (
    _describe_if_statable_set as _describe_if_statable_set,
)
from loopty.schedule.streaming.helpers import (
    _describe_if_statable_term as _describe_if_statable_term,
)
from loopty.schedule.streaming.helpers import (
    _dims as _dims,
)
from loopty.schedule.streaming.helpers import (
    _exp as _exp,
)
from loopty.schedule.streaming.helpers import (
    _extent_of as _extent_of,
)
from loopty.schedule.streaming.helpers import (
    _factors as _factors,
)
from loopty.schedule.streaming.helpers import (
    _free as _free,
)
from loopty.schedule.streaming.helpers import (
    _fresh as _fresh,
)
from loopty.schedule.streaming.helpers import (
    _is_exp as _is_exp,
)
from loopty.schedule.streaming.helpers import (
    _is_number as _is_number,
)
from loopty.schedule.streaming.helpers import (
    _joined_spelled as _joined_spelled,
)
from loopty.schedule.streaming.helpers import (
    _meet as _meet,
)
from loopty.schedule.streaming.helpers import (
    _minus as _minus,
)
from loopty.schedule.streaming.helpers import (
    _order_of as _order_of,
)
from loopty.schedule.streaming.helpers import (
    _over as _over,
)
from loopty.schedule.streaming.helpers import (
    _params as _params,
)
from loopty.schedule.streaming.helpers import (
    _pieces as _pieces,
)
from loopty.schedule.streaming.helpers import (
    _pinned as _pinned,
)
from loopty.schedule.streaming.helpers import (
    _product as _product,
)
from loopty.schedule.streaming.helpers import (
    _reads as _reads,
)
from loopty.schedule.streaming.helpers import (
    _rename_set_dims as _rename_set_dims,
)
from loopty.schedule.streaming.helpers import (
    _renamed_words as _renamed_words,
)
from loopty.schedule.streaming.helpers import (
    _replaced as _replaced,
)
from loopty.schedule.streaming.helpers import (
    _replanted as _replanted,
)
from loopty.schedule.streaming.helpers import (
    _resolve_dtype as _resolve_dtype,
)
from loopty.schedule.streaming.helpers import (
    _same as _same,
)
from loopty.schedule.streaming.helpers import (
    _shifted as _shifted,
)
from loopty.schedule.streaming.helpers import (
    _shown as _shown,
)
from loopty.schedule.streaming.helpers import (
    _spelled_of as _spelled_of,
)
from loopty.schedule.streaming.helpers import (
    _sub as _sub,
)
from loopty.schedule.streaming.helpers import (
    _sum_spelled as _sum_spelled,
)
from loopty.schedule.streaming.helpers import (
    _taken as _taken,
)
from loopty.schedule.streaming.helpers import (
    _the_statement as _the_statement,
)
from loopty.schedule.streaming.helpers import (
    _to_param as _to_param,
)
from loopty.schedule.streaming.helpers import (
    _top_reductions as _top_reductions,
)
from loopty.schedule.streaming.helpers import (
    _touched as _touched,
)
from loopty.schedule.streaming.helpers import (
    _union_hull as _union_hull,
)
from loopty.schedule.streaming.helpers import (
    _walked as _walked,
)
from loopty.schedule.streaming.helpers import (
    running_max as running_max,
)
from loopty.schedule.streaming.helpers import (
    split_sums as split_sums,
)
from loopty.schedule.streaming.offset import (
    offset_term as offset_term,
)
from loopty.schedule.streaming.running import (
    _degree as _degree,
)
from loopty.schedule.streaming.running import (
    _exponent as _exponent,
)
from loopty.schedule.streaming.running import (
    _in_walk as _in_walk,
)
from loopty.schedule.streaming.running import (
    _is_log as _is_log,
)
from loopty.schedule.streaming.running import (
    _logged as _logged,
)
from loopty.schedule.streaming.running import (
    _refuse_gaps as _refuse_gaps,
)
from loopty.schedule.streaming.running import (
    first_cells_refuting as first_cells_refuting,
)
from loopty.schedule.streaming.running import (
    output_instances as output_instances,
)
from loopty.schedule.streaming.running import (
    running_term as running_term,
)
from loopty.schedule.streaming.split_reduce import (
    _expr_text as _expr_text,
)
from loopty.schedule.streaming.split_reduce import (
    _hull as _hull,
)
from loopty.schedule.streaming.split_reduce import (
    _reduction_text as _reduction_text,
)
from loopty.schedule.streaming.split_reduce import (
    _resolve_split_keep as _resolve_split_keep,
)
from loopty.schedule.streaming.split_reduce import (
    _slice_domain as _slice_domain,
)
from loopty.schedule.streaming.split_reduce import (
    _sub_t_to_pq as _sub_t_to_pq,
)
from loopty.schedule.streaming.split_reduce import (
    listing as listing,
)
from loopty.schedule.streaming.split_reduce import (
    split_reduce_term as split_reduce_term,
)

__all__ = [
    "Derived",
    "IllegalStreaming",
    "RunningMax",
    "SplitReduce",
    "Walk",
    "cited_fact",
    "cited_facts_for",
    "listing",
    "offset_term",
    "running_max",
    "running_term",
    "split_reduce_term",
    "split_sums",
]

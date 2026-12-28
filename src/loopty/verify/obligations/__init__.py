"""loopty's facts stated for Lean: isl decides, Lean checks."""

from __future__ import annotations

from .access import (
    _reaching as _reaching,
)
from .access import (
    argument_obligation,
    disjoint_writes_obligation,
    distinct_arguments_obligation,
    element_sort_obligation,
    in_bounds_obligation,
    lexicographically_before,
    mixed_in_bounds_obligation,
    offset_in_bounds_obligation,
)
from .casts import (
    _access_at as _access_at,
)
from .casts import (
    _bijective_parts as _bijective_parts,
)
from .casts import (
    _carried_point as _carried_point,
)
from .casts import (
    _cast_classes as _cast_classes,
)
from .casts import (
    _chain as _chain,
)
from .casts import (
    _Class as _Class,
)
from .casts import (
    _class_label as _class_label,
)
from .casts import (
    _classes as _classes,
)
from .casts import (
    _concurrent_update_obligation as _concurrent_update_obligation,
)
from .casts import (
    _copy as _copy,
)
from .casts import (
    _kept as _kept,
)
from .casts import (
    _monotone_parts as _monotone_parts,
)
from .casts import (
    _pair_text as _pair_text,
)
from .casts import (
    _refusal as _refusal,
)
from .casts import (
    _RefusalBindings as _RefusalBindings,
)
from .casts import (
    _relation as _relation,
)
from .casts import (
    _same_cell as _same_cell,
)
from .casts import (
    _schedule_module as _schedule_module,
)
from .casts import (
    _shared_access as _shared_access,
)
from .casts import (
    _stage_time as _stage_time,
)
from .casts import (
    _stages as _stages,
)
from .casts import (
    _time as _time,
)
from .casts import (
    _window_pair_point as _window_pair_point,
)
from .casts import (
    _within_parts as _within_parts,
)
from .casts import (
    _work_item_goal as _work_item_goal,
)
from .casts import (
    cast_obligation,
)
from .casts import (
    plain as plain,
)
from .claim import (
    _FLIPPED as _FLIPPED,
)
from .claim import (
    Claim,
)
from .claim import (
    _added as _added,
)
from .claim import (
    _affine as _affine,
)
from .claim import (
    _array_sort as _array_sort,
)
from .claim import (
    _cell as _cell,
)
from .claim import (
    _described as _described,
)
from .claim import (
    _equal as _equal,
)
from .claim import (
    _lanky_obligations as _lanky_obligations,
)
from .claim import (
    _names as _names,
)
from .claim import (
    _oriented as _oriented,
)
from .claim import (
    _renamed as _renamed,
)
from .claim import (
    _said as _said,
)
from .core import (
    ISL_ONLY,
    IslOnly,
    Stated,
)
from .core import (
    REFUTED_UNSTATED as REFUTED_UNSTATED,
)
from .core import (
    _citation_maker as _citation_maker,
)
from .core import (
    _counterexample as _counterexample,
)
from .core import (
    _declined as _declined,
)
from .core import (
    _obligation as _obligation,
)
from .core import (
    _point as _point,
)
from .core import (
    _reflected_cells as _reflected_cells,
)
from .core import (
    cited as cited,
)
from .dataflow import (
    _MOST_INSTANCES as _MOST_INSTANCES,
)
from .dataflow import (
    _UNPRINTABLE as _UNPRINTABLE,
)
from .dataflow import (
    _reads_any as _reads_any,
)
from .dataflow import (
    _split_guard as _split_guard,
)
from .dataflow import (
    _statable as _statable,
)
from .dataflow import (
    conjunct_obligations,
    discharged_obligation,
    single_assignment_obligation,
)
from .dataflow import (
    last_write_obligation as last_write_obligation,
)
from .hints import (
    _SCALE as _SCALE,
)
from .hints import (
    _SPLIT_VALUES as _SPLIT_VALUES,
)
from .hints import (
    _aff_term as _aff_term,
)
from .hints import (
    _atomized as _atomized,
)
from .hints import (
    _bounded_variable as _bounded_variable,
)
from .hints import (
    _extreme as _extreme,
)
from .hints import (
    _floor_term as _floor_term,
)
from .hints import (
    _functional_form as _functional_form,
)
from .hints import (
    _linear as _linear,
)
from .hints import (
    _linear_text as _linear_text,
)
from .hints import (
    _rational as _rational,
)
from .hints import (
    _satisfiable as _satisfiable,
)
from .hints import (
    _scaled as _scaled,
)
from .hints import (
    _set_term as _set_term,
)
from .hints import (
    shadow_hints,
)
from .layouts import (
    _address as _address,
)
from .layouts import (
    _digit_products as _digit_products,
)
from .layouts import (
    _in_buffer as _in_buffer,
)
from .layouts import (
    _is_one as _is_one,
)
from .layouts import (
    _isl_inverse as _isl_inverse,
)
from .layouts import (
    _layout_claim as _layout_claim,
)
from .layouts import (
    _lean_name as _lean_name,
)
from .layouts import (
    _multiplies as _multiplies,
)
from .layouts import (
    _piece_place as _piece_place,
)
from .layouts import (
    _product_of as _product_of,
)
from .layouts import (
    _radix_bounds_hints as _radix_bounds_hints,
)
from .layouts import (
    _radix_injective_hints as _radix_injective_hints,
)
from .layouts import (
    _radix_onto_hints as _radix_onto_hints,
)
from .layouts import (
    _ring as _ring,
)
from .layouts import (
    _stride_products as _stride_products,
)
from .layouts import (
    layout_bounds_obligation,
    layout_injective_obligation,
    layout_onto_obligation,
    layout_same_obligation,
    merged_obligation,
    row_starts_obligation,
)
from .ordering import (
    _access_label as _access_label,
)
from .ordering import (
    _both as _both,
)
from .ordering import (
    _changed_between as _changed_between,
)
from .ordering import (
    _footprint_place as _footprint_place,
)
from .ordering import (
    _loops_numbered as _loops_numbered,
)
from .ordering import (
    _source_time as _source_time,
)
from .ordering import (
    _time_map as _time_map,
)
from .ordering import (
    _under_one_guard as _under_one_guard,
)
from .ordering import (
    _writer_pieces as _writer_pieces,
)
from .ordering import (
    defined_obligation,
    ordering_obligation,
    stated_writers,
    written_before,
)
from .ordering import (
    surely_written as surely_written,
)
from .windows import (
    _last_source_write as _last_source_write,
)
from .windows import (
    _window_refusal as _window_refusal,
)
from .windows import (
    prove,
    window_obligation,
)
from .windows import (
    verdict_summary as verdict_summary,
)

__all__ = [
    "ISL_ONLY",
    "Claim",
    "IslOnly",
    "Stated",
    "argument_obligation",
    "defined_obligation",
    "conjunct_obligations",
    "discharged_obligation",
    "disjoint_writes_obligation",
    "distinct_arguments_obligation",
    "element_sort_obligation",
    "in_bounds_obligation",
    "mixed_in_bounds_obligation",
    "offset_in_bounds_obligation",
    "cast_obligation",
    "layout_bounds_obligation",
    "layout_injective_obligation",
    "layout_onto_obligation",
    "layout_same_obligation",
    "lexicographically_before",
    "merged_obligation",
    "row_starts_obligation",
    "window_obligation",
    "ordering_obligation",
    "prove",
    "shadow_hints",
    "single_assignment_obligation",
    "stated_writers",
    "written_before",
]

"""Timsort-style guarded fast-path tiers for :mod:`loopty.verify.oracle`."""

from __future__ import annotations

from .cache import (
    _CACHE_CAPACITY as _CACHE_CAPACITY,
)
from .cache import (
    _FALSE_TOKENS as _FALSE_TOKENS,
)
from .cache import (
    _IR_CACHE_CAPACITY as _IR_CACHE_CAPACITY,
)
from .cache import (
    _ISL_DIM_TYPE as _ISL_DIM_TYPE,
)
from .cache import (
    _LOCK as _LOCK,
)
from .cache import (
    _MAP_IR_CACHE as _MAP_IR_CACHE,
)
from .cache import (
    _SET_IR_CACHE as _SET_IR_CACHE,
)
from .cache import (
    _STATS as _STATS,
)
from .cache import (
    _STRUCT_CACHE as _STRUCT_CACHE,
)
from .cache import (
    _TRUE_TOKENS as _TRUE_TOKENS,
)
from .cache import (
    ENV_ISL_FASTPATHS,
    FastDecision,
    clear_oracle_fastpath_cache,
    fastpaths_enabled,
    oracle_fastpath_stats,
    record_tier_hit,
    reset_oracle_fastpath_stats,
)
from .cache import (
    _cache_get as _cache_get,
)
from .cache import (
    _cache_put as _cache_put,
)
from .cache import (
    _get_dim_type as _get_dim_type,
)
from .cache import (
    _is_basic_isl_map as _is_basic_isl_map,
)
from .cache import (
    _is_basic_isl_set as _is_basic_isl_set,
)
from .cache import (
    _make_cache_key as _make_cache_key,
)
from .cache import (
    _StructKey as _StructKey,
)
from .cache import (
    _tier0_cache_hit as _tier0_cache_hit,
)
from .cache import (
    _tier0_is_bijection_on as _tier0_is_bijection_on,
)
from .cache import (
    _tier0_is_bijective as _tier0_is_bijective,
)
from .cache import (
    _tier0_is_empty as _tier0_is_empty,
)
from .cache import (
    _tier0_is_monotone as _tier0_is_monotone,
)
from .cache import (
    _tier0_is_subset as _tier0_is_subset,
)
from .dispatch import (
    _get_set_ir as _get_set_ir,
)
from .dispatch import (
    _SetIR as _SetIR,
)
from .dispatch import (
    cache_tier4_result as cache_tier4_result,
)
from .dispatch import (
    fast_is_bijection_on,
    fast_is_bijective,
    fast_is_empty,
    fast_is_monotone,
    fast_is_subset,
)
from .parser import (
    _AND_SPLIT_RE as _AND_SPLIT_RE,
)
from .parser import (
    _CMP_SPLIT_RE as _CMP_SPLIT_RE,
)
from .parser import (
    _FORBIDDEN_SUBSTRINGS as _FORBIDDEN_SUBSTRINGS,
)
from .parser import (
    _IDENT_RE as _IDENT_RE,
)
from .parser import (
    _TERM_RE as _TERM_RE,
)
from .parser import (
    _get_map_pieces_cached as _get_map_pieces_cached,
)
from .parser import (
    _LinConstraint as _LinConstraint,
)
from .parser import (
    _make_constraint as _make_constraint,
)
from .parser import (
    _parse_conjunction as _parse_conjunction,
)
from .parser import (
    _parse_lin_expr as _parse_lin_expr,
)
from .parser import (
    _parse_map_pieces as _parse_map_pieces,
)
from .parser import (
    _parse_set_pieces as _parse_set_pieces,
)
from .parser import (
    _parse_single_set as _parse_single_set,
)
from .parser import (
    _parse_tuple_header as _parse_tuple_header,
)
from .parser import (
    _ParsedMapPiece as _ParsedMapPiece,
)
from .parser import (
    _ParsedSet as _ParsedSet,
)
from .parser import (
    _sorted_items as _sorted_items,
)
from .parser import (
    _split_cmp_atom as _split_cmp_atom,
)
from .parser import (
    _split_params_and_braces as _split_params_and_braces,
)
from .tier1_box import (
    _Box as _Box,
)
from .tier1_box import (
    _box_is_empty as _box_is_empty,
)
from .tier1_box import (
    _box_is_subset as _box_is_subset,
)
from .tier1_box import (
    _derive_param_bounds as _derive_param_bounds,
)
from .tier1_box import (
    _expr_nonneg_under_params as _expr_nonneg_under_params,
)
from .tier1_box import (
    _extract_box as _extract_box,
)
from .tier1_box import (
    _ParamExpr as _ParamExpr,
)
from .tier1_box import (
    _parse_subset_pair as _parse_subset_pair,
)
from .tier1_box import (
    _pexpr_eval as _pexpr_eval,
)
from .tier1_box import (
    _pexpr_sub as _pexpr_sub,
)
from .tier1_box import (
    _rename_box_dims as _rename_box_dims,
)
from .tier1_box import (
    _tier1_is_empty as _tier1_is_empty,
)
from .tier1_box import (
    _tier1_is_subset as _tier1_is_subset,
)
from .tier1_maps import (
    _expand_tag_range_pieces as _expand_tag_range_pieces,
)
from .tier1_maps import (
    _extract_map_func_form as _extract_map_func_form,
)
from .tier1_maps import (
    _func_form_is_bijective as _func_form_is_bijective,
)
from .tier1_maps import (
    _MapFuncForm as _MapFuncForm,
)
from .tier1_maps import (
    _SplitDef as _SplitDef,
)
from .tier1_maps import (
    _tier1_detect_non_bijective as _tier1_detect_non_bijective,
)
from .tier1_maps import (
    _tier1_is_bijection_on as _tier1_is_bijection_on,
)
from .tier1_maps import (
    _tier1_is_bijective as _tier1_is_bijective,
)
from .tier1_maps import (
    _tier1_is_bijective_pieces as _tier1_is_bijective_pieces,
)
from .tier2_dbm import (
    _DBM as _DBM,
)
from .tier2_dbm import (
    _build_schedule_time_fns as _build_schedule_time_fns,
)
from .tier2_dbm import (
    _check_piece_monotone as _check_piece_monotone,
)
from .tier2_dbm import (
    _dbm_close as _dbm_close,
)
from .tier2_dbm import (
    _dbm_direct_subset as _dbm_direct_subset,
)
from .tier2_dbm import (
    _dbm_is_empty as _dbm_is_empty,
)
from .tier2_dbm import (
    _dbm_is_subset as _dbm_is_subset,
)
from .tier2_dbm import (
    _dbm_sample_solution as _dbm_sample_solution,
)
from .tier2_dbm import (
    _dbm_subset_closed as _dbm_subset_closed,
)
from .tier2_dbm import (
    _diff_sign_from_dbm as _diff_sign_from_dbm,
)
from .tier2_dbm import (
    _diff_sign_from_subst as _diff_sign_from_subst,
)
from .tier2_dbm import (
    _eval_lin_in_dep as _eval_lin_in_dep,
)
from .tier2_dbm import (
    _extract_dbm as _extract_dbm,
)
from .tier2_dbm import (
    _extract_dep_subst as _extract_dep_subst,
)
from .tier2_dbm import (
    _fixed_dim_const as _fixed_dim_const,
)
from .tier2_dbm import (
    _rename_parsed_set_dims as _rename_parsed_set_dims,
)
from .tier2_dbm import (
    _tier2_is_empty as _tier2_is_empty,
)
from .tier2_dbm import (
    _tier2_is_subset as _tier2_is_subset,
)
from .tier2_dbm import (
    _tier12_is_monotone as _tier12_is_monotone,
)
from .tier3_sep import (
    _direct_linear_subsumption as _direct_linear_subsumption,
)
from .tier3_sep import (
    _format_lin_constraint as _format_lin_constraint,
)
from .tier3_sep import (
    _isl_body as _isl_body,
)
from .tier3_sep import (
    _parsed_map_to_isl as _parsed_map_to_isl,
)
from .tier3_sep import (
    _parsed_set_to_isl as _parsed_set_to_isl,
)
from .tier3_sep import (
    _partition_constraints_by_blocks as _partition_constraints_by_blocks,
)
from .tier3_sep import (
    _partition_set_constraints as _partition_set_constraints,
)
from .tier3_sep import (
    _sample_block_point as _sample_block_point,
)
from .tier3_sep import (
    _solve_block_empty as _solve_block_empty,
)
from .tier3_sep import (
    _solve_block_subset as _solve_block_subset,
)
from .tier3_sep import (
    _tier3_is_bijective as _tier3_is_bijective,
)
from .tier3_sep import (
    _tier3_is_bijective_piece as _tier3_is_bijective_piece,
)
from .tier3_sep import (
    _tier3_is_empty as _tier3_is_empty,
)
from .tier3_sep import (
    _tier3_is_empty_parsed as _tier3_is_empty_parsed,
)
from .tier3_sep import (
    _tier3_is_subset as _tier3_is_subset,
)
from .tier3_sep import (
    _tier3_is_subset_parsed as _tier3_is_subset_parsed,
)
from .tier3_sep import (
    _try_concrete_nonempty_witness as _try_concrete_nonempty_witness,
)
from .tier3_sep import (
    _try_nonparam_subset_counterexample as _try_nonparam_subset_counterexample,
)
from .tier3_sep import (
    _union_find_components as _union_find_components,
)

__all__ = [
    "ENV_ISL_FASTPATHS",
    "FastDecision",
    "clear_oracle_fastpath_cache",
    "fast_is_bijection_on",
    "fast_is_bijective",
    "fast_is_empty",
    "fast_is_monotone",
    "fast_is_subset",
    "fastpaths_enabled",
    "oracle_fastpath_stats",
    "record_tier_hit",
    "reset_oracle_fastpath_stats",
]

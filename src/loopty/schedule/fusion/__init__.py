"""Checked producer-consumer kernel fusion with formal ISL verification."""

from __future__ import annotations

from loopty.schedule.fusion.exprs import (
    _alpha_rename_reductions as _alpha_rename_reductions,
)
from loopty.schedule.fusion.exprs import (
    _BufferReplacer as _BufferReplacer,
)
from loopty.schedule.fusion.exprs import (
    _collect_buffer_reads as _collect_buffer_reads,
)
from loopty.schedule.fusion.exprs import (
    _contains_reduction as _contains_reduction,
)
from loopty.schedule.fusion.exprs import (
    _instantiate_producer_expr as _instantiate_producer_expr,
)
from loopty.schedule.fusion.exprs import (
    _invert_write_indices as _invert_write_indices,
)
from loopty.schedule.fusion.exprs import (
    _subscript_indices as _subscript_indices,
)
from loopty.schedule.fusion.fuse import (
    _FUSE_CACHE as _FUSE_CACHE,
)
from loopty.schedule.fusion.fuse import (
    _MAX_FUSE_CACHE as _MAX_FUSE_CACHE,
)
from loopty.schedule.fusion.fuse import (
    _build_read_domain as _build_read_domain,
)
from loopty.schedule.fusion.fuse import (
    _build_write_domain_and_map as _build_write_domain_and_map,
)
from loopty.schedule.fusion.fuse import (
    _check_cross_iteration_clobber as _check_cross_iteration_clobber,
)
from loopty.schedule.fusion.fuse import (
    _check_written_out as _check_written_out,
)
from loopty.schedule.fusion.fuse import (
    _infer_safe_size_unification as _infer_safe_size_unification,
)
from loopty.schedule.fusion.fuse import (
    _one_after_the_other as _one_after_the_other,
)
from loopty.schedule.fusion.fuse import (
    fuse_chain,
    fuse_kernels,
)
from loopty.schedule.fusion.isl_helpers import (
    _align_set_params as _align_set_params,
)
from loopty.schedule.fusion.isl_helpers import (
    _assume_nonneg_params as _assume_nonneg_params,
)
from loopty.schedule.fusion.isl_helpers import (
    _ExprSubstitutor as _ExprSubstitutor,
)
from loopty.schedule.fusion.isl_helpers import (
    _extract_set_witness as _extract_set_witness,
)
from loopty.schedule.fusion.isl_helpers import (
    _rename_isl_map_params as _rename_isl_map_params,
)
from loopty.schedule.fusion.isl_helpers import (
    _rename_isl_set_params as _rename_isl_set_params,
)
from loopty.schedule.fusion.isl_helpers import (
    _rename_term_sizes_expr as _rename_term_sizes_expr,
)
from loopty.schedule.fusion.render import (
    _SOURCE_HEAD as _SOURCE_HEAD,
)
from loopty.schedule.fusion.render import (
    _SYNTH_COUNTER as _SYNTH_COUNTER,
)
from loopty.schedule.fusion.render import (
    SOURCE_STARTS as SOURCE_STARTS,
)
from loopty.schedule.fusion.render import (
    _Body as _Body,
)
from loopty.schedule.fusion.render import (
    _build_size_to_dom_expr as _build_size_to_dom_expr,
)
from loopty.schedule.fusion.render import (
    _compile_kernel_from_source as _compile_kernel_from_source,
)
from loopty.schedule.fusion.render import (
    _discharge_obligations as _discharge_obligations,
)
from loopty.schedule.fusion.render import (
    _dtype_to_annotation as _dtype_to_annotation,
)
from loopty.schedule.fusion.render import (
    _format_conditions as _format_conditions,
)
from loopty.schedule.fusion.render import (
    _format_local_decls as _format_local_decls,
)
from loopty.schedule.fusion.render import (
    _format_param_sig as _format_param_sig,
)
from loopty.schedule.fusion.render import (
    _isl_dim_bounds as _isl_dim_bounds,
)
from loopty.schedule.fusion.render import (
    _plus_one_expr as _plus_one_expr,
)
from loopty.schedule.fusion.render import (
    _pw_aff_to_py as _pw_aff_to_py,
)
from loopty.schedule.fusion.render import (
    _render_dtype_literal as _render_dtype_literal,
)
from loopty.schedule.fusion.render import (
    _render_expr as _render_expr,
)
from loopty.schedule.fusion.render import (
    _resolve_loop_iterable as _resolve_loop_iterable,
)
from loopty.schedule.fusion.types import FusedKernelResult, FusionError

__all__ = [
    "FusedKernelResult",
    "FusionError",
    "fuse_chain",
    "fuse_kernels",
]

"""The ``@kernel`` decorator and the theory it belongs to."""

from __future__ import annotations

from typing import Any

from loopty import _lazy_module
from loopty.ir.kernel.annotations import (
    _annotation_view as _annotation_view,
)
from loopty.ir.kernel.annotations import (
    _annotations as _annotations,
)
from loopty.ir.kernel.annotations import (
    _apply_precision_overrides as _apply_precision_overrides,
)
from loopty.ir.kernel.annotations import (
    _capture_annotation_locals as _capture_annotation_locals,
)
from loopty.ir.kernel.annotations import (
    _has_loop_opcode as _has_loop_opcode,
)
from loopty.ir.kernel.annotations import (
    _has_subscript_store as _has_subscript_store,
)
from loopty.ir.kernel.annotations import (
    _is_annotation_token as _is_annotation_token,
)
from loopty.ir.kernel.annotations import (
    _is_real_sort as _is_real_sort,
)
from loopty.ir.kernel.annotations import (
    _is_refinable_sort as _is_refinable_sort,
)
from loopty.ir.kernel.annotations import (
    _is_statement as _is_statement,
)
from loopty.ir.kernel.annotations import (
    _normalize_precision_dtype as _normalize_precision_dtype,
)
from loopty.ir.kernel.annotations import (
    _quiet_hashes as _quiet_hashes,
)
from loopty.ir.kernel.annotations import (
    _rewrite_term_accum_dtype as _rewrite_term_accum_dtype,
)
from loopty.ir.kernel.annotations import (
    _theorems as _theorems,
)
from loopty.ir.kernel.annotations import (
    _warn_shadowed as _warn_shadowed,
)
from loopty.ir.kernel.annotations import (
    _where_of as _where_of,
)
from loopty.ir.kernel.body_locals import (
    _BODY_LOCALS as _BODY_LOCALS,
)
from loopty.ir.kernel.body_locals import (
    _allocate_scratch_array as _allocate_scratch_array,
)
from loopty.ir.kernel.body_locals import (
    _annotation_uses_arr as _annotation_uses_arr,
)
from loopty.ir.kernel.body_locals import (
    _assigned_names_in_stmt as _assigned_names_in_stmt,
)
from loopty.ir.kernel.body_locals import (
    _bare_body_size_symbols as _bare_body_size_symbols,
)
from loopty.ir.kernel.body_locals import (
    _compile_body_locals_fn as _compile_body_locals_fn,
)
from loopty.ir.kernel.body_locals import (
    _const_int_node as _const_int_node,
)
from loopty.ir.kernel.body_locals import (
    _eval_affine_extent_ast as _eval_affine_extent_ast,
)
from loopty.ir.kernel.body_locals import (
    _eval_body_arr_specs as _eval_body_arr_specs,
)
from loopty.ir.kernel.body_locals import (
    _extract_spec_axes as _extract_spec_axes,
)
from loopty.ir.kernel.body_locals import (
    _is_integer_scalar_ann as _is_integer_scalar_ann,
)
from loopty.ir.kernel.body_locals import (
    _is_while_bounded_call as _is_while_bounded_call,
)
from loopty.ir.kernel.body_locals import (
    _make_cell as _make_cell,
)
from loopty.ir.kernel.body_locals import (
    _needs_while_bounded_rewrite as _needs_while_bounded_rewrite,
)
from loopty.ir.kernel.body_locals import (
    _parse_body_ann_assigns as _parse_body_ann_assigns,
)
from loopty.ir.kernel.body_locals import (
    _parse_dom_axis as _parse_dom_axis,
)
from loopty.ir.kernel.body_locals import (
    _parse_kernel_def_ast as _parse_kernel_def_ast,
)
from loopty.ir.kernel.body_locals import (
    _push_body_locals as _push_body_locals,
)
from loopty.ir.kernel.body_locals import (
    _resolve_body_local as _resolve_body_local,
)
from loopty.ir.kernel.body_locals import (
    _resolve_body_size_bindings as _resolve_body_size_bindings,
)
from loopty.ir.kernel.body_locals import (
    _rewrite_while_bounded_ast as _rewrite_while_bounded_ast,
)
from loopty.ir.kernel.body_locals import (
    _spec_free_size_names as _spec_free_size_names,
)
from loopty.ir.kernel.body_locals import (
    _subst_arr_spec_sizes as _subst_arr_spec_sizes,
)
from loopty.ir.kernel.body_locals import (
    _subst_body_size_term as _subst_body_size_term,
)
from loopty.ir.kernel.compilation import (
    _cast_facts as _cast_facts,
)
from loopty.ir.kernel.compilation import (
    _public_schedules as _public_schedules,
)
from loopty.ir.kernel.compilation import (
    cited_claim_facts as cited_claim_facts,
)
from loopty.ir.kernel.compilation import (
    schedule_facts as schedule_facts,
)
from loopty.ir.kernel.core import (
    _KEEPING as _KEEPING,
)
from loopty.ir.kernel.core import (
    Kernel as Kernel,
)
from loopty.ir.kernel.core import (
    KernelTheory as KernelTheory,
)
from loopty.ir.kernel.core import (
    _Decorated as _Decorated,
)
from loopty.ir.kernel.core import (
    ensure_registered as ensure_registered,
)
from loopty.ir.kernel.core import (
    kernel as kernel,
)
from loopty.ir.kernel.core import (
    kernel_theory as kernel_theory,
)

rules: Any = _lazy_module("loopty.verify.typing", globals(), "rules")
_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_compose: Any = _lazy_module("loopty.ir.compose", globals(), "_compose")
_contract: Any = _lazy_module("loopty.ir.contract", globals(), "_contract")
_domain: Any = _lazy_module("loopty.ir.domain", globals(), "_domain")
_idx: Any = _lazy_module("loopty.ir.idx", globals(), "_idx")
_specialize: Any = _lazy_module("loopty.ir.specialize", globals(), "_specialize")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_trace: Any = _lazy_module("loopty.ir.trace", globals(), "_trace")
_lanky_check: Any = _lazy_module("lanky.check", globals(), "_lanky_check")
_lanky_ledger: Any = _lazy_module("lanky.ledger", globals(), "_lanky_ledger")
_lanky_plugins: Any = _lazy_module("lanky.plugins", globals(), "_lanky_plugins")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")

__all__ = [
    "Kernel",
    "KernelTheory",
    "ensure_registered",
    "kernel",
    "schedule_facts",
]

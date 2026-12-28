"""Math steps of a schedule: what a statement computes, rewritten by a theorem."""

from __future__ import annotations

from .compare import (
    DRAWS as DRAWS,
)
from .compare import (
    EXTREMES as EXTREMES,
)
from .compare import (
    Rows,
)
from .compare import (
    _cost_notes as _cost_notes,
)
from .compare import (
    _example_arguments as _example_arguments,
)
from .compare import (
    _file_examples as _file_examples,
)
from .compare import (
    _first_disagreement as _first_disagreement,
)
from .compare import (
    _measured as _measured,
)
from .compare import (
    _nesting as _nesting,
)
from .compare import (
    _numpy_of as _numpy_of,
)
from .compare import (
    _runs as _runs,
)
from .compare import (
    _scaled as _scaled,
)
from .compare import (
    _schedule_name as _schedule_name,
)
from .compare import (
    _within_precision as _within_precision,
)
from .compare import (
    compared_fact as compared_fact,
)
from .compare import (
    examples_of as examples_of,
)
from .conditions import (
    _DIGITS as _DIGITS,
)
from .conditions import (
    _MOST_POINTS as _MOST_POINTS,
)
from .conditions import (
    _AtTheDigits as _AtTheDigits,
)
from .conditions import (
    _fingerprint as _fingerprint,
)
from .conditions import (
    _magnitude as _magnitude,
)
from .conditions import (
    _reads as _reads,
)
from .conditions import (
    _runs_at as _runs_at,
)
from .conditions import (
    _sizes_of as _sizes_of,
)
from .conditions import (
    _statement_points as _statement_points,
)
from .conditions import (
    _true as _true,
)
from .conditions import (
    _values as _values,
)
from .conditions import (
    condition_fact as condition_fact,
)
from .conditions import (
    failing_point as failing_point,
)
from .conditions import (
    table_digits as table_digits,
)
from .equality import (
    _copied as _copied,
)
from .equality import (
    _data_conditions as _data_conditions,
)
from .equality import (
    _drawn_equal as _drawn_equal,
)
from .equality import (
    _drawn_terms as _drawn_terms,
)
from .equality import (
    _equality_words as _equality_words,
)
from .equality import (
    _meets as _meets,
)
from .equality import (
    _shortened as _shortened,
)
from .equality import (
    _tables_at_hand as _tables_at_hand,
)
from .equality import (
    equality_facts as equality_facts,
)
from .identities import (
    _MOST_NODES as _MOST_NODES,
)
from .identities import (
    COMPARED,
    CONDITION,
    KIND,
    Condition,
    Identity,
    IllegalRewrite,
    Match,
    cited,
    identity_of,
)
from .identities import (
    _arity as _arity,
)
from .identities import (
    _as_kernel as _as_kernel,
)
from .identities import (
    _base as _base,
)
from .identities import (
    _bound_of as _bound_of,
)
from .identities import (
    _codomain as _codomain,
)
from .identities import (
    _condition_kind as _condition_kind,
)
from .identities import (
    _conditions as _conditions,
)
from .identities import (
    _conjunction as _conjunction,
)
from .identities import (
    _decided_by_isl as _decided_by_isl,
)
from .identities import (
    _int as _int,
)
from .identities import (
    _kernel_types as _kernel_types,
)
from .identities import (
    _kind as _kind,
)
from .identities import (
    _kind_word as _kind_word,
)
from .identities import (
    _names as _names,
)
from .identities import (
    _number_name as _number_name,
)
from .identities import (
    _of_its_sorts as _of_its_sorts,
)
from .identities import (
    _reduction_parts as _reduction_parts,
)
from .identities import (
    _refuse_unbound as _refuse_unbound,
)
from .identities import (
    _respelled as _respelled,
)
from .identities import (
    _sort_kind as _sort_kind,
)
from .identities import (
    _sort_word as _sort_word,
)
from .identities import (
    _spelled_in as _spelled_in,
)
from .identities import (
    _statement_outer as _statement_outer,
)
from .identities import (
    _stored_class as _stored_class,
)
from .identities import (
    _sum_domain as _sum_domain,
)
from .identities import (
    _Walk as _Walk,
)
from .keep import (
    _NO_FOLD as _NO_FOLD,
)
from .keep import (
    _arity_of as _arity_of,
)
from .keep import (
    _binders as _binders,
)
from .keep import (
    _chain as _chain,
)
from .keep import (
    _extent as _extent,
)
from .keep import (
    _factors as _factors,
)
from .keep import (
    _fold as _fold,
)
from .keep import (
    _fresh_name as _fresh_name,
)
from .keep import (
    _index_tuple as _index_tuple,
)
from .keep import (
    _keep_sums as _keep_sums,
)
from .keep import (
    _kept_dtype as _kept_dtype,
)
from .keep import (
    _kept_indices as _kept_indices,
)
from .keep import (
    _one_chain as _one_chain,
)
from .keep import (
    _renumbered as _renumbered,
)
from .keep import (
    _replaced_identity as _replaced_identity,
)
from .keep import (
    _replaced_node as _replaced_node,
)
from .keep import (
    _table_sums as _table_sums,
)
from .keep import (
    _TableSum as _TableSum,
)
from .keep import (
    _taken as _taken,
)
from .keep import (
    _templated as _templated,
)
from .keep import (
    into_term,
    keep_term,
)
from .keep import (
    kept_reads as kept_reads,
)
from .rewrite import (
    Kept,
    MathRewrite,
    Rewritten,
    rewrite_term,
    set_aside,
)
from .rewrite import (
    Step as Step,
)
from .rewrite import (
    _domain_conditions as _domain_conditions,
)
from .rewrite import (
    _index_group as _index_group,
)
from .rewrite import (
    _instances as _instances,
)
from .rewrite import (
    _listed as _listed,
)
from .rewrite import (
    _named as _named,
)
from .rewrite import (
    _occurs as _occurs,
)
from .rewrite import (
    _over_words as _over_words,
)
from .rewrite import (
    _quantified as _quantified,
)
from .rewrite import (
    _reappears as _reappears,
)
from .rewrite import (
    _stated_statement as _stated_statement,
)
from .rewrite import (
    _stmt_conditions as _stmt_conditions,
)
from .structural import (
    _short_text as _short_text,
)
from .structural import (
    _structural_words as _structural_words,
)
from .structural import (
    _subscripts as _subscripts,
)
from .structural import (
    hoisted_facts,
    statement_claims,
    structural,
    structural_proof,
)
from .structural import (
    kept_facts as kept_facts,
)
from .structural import (
    structural_facts as structural_facts,
)

__all__ = [
    "COMPARED",
    "CONDITION",
    "KIND",
    "Condition",
    "IllegalRewrite",
    "Identity",
    "Kept",
    "Match",
    "MathRewrite",
    "Rewritten",
    "Rows",
    "cited",
    "identity_of",
    "into_term",
    "hoisted_facts",
    "keep_term",
    "rewrite_term",
    "set_aside",
    "statement_claims",
    "structural",
    "structural_proof",
]

"""What a kernel leaves in its arrays, read off its term: exact dataflow."""

from __future__ import annotations

from .applications import (
    _STAGES as _STAGES,
)
from .applications import (
    APPLIED as APPLIED,
)
from .applications import (
    Application as Application,
)
from .applications import (
    Applied as Applied,
)
from .applications import (
    _applied_claim as _applied_claim,
)
from .applications import (
    _match_on_subdomain as _match_on_subdomain,
)
from .applications import (
    _misfit as _misfit,
)
from .applications import (
    _nothing_matched as _nothing_matched,
)
from .applications import (
    _unmatched_words as _unmatched_words,
)
from .applications import (
    application_facts as application_facts,
)
from .applications import (
    applied_statement as applied_statement,
)
from .applications import (
    theorem_applications as theorem_applications,
)
from .applications import (
    theorem_outcomes as theorem_outcomes,
)
from .applications import (
    unapplied_facts as unapplied_facts,
)
from .postcondition import (
    Decision as Decision,
)
from .postcondition import (
    _claim as _claim,
)
from .postcondition import (
    decide_postcondition as decide_postcondition,
)
from .postcondition import (
    scoped_real_postcondition as scoped_real_postcondition,
)
from .stores import (
    KIND as KIND,
)
from .stores import (
    LastWriterPiece as LastWriterPiece,
)
from .stores import (
    Stores as Stores,
)
from .stores import (
    _equation as _equation,
)
from .stores import (
    _final_pieces as _final_pieces,
)
from .stores import (
    _last_writes as _last_writes,
)
from .stores import (
    _reading_time as _reading_time,
)
from .stores import (
    _single_assignment as _single_assignment,
)
from .stores import (
    _stored as _stored,
)
from .stores import (
    _zeros_at_exit as _zeros_at_exit,
)
from .stores import (
    program_stores as program_stores,
)
from .stores import (
    single_assignment_id as single_assignment_id,
)
from .stores import (
    stores as stores,
)
from .theorems import (
    _codomain as _codomain,
)
from .theorems import (
    _integral as _integral,
)
from .theorems import (
    _real as _real,
)
from .theorems import (
    _real_value as _real_value,
)
from .theorems import (
    applicable as applicable,
)
from .theorems import (
    exact as exact,
)
from .theorems import (
    real_names as real_names,
)
from .theorems import (
    real_scalars as real_scalars,
)
from .theorems import (
    theorem_instances as theorem_instances,
)

__all__ = [
    "KIND",
    "Decision",
    "Stores",
    "decide_postcondition",
    "program_stores",
    "single_assignment_id",
    "stores",
]

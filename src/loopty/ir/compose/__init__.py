"""A program's term: its kernel calls, composed in call order.

Composes recorded ``@program`` kernel calls and ``Arr.zeros``/``Arr.zeros_like``
temporaries into a single :class:`~loopty.ir.term.Term`, unifying sizes and
discharging or guarding inter-call requirements under ISL hypotheses.
"""

from __future__ import annotations

from loopty.ir.compose.composer import (
    _Composer as _Composer,
)
from loopty.ir.compose.composer import (
    stopped_at,
)
from loopty.ir.compose.recorder import (
    _BINARY as _BINARY,
)
from loopty.ir.compose.recorder import (
    _POS_KINDS as _POS_KINDS,
)
from loopty.ir.compose.recorder import (
    _RECORDERS as _RECORDERS,
)
from loopty.ir.compose.recorder import (
    _REFUSED_DUNDERS as _REFUSED_DUNDERS,
)
from loopty.ir.compose.recorder import (
    _SHAPE_OF as _SHAPE_OF,
)
from loopty.ir.compose.recorder import (
    _SIZE_OF as _SIZE_OF,
)
from loopty.ir.compose.recorder import (
    _UNREFLECTED as _UNREFLECTED,
)
from loopty.ir.compose.recorder import (
    ProgramValue,
    current_recorder,
    trace_program,
)
from loopty.ir.compose.recorder import (
    _Call as _Call,
)
from loopty.ir.compose.recorder import (
    _Done as _Done,
)
from loopty.ir.compose.recorder import (
    _Made as _Made,
)
from loopty.ir.compose.recorder import (
    _made_in as _made_in,
)
from loopty.ir.compose.recorder import (
    _ProgramDom as _ProgramDom,
)
from loopty.ir.compose.recorder import (
    _ProgramShape as _ProgramShape,
)
from loopty.ir.compose.recorder import (
    _record_program_body as _record_program_body,
)
from loopty.ir.compose.recorder import (
    _Recorder as _Recorder,
)
from loopty.ir.compose.recorder import (
    _refusing as _refusing,
)
from loopty.ir.compose.recorder import (
    _stored_name as _stored_name,
)
from loopty.ir.compose.recorder import (
    _Want as _Want,
)
from loopty.ir.compose.recorder import (
    _where as _where,
)
from loopty.ir.compose.recorder import (
    record_program_param_dtypes as record_program_param_dtypes,
)
from loopty.ir.compose.recorder import (
    size_of as size_of,
)
from loopty.ir.compose.renaming import (
    _NON_WORD_RE as _NON_WORD_RE,
)
from loopty.ir.compose.renaming import (
    _is_int_leaf as _is_int_leaf,
)
from loopty.ir.compose.renaming import (
    _isl_text as _isl_text,
)
from loopty.ir.compose.renaming import (
    _names_in as _names_in,
)
from loopty.ir.compose.renaming import (
    _plus as _plus,
)
from loopty.ir.compose.renaming import (
    _ragged_axes as _ragged_axes,
)
from loopty.ir.compose.renaming import (
    _rename_domain as _rename_domain,
)
from loopty.ir.compose.renaming import (
    _rename_sort as _rename_sort,
)
from loopty.ir.compose.renaming import (
    _rename_type as _rename_type,
)
from loopty.ir.compose.renaming import (
    _same as _same,
)
from loopty.ir.compose.renaming import (
    _same_domain as _same_domain,
)
from loopty.ir.compose.renaming import (
    _scaled as _scaled,
)
from loopty.ir.compose.renaming import (
    _shape_text as _shape_text,
)
from loopty.ir.compose.renaming import (
    _shifted as _shifted,
)
from loopty.ir.compose.renaming import (
    _shown as _shown,
)
from loopty.ir.compose.renaming import (
    _tidy as _tidy,
)
from loopty.ir.compose.renaming import (
    _variables as _variables,
)
from loopty.ir.compose.renaming import (
    rename_expr,
    rename_set,
)
from loopty.ir.compose.unification import (
    _CALLEE as _CALLEE,
)
from loopty.ir.compose.unification import (
    _NOT_AFFINE as _NOT_AFFINE,
)
from loopty.ir.compose.unification import (
    _THEOREM_STANDINGS as _THEOREM_STANDINGS,
)
from loopty.ir.compose.unification import (
    _binders as _binders,
)
from loopty.ir.compose.unification import (
    _fin_bound as _fin_bound,
)
from loopty.ir.compose.unification import (
    _is_number as _is_number,
)
from loopty.ir.compose.unification import (
    _laid_out as _laid_out,
)
from loopty.ir.compose.unification import (
    _order as _order,
)
from loopty.ir.compose.unification import (
    _own_names as _own_names,
)
from loopty.ir.compose.unification import (
    _reflected_spelling as _reflected_spelling,
)
from loopty.ir.compose.unification import (
    _theorem_standing as _theorem_standing,
)
from loopty.ir.compose.unification import (
    _through as _through,
)

__all__ = [
    "ProgramValue",
    "current_recorder",
    "rename_expr",
    "rename_set",
    "stopped_at",
    "trace_program",
]

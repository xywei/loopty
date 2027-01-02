"""Tracing: run the body once per branch, record what it did."""

from __future__ import annotations

import contextlib
import dataclasses  # noqa: F401
import functools  # noqa: F401
import inspect
import os  # noqa: F401
import sys
import threading  # noqa: F401
from collections.abc import Callable, Iterator, Mapping, Sequence  # noqa: F401
from dataclasses import dataclass  # noqa: F401
from types import (  # noqa: F401
    FunctionType,
)
from typing import Any

import islpy as isl  # noqa: F401
import numpy as np  # noqa: F401
from lanky.prelude import FinType, Refined, SumType  # noqa: F401
from lanky.terms import (  # noqa: F401
    Subscript,
    Sum,
    SymbolicBoolError,
    Var,
    _untraced,
    render,
    structurally_equal,
)

from loopty.ir.arr import (  # noqa: F401
    ArrSpec,
    Ragged,
    RaggedSpec,
    normalize_annotation,
)
from loopty.ir.bytecode import (  # noqa: F401
    UNKNOWN_CALL,
    called_function,
    loops_back,
    normalize_offset,
    overwritten_before_read,
)
from loopty.ir.description import describe, description_of  # noqa: F401
from loopty.ir.description import fast_init_args as init_args  # noqa: F401
from loopty.ir.domain import Polyhedron, Union, index_domain  # noqa: F401
from loopty.ir.expr import (  # noqa: F401
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_NOT_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.expr import (
    Chosen as Chosen,
)
from loopty.ir.expr import (
    Masked as Masked,
)
from loopty.ir.expr import (
    Select as Select,
)
from loopty.ir.flow import (  # noqa: F401
    NonAffine,
    access_relation,
    domain_set,
    expr_text,
    free_names,
    is_isl_keyword,
)
from loopty.ir.idx import Reflections  # noqa: F401
from loopty.ir.source import statement_text  # noqa: F401
from loopty.ir.term import (  # noqa: F401
    Access,
    ArrType,
    Binder,
    Callsite,
    Difference,
    ExplicitProduct,
    Reduction,
    ScopedTemp,
    Stmt,
    Term,
)

__all__ = [
    "EXACTNESS_ORDER",
    "MAX_RUNS",
    "NonPolyhedralError",
    "TraceError",
    "Tracer",
    "SymArr",
    "SymDom",
    "accesses_in",
    "current_tracer",
    "join_exactness",
    "mask_writes",
    "reduction_exactness",
    "reductions_in",
    "trace",
    "update_exactness",
    "update_operands",
]


from loopty.ir.trace.guards import (  # noqa: F401
    _conjuncts,
    _domain_texts,
    _free_size_names,
    _integer_names,
    _MaskedArr,
    _MaskedArray,
    _native_write,
    _past_64_bits,
    _refuse_integer_truth,
    _unstated,
    constraints_of,
    mask_writes,
    read_elements_as,
)
from loopty.ir.trace.hooks import (  # noqa: F401
    _BRANCHING,
    _BRANCHING_BODIES,
    _BRANCHING_LOCK,
    _DIFFERENCE_OPERATORS,
    _NUMPY_CHOICES,
    _NUMPY_MEMBERS,
    _SUBTRACTING,
    _SUBTRACTING_BODIES,
    _SUBTRACTION_LOCK,
    _SUBTRACTION_OWN,
    _SUBTRACTION_SAVED,
    _SUBTRACTIONS,
    _TRUTH_OWN,
    _TRUTH_SAVED,
    _answering_branches,
    _array_priority,
    _as_asked,
    _asked_by_body,
    _decides_in_sum,
    _deciding,
    _difference_operator,
    _FrameOut,
    _if_clause_question,
    _number_truth,
    _numpy_callable,
    _numpy_member,
    _proposition_truth,
    _refuse_bool_operand,
    _refuse_numpy_choice,
    _writing_differences,
    _written_operator,
)
from loopty.ir.trace.join import (  # noqa: F401
    _NO_SELECT,
    _SELECT_INSIDE,
    _alike,
    _alike_reductions,
    _arrays_read,
    _CallRecord,
    _choice_hint,
    _closed_choice_message,
    _EmptyPath,
    _Entry,
    _Evaluated,
    _Group,
    _HeldRead,
    _inside_sums,
    _interleaved,
    _Loop,
    _overwrites_held,
    _passed,
    _passed_one,
    _ReadUse,
    _Record,
    _Run,
    _same,
    _select,
    _select_part,
    _shown_stmt,
    _stale_condition_message,
    _unmasked,
)
from loopty.ir.trace.messages import (  # noqa: F401
    _NUMPY_NAMES,
    _TRACERS,
    _UNBOUND,
    NonPolyhedralError,
    TraceError,
    _abandoned_message,
    _body_location,
    _Carried,
    _carried_message,
    _domain_text,
    _escaped_message,
    _items_text,
    _location,
    _loop_domain,
    _loop_variable,
    _math_fix,
    _numbers_message,
    _probe_message,
    _shown,
    _through_float,
    _Unbound,
    _written,
    current_tracer,
)
from loopty.ir.trace.proxies import (  # noqa: F401
    SymArr,
    SymDom,
    _DomIterator,
    _exact_guard,
    _exact_key,
    _GatherView,
    _key_of,
    _key_text,
    _loop_targets,
    _negated,
    _PieceIterator,
    _reads_assignee,
    _refuse_arithmetic,
    _refuse_bitwise,
    _RowView,
    _subscript,
)
from loopty.ir.trace.reductions import (  # noqa: F401
    EXACTNESS_ORDER,
    _binder_bound,
    _binder_constraints,
    _conversion_dtype,
    _extreme_checked,
    _extreme_kind,
    _index_tuple,
    _nodes,
    _refuse_clause_lengths,
    accesses_in,
    join_exactness,
    lower_reductions,
    reduction_exactness,
    reductions_in,
    update_exactness,
    update_operands,
)
from loopty.ir.trace.specs import (  # noqa: F401
    _DIM_TYPE,
    _axis_size,
    _binders_of,
    _bound_only_sizes,
    _builtin_name,
    _explicit_dim_names,
    _fin_bound_of,
    _is_dim,
    _is_sort,
    _isl_keyword_message,
    _normalize_dim,
    _plain_size_expr,
    _proposition_of,
    _ragged_family_name,
    _ragged_spec,
    _refuse_unbuilt_ragged,
    _refuse_written_lengths,
    _returned,
    _returning,
    _table_name,
    _variable_names,
    array_type,
    check_unbound_fin_bounds,
    explicit_ragged_offsets,
    result_name,
    returned_sort,
)
from loopty.ir.trace.state import (  # noqa: F401
    _Attributes,
    _binding_probes,
    _buffer_change,
    _CallWatch,
    _Change,
    _changed,
    _code_binding_probes,
    _codes,
    _effects_message,
    _global_names,
    _Held,
    _library,
    _library_file,
    _library_roots,
    _loop_variables,
    _machinery_module,
    _mangled,
    _module_of_function,
    _Name,
    _Outside,
    _outside,
    _outside_changes,
    _outside_message,
    _Own,
    _own_of,
    _read_cell,
    _read_global,
    _reads_an_attribute,
    _same_value,
    _Snapshot,
    _snapshot,
    _user_object,
)
from loopty.ir.trace.tracer import (  # noqa: F401
    _COMPLEMENT,
    MAX_ASKS,
    MAX_RUNS,
    Tracer,
    _branch_in_sum_message,
    _branch_message,
    _integral,
    _negation,
    _paths_message,
    _unending_message,
    _while_message,
)
from loopty.ir.trace.unrolling import Unrolled  # noqa: F401
from loopty.ir.trace.unrolling import report as report_unrolled
from loopty.ir.validate import validate


def trace(
    kernel: Any,
    arg_types: Any,
    *,
    const_values: Mapping[str, Any] | None = None,
) -> Term:
    """Run ``kernel``'s body against symbolic arguments and return its term."""
    from loopty.ir.specialize import ConstSpec

    function = getattr(kernel, "fn", kernel)
    exec_fn = kernel._exec_function() if hasattr(kernel, "_exec_function") else function
    name = getattr(kernel, "__name__", getattr(function, "__name__", "kernel"))
    types = {
        k: (v if k == "return" else normalize_annotation(v))
        for k, v in dict(arg_types).items()
    }
    post_annotation = types.pop("return", None)
    returns = returned_sort(post_annotation)
    consts = dict(const_values or {})
    # Optional arrays specialized as absent (None) are passed as Python None
    # during tracing so `if w is not None:` dead-branch eliminates cleanly
    # and unguarded `w[i]` raises TraceError immediately.
    absent_opt_arrays: set[str] = set()
    eff_opt_fn = getattr(kernel, "_effective_optional_arrays", None)
    if callable(eff_opt_fn):
        for oname, is_present in eff_opt_fn().items():
            if not is_present:
                absent_opt_arrays.add(oname)
                types.pop(oname, None)
                consts[oname] = None
    # Strip any ConstSpec annotations if trace() received raw annotations
    sig = inspect.signature(function)
    for pname, sparam in sig.parameters.items():
        ann_p = types.get(pname)
        if isinstance(ann_p, ConstSpec):
            spec = types.pop(pname)
            if pname not in consts:
                if sparam.default is inspect.Parameter.empty:
                    raise TraceError(
                        f"{name}: Const parameter {pname} has no default; "
                        f"specialize it with .specialize({pname}=...)"
                    )
                consts[pname] = spec.check(sparam.default, pname)
        elif (
            isinstance(ann_p, ArrSpec)
            and ann_p.optional
            and pname not in absent_opt_arrays
        ):
            if pname in consts and consts[pname] is None:
                absent_opt_arrays.add(pname)
                types.pop(pname, None)
            elif sparam.default is None and pname not in consts:
                absent_opt_arrays.add(pname)
                types.pop(pname, None)
                consts[pname] = None
    body_specs = dict(getattr(kernel, "body_annotations", None) or {})
    all_specs = {**types, **body_specs}
    explicit_offsets = explicit_ragged_offsets(all_specs)
    tracer = Tracer(name, all_specs)
    tracer.kernel = kernel
    tracer.own = _own_of(exec_fn)
    outside = _outside(exec_fn, tracer._owned(), tracer.own)
    arguments: list[Any] = []
    kwarguments: dict[str, Any] = {}
    params: list[tuple[str, Any]] = []
    sym_by_name: dict[str, Any] = {}
    for parameter, annotation in types.items():
        if isinstance(annotation, ArrSpec):
            arrtype = array_type(annotation, all_specs, parameter)
            params.append((parameter, arrtype))
            tracer.array_types[parameter] = arrtype
            # A size a shape mentions is a name the isl spaces already use, so
            # no reflected parameter may be called that; see Reflections.
            tracer.reflections.reserve(_free_size_names(arrtype.shape_terms))
            sym_by_name[parameter] = SymArr(parameter, arrtype, tracer)
        else:
            params.append((parameter, annotation))
            sym_by_name[parameter] = Var(parameter)
    body_local_types: list[tuple[str, ArrType]] = []
    body_sym: dict[str, Any] = {}
    if body_specs:
        param_scratch_names = set(getattr(kernel, "_param_scratch", ()) or ())
        public_sizes: set[str] = set()
        for pname, ptyp in params:
            if pname in param_scratch_names:
                continue
            if isinstance(ptyp, ArrType):
                public_sizes |= _free_size_names(ptyp.shape_terms)
            else:
                public_sizes.add(pname)
        body_size_errors = getattr(kernel, "_body_size_errors", None) or {}
        for sname in getattr(kernel, "_bare_size_symbols", ()) or ():
            if sname in public_sizes:
                body_sym[f"__size__:{sname}"] = Var(sname)
        for local_name, annotation in body_specs.items():
            explicit_dims = _explicit_dim_names(annotation.axes)
            arrtype = array_type(annotation, all_specs, local_name)
            needed_sizes = _free_size_names(arrtype.shape_terms)
            missing = sorted(needed_sizes - public_sizes - explicit_dims)
            if missing:
                for sym in missing:
                    reason = body_size_errors.get((local_name, sym))
                    if reason is not None:
                        raise TraceError(
                            f"local array {local_name!r} in {name} uses size "
                            f"symbol {sym!r} which {reason}; every dimension "
                            "must be an affine integer expression of constants "
                            "or kernel parameters"
                        )
                missing_str = ", ".join(missing)
                raise TraceError(
                    f"local array {local_name!r} in {name} uses unresolved size "
                    f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
                    "every dimension must come from a constant or a kernel parameter"
                )
            body_local_types.append((local_name, arrtype))
            tracer.array_types[local_name] = arrtype
            tracer.reflections.reserve(needed_sizes)
            body_sym[local_name] = SymArr(local_name, arrtype, tracer)
    if consts or any(
        p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values()
    ):
        for pname, sparam in sig.parameters.items():
            if pname in consts:
                val = consts[pname]
            elif pname in sym_by_name:
                val = sym_by_name[pname]
            else:
                continue
            if sparam.kind is inspect.Parameter.KEYWORD_ONLY:
                kwarguments[pname] = val
            else:
                arguments.append(val)
    else:
        arguments = [sym_by_name[p] for p in types]
    tracer.integers |= _integer_names([*params, *body_local_types])
    keywords = sorted(n for n in tracer.integers if is_isl_keyword(n))
    if keywords:
        raise TraceError(_isl_keyword_message(name, keywords))
    foreign = sorted(n for n in tracer.integers if not n.isascii())
    if foreign:
        raise TraceError(
            f"{name} names sizes or integral scalars outside ASCII: "
            f"{', '.join(foreign)}. loopty states every loop's domain to isl as "
            "text, whose reader takes ASCII letters, digits and underscores in a "
            "name. Rename them in the kernel; an array may keep such a name"
        )
    result: SymArr | None = None
    post = _proposition_of(post_annotation)
    if returns is not None:
        written = result_name({**dict(params), **dict(body_local_types)})
        if post is not None:
            from loopty.math import as_traced
            from loopty.verify.hypotheses import substitute

            post = substitute(as_traced(post), {written: Var(written)[0]})
        rtype = ArrType(axes=(1,), dtype=returns, ragged=(False,))
        result = SymArr(written, rtype, tracer)
        tracer.array_types[written] = rtype
        tracer.reflections.reserve([written])

    annotation_tables = getattr(kernel, "_annotation_tables", {})
    if annotation_tables and post_annotation is not None:
        from loopty.verify.hypotheses import substitute

        renames = {
            name: Var(tracer.table(values, None, stem=name).name)
            for name, values in annotation_tables.items()
        }
        post_annotation = substitute(post_annotation, renames)
    body_ctx: Any = contextlib.nullcontext()
    if body_sym:
        from loopty.ir.kernel import _push_body_locals

        body_ctx = _push_body_locals(body_sym)
    _TRACERS.append(tracer)
    watching = _CallWatch.start()
    try:
        # A kernel called in a sum of another is traced on its own: its loops
        # are its own, and not binders of that sum.
        with _untraced(), _writing_differences(), _answering_branches(), body_ctx:
            tracer.root = sys._getframe()
            _run_every_path(
                tracer,
                name,
                exec_fn,
                arguments,
                result,
                post_annotation,
                kwarguments,
                absent_opt_arrays=absent_opt_arrays,
            )
            stmts, calls = tracer.joined()
    except SymbolicBoolError as exc:
        raise TraceError(_branch_in_sum_message(exc)) from exc
    except Exception as exc:
        message = _numbers_message(exc)
        if message is None:
            raise
        raise TraceError(message) from exc
    finally:
        if watching:
            _CallWatch.stop()
        _TRACERS.pop()
    tracer.stmts = stmts
    tracer.calls = calls
    check_unbound_fin_bounds(
        name,
        params,
        const_names=tuple(consts.keys()),
        extra_arrays=body_local_types,
        written_arrays=frozenset(stmt.assignee.array for stmt in stmts),
    )
    tracer.binder_records = list(
        dict.fromkeys(binder for run in tracer._done for binder in run.binders)
    )

    if tracer.effects:
        raise TraceError(_effects_message(name, tracer.effects))
    changes = _outside_changes(outside, tracer)
    if changes:
        raise TraceError(_outside_message(name, changes))

    sizes: set[str] = set()
    for _, arrtype in (*params, *body_local_types, *tracer.temporaries.items()):
        if isinstance(arrtype, ArrType):
            sizes |= _free_size_names(arrtype.shape_terms)
    if returns is not None:
        sizes |= _free_size_names([_fin_bound_of(returns)])
    reflected = dict(tracer.reflections.items())
    sizes |= _bound_only_sizes(stmts, {*tracer.params, *reflected})
    if result is not None:
        params.append((result.name, result.type))
    # Parameters written Scratch[...] and body-level `name: Arr[...]` are the
    # kernel's own arrays: no caller passes them, and the term keeps them with
    # the arrays a kernel makes.
    if hasattr(kernel, "_param_scratch"):
        param_scratch = set(kernel._param_scratch)
    else:
        param_scratch = set(getattr(kernel, "scratch", ()) or ())
    made = (
        *((pname, typ) for pname, typ in params if pname in param_scratch),
        *body_local_types,
    )
    params = [(pname, typ) for pname, typ in params if pname not in param_scratch]
    const_pruned = _const_pruned_arrays(
        function,
        params,
        has_consts=bool(consts) or bool(getattr(tracer, "_used_consts", False)),
        stmts=tracer.stmts,
        evaluations=tracer.evaluations,
    )
    term = Term(
        name=name,
        params=tuple(params),
        # the kernel's scratch/body-locals, then the temporaries its body declares
        temporaries=(*made, *tracer.temporaries.items()),
        scratch=tuple(pname for pname, _ in made),
        scoped_temporaries=tuple(tracer.scoped_temporaries.values()),
        sizes=tuple(sorted(sizes - set(all_specs))),
        stmts=tuple(tracer.stmts),
        post=post,
        reflected=tracer.reflections.items(),
        tables=tuple(tracer.tables.items()),
        temporaries_like=tuple(tracer.inherits.items()),
        calls=tuple(tracer.calls),
        set_aside=const_pruned,
        evaluations=tracer.evaluations,
        size_conditions=tuple(tracer.size_conditions),
        result=None if result is None else result.name,
        offsets=explicit_offsets,
        binders=_binders_of(tracer),
        callsites=tuple(
            Callsite(
                labels=(*call.within, call.label),
                kernel=call.callee,
                where=call.where,
                arrays=tuple(
                    (argument.param, argument.array)
                    for argument in call.arguments
                    if argument.array is not None
                ),
            )
            for call in tracer.calls
        ),
    )
    if not tracer.called_with_distinct <= term.distinct_inputs:
        changed = ", ".join(sorted(tracer.called_with_distinct - term.distinct_inputs))
        raise TraceError(
            f"{name} calls a kernel requiring distinct indices from {changed}, "
            "whose values or row layout it writes. Pass a read-only index array "
            "or make the calls separately so the contract checks each input"
        )
    _refuse_written_lengths(term)
    # A read of an array the kernel never wrote is a refuted fact, with the cell.
    validate(term, written=False)
    report_unrolled(name, tracer.most_unrolled, len(term.stmts))
    return term


def _const_pruned_arrays(
    function: Any,
    params: Sequence[tuple[str, Any]],
    *,
    has_consts: bool,
    stmts: Sequence[Stmt],
    evaluations: Sequence[Stmt],
) -> tuple[str, ...]:
    """Array parameters proven unreachable solely due to ``Const`` dead-branch pruning.

    Keeps genuinely unused array parameters on unspecialized kernels (or
    parameters never mentioned anywhere in the body AST) as compile-time errors.
    """
    if not has_consts:
        return ()
    touched: set[str] = set()
    for stmt in (*stmts, *evaluations):
        if stmt.assignee is not None:
            touched.add(stmt.assignee.array)
        for acc in accesses_in((stmt.expr, stmt.guard)):
            touched.add(acc.array)
    untouched = [
        pname
        for pname, ptyp in params
        if isinstance(ptyp, ArrType) and pname not in touched
    ]
    if not untouched:
        return ()
    try:
        import ast
        import textwrap

        src = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return ()
    func_def = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)),
        None,
    )
    if func_def is None:
        return ()
    loaded_in_body: set[str] = set()
    for stmt_node in func_def.body:
        for node in ast.walk(stmt_node):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded_in_body.add(node.id)
    return tuple(pname for pname in untouched if pname in loaded_in_body)


def _run_every_path(
    tracer: Tracer,
    name: str,
    function: Any,
    arguments: Sequence[Any],
    result: SymArr | None,
    annotation: Any,
    kwarguments: Mapping[str, Any] = (),
    *,
    absent_opt_arrays: frozenset[str] | set[str] = (),
) -> None:
    """Run the body once per path through its branches."""
    pending: list[list[bool]] = [[]]
    while pending:
        forced = pending.pop()
        if tracer.runs >= MAX_RUNS:
            raise TraceError(_paths_message(name, tracer))
        tracer.begin_run(forced)
        finished = False
        try:
            if result is None:
                value = function(*arguments, **dict(kwarguments))
                line = None
            else:
                value, line = _returning(function, arguments, kwarguments)
            _returned(tracer, name, function, value, result, line, annotation)
            if tracer.loops:
                # Every loop level is closed by its own iterator raising
                # StopIteration. A level still open once the body has
                # returned means that iterator was abandoned, which only a
                # 'break' or a 'return' inside the loop does.
                raise TraceError(
                    _abandoned_message([loop.iname for loop in tracer.loops])
                )
            finished = True
        except _EmptyPath:
            pass
        except TraceError as exc:
            if getattr(exc, "branch", None) is not None:
                raise
            path = tracer.path_text()
            if not path:
                raise
            refusal = TraceError(f"{exc} (on the branch where {path})")
            refusal.branch = path
            raise refusal from exc
        except SymbolicBoolError:
            raise
        except ValueError as exc:
            # numpy re-raises what a traced value's __bool__ raised, from its
            # own code (numpy.where(c, s, t)), as a ValueError of its own
            # ("setting an array element with a sequence"); the refusal is
            # the cause, and the message that says what to write.
            inner = exc.__cause__
            if not isinstance(inner, TraceError):
                path = tracer.path_text()
                if not path or _numbers_message(exc) is not None:
                    raise
                raise TraceError(_branch_message(name, exc, path)) from exc
            path = tracer.path_text()
            if not path or getattr(inner, "branch", None) is not None:
                raise inner from None
            refusal = TraceError(f"{inner} (on the branch where {path})")
            refusal.branch = path
            raise refusal from inner
        except TypeError as exc:
            if absent_opt_arrays and "NoneType" in str(exc):
                names_str = ", ".join(sorted(absent_opt_arrays))
                raise TraceError(
                    f"{name}: accessed optional array ({names_str}) specialized "
                    "to None without guarding with 'if <param> is not None:' "
                    f"({exc})"
                ) from exc
            path = tracer.path_text()
            if not path or _numbers_message(exc) is not None:
                raise
            raise TraceError(_branch_message(name, exc, path)) from exc
        except Exception as exc:
            path = tracer.path_text()
            if not path or _numbers_message(exc) is not None:
                raise
            raise TraceError(_branch_message(name, exc, path)) from exc
        for position in range(len(forced), len(tracer.answers)):
            pending.append(
                [value for _index, value in tracer.answers[:position]]
                + [not tracer.answers[position][1]]
            )
        tracer.end_run(finished)

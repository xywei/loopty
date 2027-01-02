"""Annotation evaluation, precision refinement, and kernel metadata helpers."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, Annotated, Any

from loopty import _lazy_module
from loopty.ir.quiet import ignored_warnings

if TYPE_CHECKING:
    import numpy as np

    from loopty.ir.term import Term
else:
    np: Any = _lazy_module("numpy", globals(), "np")

_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_contract: Any = _lazy_module("loopty.ir.contract", globals(), "_contract")
_specialize: Any = _lazy_module("loopty.ir.specialize", globals(), "_specialize")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")


def _quiet_hashes() -> Any:
    """Ignore what pymbolic 2025.1 says of itself where typing hashes a lanky name.

    ``typing.Annotated`` keeps its arguments by their hash.
    """
    return ignored_warnings(
        r"Attribute 'init_arg_names' of .* is deprecated", DeprecationWarning
    )


def _annotations(fn: Any) -> dict[str, Any]:
    """Retain finite binders in the postcondition when reading annotations."""
    with _quiet_hashes():
        if (
            "quantified"
            in inspect.signature(_lanky_terms.evaluate_annotations).parameters
        ):
            found = _lanky_terms.evaluate_annotations(fn, quantified=("return",))
        else:
            # The 0.6 reader binds literal domains through a context manager.
            # Give each annotation to that reader once and keep the author's globals.
            from lanky.terms import _binding_literals

            annotations = inspect.get_annotations(fn, eval_str=False)
            if "return" not in annotations or not isinstance(
                annotations["return"], str
            ):
                found = _lanky_terms.evaluate_annotations(fn)
            else:
                view = FunctionType(
                    fn.__code__,
                    fn.__globals__,
                    fn.__name__,
                    fn.__defaults__,
                    fn.__closure__,
                )
                view.__qualname__ = fn.__qualname__
                view.__kwdefaults__ = fn.__kwdefaults__
                view.__annotations__ = {
                    name: a for name, a in annotations.items() if name != "return"
                }
                found = _lanky_terms.evaluate_annotations(view)
                view.__annotations__ = {"return": annotations["return"]}
                with _binding_literals():
                    found.update(_lanky_terms.evaluate_annotations(view))
    return {
        k: (v if k == "return" else _arr.normalize_annotation(v))
        for k, v in found.items()
    }


def _is_annotation_token(value: Any) -> bool:
    """Whether a local variable holds an immutable annotation token value."""
    from typing import Optional as TypingOptional
    from typing import Union as TypingUnion

    from lanky.prelude import FinType, LankyType, SumType
    from lanky.terms import Dim, Var

    from loopty.ir._dim_iter import MultiFin
    from loopty.ir.arr import Ragged, RaggedSpec
    from loopty.ir.domain import Polyhedron, Union, Where
    from loopty.ir.idx import Fin
    from loopty.ir.layout import Layout
    from loopty.ir.specialize import Const

    tokens = (
        Annotated,
        TypingOptional,
        TypingUnion,
        MultiFin,
        _arr.Arr,
        Fin,
        Where,
        Ragged,
        Const,
        Dim,
        _specialize.DType,
    )
    if any(value is tok for tok in tokens):
        return True
    if isinstance(
        value,
        (
            ModuleType,
            MultiFin,
            Var,
            RaggedSpec,
            _specialize.DType,
            _specialize.ConstSpec,
            _arr.ArrSpec,
            FinType,
            LankyType,
            SumType,
            Polyhedron,
            Union,
            Layout,
        ),
    ):
        return True
    return isinstance(value, type) and issubclass(value, np.generic)


def _capture_annotation_locals(fn: Any, frame: Any) -> dict[str, Any]:
    """Capture annotation-level locals from ``frame`` when ``fn`` is defined locally."""
    if frame is None:
        return {}
    fn_globals = getattr(fn, "__globals__", None)
    f_locals = frame.f_locals
    if f_locals is fn_globals:
        return {}
    return {
        name: value
        for name, value in f_locals.items()
        if _is_annotation_token(value)
    }


def _annotation_view(fn: Any, extra_locals: dict[str, Any]) -> Any:
    """Return ``fn`` (or a shallow FunctionType view with ``extra_locals`` merged)."""
    if not extra_locals or not isinstance(fn, FunctionType):
        return fn
    merged = {**fn.__globals__, **extra_locals}
    view = FunctionType(
        fn.__code__, merged, fn.__name__, fn.__defaults__, fn.__closure__
    )
    view.__qualname__ = fn.__qualname__
    view.__kwdefaults__ = fn.__kwdefaults__
    view.__annotations__ = inspect.get_annotations(fn, eval_str=False)
    return view


def _is_real_sort(sort: Any) -> bool:
    """Whether ``sort`` is the exact mathematical ``Real`` sort (not ``Real.exact``)."""
    return getattr(sort, "name", None) == "Real"


def _is_refinable_sort(sort: Any) -> bool:
    """Whether precision lowering refines ``sort``: a real or a complex number."""
    if _specialize.is_complex_sort(sort):
        return True
    if isinstance(sort, _specialize.DType):
        return sort.kind in (None, "floating", "inexact", "real_or_complex", "signed")
    name = getattr(sort, "name", None)
    if name in ("Real", "Real.exact"):
        return True
    if sort is float:
        return True
    if isinstance(sort, np.dtype):
        return sort.kind == "f"
    if isinstance(sort, type) and issubclass(sort, np.floating):
        return True
    return False


def _apply_precision_overrides(
    annotations: Mapping[str, Any],
    overrides: Mapping[str, Any],
    qualname: str,
) -> dict[str, Any]:
    """Apply per-name or wildcard (``'*'``) precision overrides to annotations."""
    wildcard = overrides.get("*")
    out: dict[str, Any] = {}
    for name, ann in annotations.items():
        if name == "return":
            out[name] = ann
            continue
        explicit = overrides.get(name)
        if isinstance(ann, _arr.ArrSpec):
            if explicit is not None:
                if not _is_refinable_sort(ann.dtype):
                    raise TypeError(
                        f"{qualname}: cannot override non-floating array "
                        f"{name!r} (dtype={ann.dtype!r}) to {explicit!r}"
                    )
                out[name] = dataclasses.replace(
                    ann, dtype=_specialize.in_precision(ann.dtype, explicit, name)
                )
            elif wildcard is not None and _is_refinable_sort(ann.dtype):
                out[name] = dataclasses.replace(
                    ann, dtype=_specialize.in_precision(ann.dtype, wildcard, name)
                )
            else:
                out[name] = ann
        else:
            if explicit is not None:
                if not _is_refinable_sort(ann):
                    raise TypeError(
                        f"{qualname}: cannot override non-floating scalar "
                        f"{name!r} (sort={ann!r}) to {explicit!r}"
                    )
                out[name] = _specialize.in_precision(ann, explicit, name)
            elif wildcard is not None and _is_refinable_sort(ann):
                out[name] = _specialize.in_precision(ann, wildcard, name)
            else:
                out[name] = ann
    return out


def _normalize_precision_dtype(spec: Any) -> Any:
    """Resolve a precision name, PrecisionSpec, or NumPy dtype to a scalar type."""
    if isinstance(spec, str):
        norm = spec.strip().lower()
        alias_map: dict[str, Any] = {
            "fp64": np.float64,
            "float64": np.float64,
            "f64": np.float64,
            "double": np.float64,
            "fp32": np.float32,
            "float32": np.float32,
            "f32": np.float32,
            "float": np.float32,
            "single": np.float32,
            "fp16": np.float16,
            "float16": np.float16,
            "f16": np.float16,
            "half": np.float16,
            "fp16_fp32acc": np.float16,
            "bf16": np.float32,
            "bfloat16": np.float32,
            "bf16_fp32acc": np.float32,
            "tf32": np.float32,
            "complex64": np.complex64,
            "c64": np.complex64,
            "complex128": np.complex128,
            "c128": np.complex128,
        }
        if norm in alias_map:
            return alias_map[norm]
    if hasattr(spec, "storage_fmt") and hasattr(spec, "accum_fmt"):
        return _normalize_precision_dtype(spec.storage_fmt)
    return _specialize.normalize_dtype(spec)


def _rewrite_term_accum_dtype(term: Term, accum_dtype: Any) -> Term:
    """Attach explicit ``accum_dtype`` to floating-point sum reductions in ``term``.

    A sum of complex numbers gets the complex dtype of that precision.
    """
    from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.promotion import Promotion
    from loopty.ir.visitor import ExprRewriter

    promotion = Promotion(term)

    def _sum_dtype(body: Any, assignee_name: str) -> Any | None:
        _native, compiled = promotion.types(body)
        if compiled is not None and compiled.kind == "c":
            return _specialize.in_precision(np.complex128, accum_dtype, "the sum")
        return accum_dtype if _body_is_floating(body, assignee_name) else None

    arr_sorts = {
        name: typ.dtype
        for name, typ in (*term.params, *term.temporaries)
        if isinstance(typ, _term.ArrType)
    }
    scalar_sorts = {
        name: typ
        for name, typ in term.params
        if not isinstance(typ, _term.ArrType)
    }

    def _is_float_sort(sort: Any) -> bool:
        # abs(z[i]) of a complex z is floating too
        st = _contract.compiled_storage(sort)
        return st is not None and st.kind in "fc"

    def _body_is_floating(expr: Any, assignee_name: str) -> bool:
        has_float = False
        has_any = False
        stack = [expr]
        while stack:
            node = stack.pop()
            if isinstance(node, _term.Access):
                has_any = True
                if _is_float_sort(arr_sorts.get(node.array)):
                    has_float = True
            elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                node.aggregate, VAR_TYPES
            ):
                has_any = True
                if _is_float_sort(arr_sorts.get(node.aggregate.name)):
                    has_float = True
            elif isinstance(node, _term.Reduction):
                stack.append(node.body)
            elif isinstance(node, VAR_TYPES):
                if node.name in scalar_sorts:
                    has_any = True
                    if _is_float_sort(scalar_sorts[node.name]):
                        has_float = True
            elif isinstance(node, float | np.floating):
                has_any = True
                has_float = True
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif isinstance(node, EXPR_NODE_TYPES):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
        if has_float:
            return True
        if not has_any:
            return _is_float_sort(arr_sorts.get(assignee_name))
        return False

    class _AccumRewriter(ExprRewriter):
        def __init__(self, assignee_name: str) -> None:
            self._assignee = assignee_name

        def visit_Access(self, expr: Any) -> Any:
            return expr

        def visit_Reduction(self, expr: Any) -> Any:
            new_body = self.visit(expr.body)
            kept = (
                _sum_dtype(expr.body, self._assignee)
                if expr.op == "sum" and expr.dtype is None
                else None
            )
            if kept is not None:
                return dataclasses.replace(expr, body=new_body, dtype=kept)
            if new_body is not expr.body:
                return dataclasses.replace(expr, body=new_body)
            return expr

    changed = False
    new_stmts = []
    for stmt in term.stmts:
        mapper = _AccumRewriter(stmt.assignee.array)
        new_expr = mapper.visit(stmt.expr)
        if new_expr is not stmt.expr:
            changed = True
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)
    if not changed:
        return term
    return dataclasses.replace(term, stmts=tuple(new_stmts))


def _has_subscript_store(fn: Any) -> bool:
    """Whether ``fn`` directly executes a subscript write (``arr[...] = ...``)."""
    import dis

    return any(
        ins.opname == "STORE_SUBSCR" for ins in dis.get_instructions(fn.__code__)
    )


def _has_loop_opcode(fn: Any) -> bool:
    """Whether ``fn`` contains a Python loop (``for`` or ``while``)."""
    import dis

    return any(
        ins.opname in ("FOR_ITER", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT")
        for ins in dis.get_instructions(fn.__code__)
    )


def _theorems(uses: Any, owner: str) -> tuple[Any, ...]:
    """The theorems a ``uses=`` argument names, checked to be statements."""
    if uses is None:
        raise TypeError(
            f"uses=None names no claim for {owner}; a program that cites none "
            "leaves uses= out"
        )
    entries = [uses] if _is_statement(uses) or isinstance(uses, str) else list(uses)
    out: list[Any] = []
    for entry in entries:
        if not _is_statement(entry):
            raise TypeError(
                f"uses= of {owner} names claims, which are offered as "
                f"hypotheses by their statements, and {entry!r} states nothing a "
                "program can instantiate; pass the claim itself, as "
                "uses=[scan_monotone]"
            )
        if not any(entry is seen for seen in out):
            out.append(entry)
    return tuple(out)


def _is_statement(entry: Any) -> bool:
    """Whether ``entry`` is a theorem a program can instantiate."""
    return (
        hasattr(entry, "variables")
        and hasattr(entry, "hypotheses")
        and hasattr(entry, "goal")
        and isinstance(getattr(entry, "fact_id", None), str)
    )


def _warn_shadowed(obj: Any) -> None:
    """Warn of a loop or a parameter named like an attribute of the API."""
    from loopty.ir.handles import warn_shadowed

    warn_shadowed(obj)

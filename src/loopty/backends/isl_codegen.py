"""Compile-time ISL set predicate and symbolic integer expression bytecode codegen.

Lowers ISL parameter sets (via ``isl.AstBuild.from_context(...).expr_from_set``)
and pymbolic / ``lanky.ir`` symbolic expressions ONCE at kernel build time into:

1. Compiled Python ``ast.Module`` bytecode callables (zero runtime ``islpy`` or
   recursive ``eval_expr`` overhead even on unseen dynamic sizes).
2. Equivalent C99 boolean expressions (via ISL ``.to_C_str()``) for reuse by
   C99 drivers and AOT bounds checks.

This module performs **zero** heavy top-level imports (``islpy``, ``lanky``,
``pymbolic``, and ``loopy`` are imported lazily inside functions).
"""

from __future__ import annotations

import ast
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import islpy as isl

__all__ = [
    "CompiledPredicate",
    "compile_bool_expr",
    "compile_int_expr",
    "compile_int_tuple",
    "compile_isl_set_predicate",
    "compile_launch_shape",
]


class _UnsupportedAstExpr(Exception):
    """Raised when an ISL or symbolic expression node requires interpreter fallback."""


_COMPILED_BUILTINS: dict[str, Any] = {
    "bool": bool,
    "int": int,
    "min": min,
    "max": max,
    "abs": abs,
}


def _always_true(_sizes: Mapping[str, int]) -> bool:
    return True


def _always_false(_sizes: Mapping[str, int]) -> bool:
    return False


def _size_lookup_ast(name: str) -> ast.Subscript:
    return ast.Subscript(
        value=ast.Name(id="_sizes", ctx=ast.Load()),
        slice=ast.Constant(value=name),
        ctx=ast.Load(),
    )


def _call_builtin_ast(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(
        func=ast.Name(id=name, ctx=ast.Load()),
        args=args,
        keywords=[],
    )


def _compile_py_expr_fn(
    body: ast.expr, *, fn_name: str, filename: str
) -> Callable[[Mapping[str, int]], Any]:
    """Compile a single-expression ``def <fn_name>(_sizes): return <body>`` callable."""
    fn_def = ast.FunctionDef(
        name=fn_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="_sizes")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=body)],
        decorator_list=[],
    )
    mod = ast.Module(body=[fn_def], type_ignores=[])
    ast.fix_missing_locations(mod)
    code = compile(mod, filename, "exec")
    ns: dict[str, Any] = {"__builtins__": _COMPILED_BUILTINS}
    exec(code, ns)  # noqa: S102 - AST built exclusively from ISL/pymbolic/lanky IR
    return ns[fn_name]


def _isl_ast_expr_to_py_ast(
    expr: Any, *, used_params: set[str] | None = None
) -> ast.expr:
    """Lower an ``isl.AstExpr`` tree into an exact Python ``ast.expr``.

    Matches ISL's exact integer arithmetic and Euclidean/floor division
    semantics (``fdiv_q``, ``pdiv_q``, ``pdiv_r``, ``zdiv_r``, ``div``),
    disjunctions, modular congruences, ``min``/``max``, and ``select``/``cond``.
    """
    import islpy as isl

    etype = expr.get_type()
    if etype == isl.ast_expr_type.int:
        return ast.Constant(value=int(expr.get_val().to_python()))
    if etype == isl.ast_expr_type.id:
        name = str(expr.get_id().get_name())
        if used_params is not None:
            used_params.add(name)
        return _size_lookup_ast(name)
    if etype != isl.ast_expr_type.op:
        raise _UnsupportedAstExpr(f"unsupported isl ast_expr_type: {etype}")

    op = expr.get_op_type()
    n_args = expr.get_op_n_arg()
    args = [
        _isl_ast_expr_to_py_ast(expr.get_op_arg(i), used_params=used_params)
        for i in range(n_args)
    ]
    op_t: Any = isl.ast_expr_op_type

    if op in (op_t.and_, op_t.and_then) and n_args >= 1:
        if n_args == 1:
            return _call_builtin_ast("bool", [args[0]])
        return _call_builtin_ast("bool", [ast.BoolOp(op=ast.And(), values=args)])
    if op in (op_t.or_, op_t.or_else) and n_args >= 1:
        if n_args == 1:
            return _call_builtin_ast("bool", [args[0]])
        return _call_builtin_ast("bool", [ast.BoolOp(op=ast.Or(), values=args)])
    if op == op_t.minus and n_args == 1:
        return ast.UnaryOp(op=ast.USub(), operand=args[0])
    if op in (op_t.select, op_t.cond) and n_args == 3:
        return ast.IfExp(test=args[0], body=args[1], orelse=args[2])
    if op == op_t.min and n_args >= 1:
        return args[0] if n_args == 1 else _call_builtin_ast("min", args)
    if op == op_t.max and n_args >= 1:
        return args[0] if n_args == 1 else _call_builtin_ast("max", args)

    if n_args == 2:
        lhs, rhs = args[0], args[1]
        cmp_ops: dict[Any, ast.cmpop] = {
            op_t.eq: ast.Eq(),
            op_t.le: ast.LtE(),
            op_t.lt: ast.Lt(),
            op_t.ge: ast.GtE(),
            op_t.gt: ast.Gt(),
        }
        if op in cmp_ops:
            return ast.Compare(left=lhs, ops=[cmp_ops[op]], comparators=[rhs])
        bin_ops: dict[Any, ast.operator] = {
            op_t.add: ast.Add(),
            op_t.sub: ast.Sub(),
            op_t.mul: ast.Mult(),
            op_t.pdiv_q: ast.FloorDiv(),
            op_t.fdiv_q: ast.FloorDiv(),
            op_t.div: ast.FloorDiv(),
            op_t.pdiv_r: ast.Mod(),
            op_t.zdiv_r: ast.Mod(),
        }
        if op in bin_ops:
            return ast.BinOp(left=lhs, op=bin_ops[op], right=rhs)

    raise _UnsupportedAstExpr(f"unsupported isl ast_expr_op_type: {op} (n={n_args})")


@dataclass(frozen=True)
class CompiledPredicate:
    """An ISL parameter-set membership test compiled to Python bytecode and C99.

    Calling an instance with a ``Mapping[str, int]`` evaluates the compiled
    Python bytecode with zero ``islpy`` calls (unless ``is_fallback`` is True).
    :meth:`to_c_expr` returns the equivalent C99 boolean expression string.
    """

    fn: Callable[[Mapping[str, int]], bool]
    param_names: frozenset[str]
    isl_text: str
    c_expr: str
    is_always_true: bool = False
    is_always_false: bool = False
    is_fallback: bool = False

    def __call__(self, sizes: Mapping[str, int]) -> bool:
        return self.fn(sizes)

    def to_c_expr(self) -> str:
        """Return a C99 boolean expression equivalent to this ISL set predicate."""
        return self.c_expr


def _isl_fallback_predicate(norm: Any) -> Callable[[Mapping[str, int]], bool]:
    """Build a sound live-ISL fallback predicate for exotic AstExpr ops."""
    import islpy as isl

    def _eval(sizes: Mapping[str, int]) -> bool:
        here = norm
        ctx = here.get_ctx()
        for name, value in sizes.items():
            at = norm.find_dim_by_name(isl.dim_type.param, name)
            if at >= 0:
                here = here.fix_val(
                    isl.dim_type.param,
                    at,
                    isl.Val.read_from_str(ctx, str(int(value))),
                )
        return not bool(here.is_empty())

    return _eval


def compile_isl_set_predicate(
    assumed: isl.Set | Any,
    *,
    non_negative_params: bool = True,
) -> CompiledPredicate:
    """Compile an ``isl.Set`` parameter constraint ONCE into Python bytecode + C99.

    Parameters
    ----------
    assumed:
        An ``isl.Set`` (or ``isl.BasicSet``). If it carries set dimensions, it is
        projected onto its parameter space via ``.params()``.
    non_negative_params:
        When ``True`` (the default), assumes all parameters passed at runtime are
        non-negative extents (``p >= 0``), enabling the zero-cost no-op fast path
        when ``extents.is_subset(assumed)`` and simplifying the generated AST and
        C99 expression. Pass ``False`` when negative parameter values may be
        supplied (e.g., signed integer scalars or full-``Z`` oracle checks).
    """
    import islpy as isl

    if isinstance(assumed, isl.BasicSet):
        assumed = isl.Set.from_basic_set(assumed)

    assumed_raw = assumed.params()
    isl_text = str(assumed_raw)
    norm = assumed_raw.coalesce()
    n_params = int(norm.dim(isl.dim_type.param))
    all_param_names = tuple(
        str(norm.get_dim_name(isl.dim_type.param, axis)) for axis in range(n_params)
    )

    if norm.is_empty():
        return CompiledPredicate(
            fn=_always_false,
            param_names=frozenset(),
            isl_text=isl_text,
            c_expr="0",
            is_always_false=True,
        )

    universe = isl.Set.universe(norm.get_space())
    if universe.is_subset(norm):
        return CompiledPredicate(
            fn=_always_true,
            param_names=frozenset(),
            isl_text=isl_text,
            c_expr="1",
            is_always_true=True,
        )

    if non_negative_params and n_params:
        ctx = norm.get_ctx()
        zero = isl.Val.zero(ctx)
        context = universe
        for axis in range(n_params):
            context = context.lower_bound_val(isl.dim_type.param, axis, zero)
        if context.is_subset(norm):
            return CompiledPredicate(
                fn=_always_true,
                param_names=frozenset(),
                isl_text=isl_text,
                c_expr="1",
                is_always_true=True,
            )
        if norm.intersect(context).is_empty():
            return CompiledPredicate(
                fn=_always_false,
                param_names=frozenset(),
                isl_text=isl_text,
                c_expr="0",
                is_always_false=True,
            )
    else:
        context = universe

    build = isl.AstBuild.from_context(context)
    ast_expr = build.expr_from_set(norm)
    c_expr = str(ast_expr.to_C_str())

    if ast_expr.get_type() == isl.ast_expr_type.int:
        truth = bool(int(ast_expr.get_val().to_python()))
        return CompiledPredicate(
            fn=_always_true if truth else _always_false,
            param_names=frozenset(),
            isl_text=isl_text,
            c_expr="1" if truth else "0",
            is_always_true=truth,
            is_always_false=not truth,
        )

    used_params: set[str] = set()
    try:
        body = _isl_ast_expr_to_py_ast(ast_expr, used_params=used_params)
    except _UnsupportedAstExpr:
        return CompiledPredicate(
            fn=_isl_fallback_predicate(norm),
            param_names=frozenset(all_param_names),
            isl_text=isl_text,
            c_expr=c_expr,
            is_fallback=True,
        )

    pred_fn = _compile_py_expr_fn(
        _call_builtin_ast("bool", [body]),
        fn_name="_check_isl_set_compiled",
        filename="<loopty:isl_predicate>",
    )
    return CompiledPredicate(
        fn=pred_fn,
        param_names=frozenset(used_params),
        isl_text=isl_text,
        c_expr=c_expr,
    )


def _node_children(node: Any) -> tuple[Any, ...]:
    raw: Any = node.children
    seq: Any = raw() if callable(raw) else raw
    return tuple(seq)


def _fold_binop(nodes: list[ast.expr], op: ast.operator) -> ast.expr:
    acc = nodes[0]
    for nxt in nodes[1:]:
        acc = ast.BinOp(left=acc, op=op, right=nxt)
    return acc


def _expr_to_py_ast(expr: Any) -> ast.expr:
    """Lower a pymbolic or ``lanky.ir`` expression into a Python ``ast.expr``."""
    from lanky.ir import Abs, Extremum

    from loopty.ir import expr as ex

    abs_cls: Any = Abs
    extremum_cls: Any = Extremum
    node: Any = expr

    if isinstance(node, bool):
        return ast.Constant(value=node)
    if isinstance(node, numbers.Integral):
        return ast.Constant(value=int(node))
    if isinstance(node, numbers.Real):
        return ast.Constant(value=float(node))
    if isinstance(node, ex.VAR_TYPES):
        return _size_lookup_ast(str(node.name))
    nary_specs: tuple[tuple[Any, type[ast.operator], int | None], ...] = (
        (ex.ADD_TYPES, ast.Add, 0),
        (ex.PRODUCT_TYPES, ast.Mult, 1),
        (ex.BITWISE_AND_TYPES, ast.BitAnd, None),
        (ex.BITWISE_OR_TYPES, ast.BitOr, None),
        (ex.BITWISE_XOR_TYPES, ast.BitXor, None),
    )
    for nary_types, nary_op, identity in nary_specs:
        if isinstance(node, nary_types):
            children = [_expr_to_py_ast(c) for c in _node_children(node)]
            if not children:
                if identity is None:
                    raise _UnsupportedAstExpr(f"empty {type(node).__name__}")
                return ast.Constant(value=identity)
            return _fold_binop(children, nary_op())
    div_specs: tuple[tuple[Any, type[ast.operator]], ...] = (
        (ex.FLOORDIV_TYPES, ast.FloorDiv),
        (ex.REMAINDER_TYPES, ast.Mod),
        (ex.QUOTIENT_TYPES, ast.Div),
    )
    for div_types, div_op in div_specs:
        if isinstance(node, div_types):
            return ast.BinOp(
                _expr_to_py_ast(node.numerator),
                div_op(),
                _expr_to_py_ast(node.denominator),
            )
    if isinstance(node, ex.POWER_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.base), ast.Pow(), _expr_to_py_ast(node.exponent)
        )
    if isinstance(node, extremum_cls):
        fn = str(node.function)
        if fn not in ("min", "max") or not node.arguments:
            raise _UnsupportedAstExpr(f"unsupported Extremum: {fn}")
        args = [_expr_to_py_ast(c) for c in node.arguments]
        return args[0] if len(args) == 1 else _call_builtin_ast(fn, args)
    ext_specs: tuple[tuple[Any, str], ...] = (
        (ex.MIN_TYPES, "min"),
        (ex.MAX_TYPES, "max"),
    )
    for ext_types, fn_name in ext_specs:
        if isinstance(node, ext_types):
            args = [_expr_to_py_ast(c) for c in _node_children(node)]
            if not args:
                raise _UnsupportedAstExpr(f"empty {fn_name}")
            return args[0] if len(args) == 1 else _call_builtin_ast(fn_name, args)
    if isinstance(node, ex.IF_TYPES):
        return ast.IfExp(
            _expr_to_py_ast(node.condition),
            _expr_to_py_ast(node.then),
            _expr_to_py_ast(node.else_),
        )
    if isinstance(node, ex.COMPARISON_TYPES):
        cmp_op = {
            "==": ast.Eq, "!=": ast.NotEq, "<": ast.Lt,
            "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE,
        }.get(str(node.operator))
        if cmp_op is None:
            raise _UnsupportedAstExpr(f"unsupported comparison: {node.operator}")
        return ast.Compare(
            _expr_to_py_ast(node.left), [cmp_op()], [_expr_to_py_ast(node.right)]
        )
    if isinstance(node, ex.LOGICAL_AND_TYPES):
        return ast.BoolOp(ast.And(), [_expr_to_py_ast(c) for c in _node_children(node)])
    if isinstance(node, ex.LOGICAL_OR_TYPES):
        return ast.BoolOp(ast.Or(), [_expr_to_py_ast(c) for c in _node_children(node)])
    if isinstance(node, ex.LOGICAL_NOT_TYPES):
        return ast.UnaryOp(ast.Not(), _expr_to_py_ast(node.child))
    if isinstance(node, ex.LEFT_SHIFT_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.shiftee), ast.LShift(), _expr_to_py_ast(node.shift)
        )
    if isinstance(node, ex.RIGHT_SHIFT_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.shiftee), ast.RShift(), _expr_to_py_ast(node.shift)
        )
    if isinstance(node, ex.BITWISE_NOT_TYPES):
        return ast.UnaryOp(ast.Invert(), _expr_to_py_ast(node.child))
    if isinstance(node, abs_cls):
        return _call_builtin_ast("abs", [_expr_to_py_ast(node.operand)])
    if isinstance(node, ex.CALL_TYPES) and isinstance(node.function, ex.VAR_TYPES):
        fn_name = str(node.function.name)
        raw_params: Any = getattr(node, "parameters", None)
        if raw_params is None:
            raw_params = getattr(node, "arguments", ())
        call_args = [_expr_to_py_ast(c) for c in (raw_params or ())]
        if fn_name == "abs" and len(call_args) == 1:
            return _call_builtin_ast("abs", call_args)
        if fn_name in ("min", "max") and call_args:
            return (
                call_args[0]
                if len(call_args) == 1
                else _call_builtin_ast(fn_name, call_args)
            )
    raise _UnsupportedAstExpr(f"unsupported expression node: {type(node).__name__}")


def _eval_int_fallback(expr: Any, sizes: Mapping[str, int]) -> int:
    from loopty.ir.expr import eval_expr

    return int(eval_expr(expr, dict(sizes)))


def _eval_bool_fallback(expr: Any, sizes: Mapping[str, int]) -> bool:
    from loopty.ir.expr import eval_expr

    return bool(eval_expr(expr, dict(sizes)))


def compile_int_expr(
    expr: Any,
    param_names: Sequence[str] = (),
    *,
    fn_name: str = "_int_expr_compiled",
) -> Callable[[Mapping[str, int]], int]:
    """Compile a pymbolic / ``lanky.ir`` integer expression into Python bytecode.

    Returns a fast callable taking ``sizes: Mapping[str, int]`` and returning
    ``int``. Falls back to :func:`loopty.ir.expr.eval_expr` only for unsupported
    exotic expression nodes.
    """
    _ = param_names  # accepted for API clarity and caller documentation
    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        const_val = int(expr)

        def _const(_sizes: Mapping[str, int]) -> int:
            return const_val

        return _const

    try:
        body = _expr_to_py_ast(expr)
    except _UnsupportedAstExpr:
        return lambda sizes: _eval_int_fallback(expr, sizes)

    if isinstance(body, ast.Subscript) and isinstance(body.slice, ast.Constant):
        key = str(body.slice.value)

        def _lookup(sizes: Mapping[str, int]) -> int:
            return int(sizes[key])

        return _lookup

    return _compile_py_expr_fn(
        _call_builtin_ast("int", [body]),
        fn_name=fn_name,
        filename=f"<loopty:{fn_name}>",
    )


def compile_bool_expr(
    expr: Any,
    param_names: Sequence[str] = (),
    *,
    fn_name: str = "_bool_expr_compiled",
) -> Callable[[Mapping[str, int]], bool]:
    """Compile a pymbolic / ``lanky.ir`` boolean expression into Python bytecode."""
    _ = param_names
    if isinstance(expr, bool):
        return _always_true if expr else _always_false

    try:
        body = _expr_to_py_ast(expr)
    except _UnsupportedAstExpr:
        return lambda sizes: _eval_bool_fallback(expr, sizes)

    return _compile_py_expr_fn(
        _call_builtin_ast("bool", [body]),
        fn_name=fn_name,
        filename=f"<loopty:{fn_name}>",
    )


def compile_int_tuple(
    exprs: Sequence[Any], *, fn_name: str = "_int_tuple_compiled"
) -> Callable[[Mapping[str, int]], tuple[int, ...]]:
    """Compile a sequence of symbolic integer expressions into one Python callable."""
    expr_tuple = tuple(exprs)
    if all(
        isinstance(e, numbers.Integral) and not isinstance(e, bool) for e in expr_tuple
    ):
        const_tuple = tuple(int(e) for e in expr_tuple)

        def _const_tuple(_sizes: Mapping[str, int]) -> tuple[int, ...]:
            return const_tuple

        return _const_tuple

    try:
        elts: list[ast.expr] = [
            _call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in expr_tuple
        ]
        body = ast.Tuple(elts=elts, ctx=ast.Load())
        return _compile_py_expr_fn(
            body, fn_name=fn_name, filename=f"<loopty:{fn_name}>"
        )
    except _UnsupportedAstExpr:
        return lambda sizes: tuple(_eval_int_fallback(e, sizes) for e in expr_tuple)


def compile_launch_shape(
    gsize: Sequence[Any], lsize: Sequence[Any]
) -> Callable[[Mapping[str, int]], tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Compile ``(grid, block)`` symbolic expressions ONCE into a Python callable."""
    g_tuple_in = tuple(gsize)
    l_tuple_in = tuple(lsize)
    g_padded = g_tuple_in + (1,) * max(0, 3 - len(g_tuple_in))
    l_padded = l_tuple_in + (1,) * max(0, 3 - len(l_tuple_in))
    try:
        g_tuple = ast.Tuple(
            elts=[_call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in g_padded[:3]],
            ctx=ast.Load(),
        )
        l_tuple = ast.Tuple(
            elts=[_call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in l_padded[:3]],
            ctx=ast.Load(),
        )
        body = ast.Tuple(elts=[g_tuple, l_tuple], ctx=ast.Load())
        return _compile_py_expr_fn(
            body, fn_name="_launch_shape_compiled", filename="<loopty:launch_shape>"
        )
    except _UnsupportedAstExpr:

        def _fallback(
            sizes: Mapping[str, int],
        ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
            g = tuple(_eval_int_fallback(e, sizes) for e in g_tuple_in)
            g = g + (1,) * (3 - len(g))
            bl = tuple(_eval_int_fallback(e, sizes) for e in l_tuple_in)
            bl = bl + (1,) * (3 - len(bl))
            return (g[0], g[1], g[2]), (bl[0], bl[1], bl[2])

        return _fallback

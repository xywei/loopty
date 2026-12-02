"""Translate array expressions to inspectable Loopty programs.

An array function takes its namespace as a first argument and runs eagerly with
NumPy. Pass it to :func:`program_source` to trace the same function with pytato.
"""

from __future__ import annotations

import inspect
import keyword
import math
import string
import sys
from pathlib import Path

import numpy as np
import pymbolic.primitives as prim


def _identifier(name):
    if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"{name!r} is not a Python identifier")
    return name


def _dtype_name(value):
    dtype = np.dtype(value)
    if (
        not dtype.isnative
        or dtype.kind not in "biuf"
        or dtype.kind == "f"
        and dtype.itemsize not in (4, 8)
        or dtype.itemsize not in (1, 2, 4, 8)
    ):
        raise TypeError(f"unsupported array expression dtype {dtype}")
    return "np.bool_" if dtype.kind == "b" else f"np.{dtype.name}"


def scalar_cast(dtype, value):
    """Preserve a generated array expression's NumPy conversion when tracing."""
    from lanky.terms import Call, Var

    from loopty.contract import conversion_name, convert_scalar

    dtype = np.dtype(dtype)
    if isinstance(value, prim.ExpressionNode):
        return Call(Var(conversion_name(dtype)), (value,))
    return convert_scalar(dtype, value)


def gather_index(value, extent):
    """Normalize a NumPy gather index once, leaving invalid indices outside."""
    # Advanced integer arrays are read as signed platform indices by NumPy.
    # Thus an array containing uint64's maximum selects -1 on 64-bit hosts.
    index = scalar_cast(np.intp, value)
    if isinstance(index, prim.ExpressionNode):
        return prim.If(prim.Comparison(index, "<", 0), index + extent, index)
    index = int(index)
    return index + extent if index < 0 else index


def _shape(array):
    from pytato import SizeParam

    extents = []
    for size in array.shape:
        if isinstance(size, SizeParam):
            extents.append(_identifier(size.name))
        elif isinstance(size, int | np.integer) and size >= 0:
            extents.append(int(size))
        else:
            raise TypeError(
                "array translation needs finite extents or named size parameters"
            )
    # A rank-zero value occupies one cell in the generated program.
    return tuple(extents) or (1,)


def _annotation(array, positive=None):
    positive = positive or {}
    axes = ", ".join(f"Fin[{positive.get(n, n)}]" for n in _shape(array))
    return f"Arr[{axes}, {_dtype_name(array.dtype)}]"


def _named_extents(arrays):
    sizes = {}
    for name, array in arrays:
        for index, extent in enumerate(_shape(array)):
            if isinstance(extent, str):
                sizes.setdefault(extent, f"{name}.dense_extent({index})")
    return sizes


def _reduction_extent(lo, hi, sizes):
    if lo == 0:
        if isinstance(hi, int | np.integer):
            return str(int(hi))
        if isinstance(hi, prim.Variable) and hi.name in sizes:
            return sizes[hi.name]
    raise TypeError("a reduction needs zero-based concrete or named bounds")


def _expression(expr, bindings, indices, sizes):
    from pytato.reductions import SumReductionOperation
    from pytato.scalar_expr import Reduce, TypeCast

    def read(value):
        return _expression(value, bindings, indices, sizes)

    if isinstance(expr, bool | int | float | np.number | np.bool_):
        if not math.isfinite(expr):
            raise TypeError("nonfinite array expression literal")
        if isinstance(expr, np.generic):
            return f"{_dtype_name(expr.dtype)}({expr.item()!r})"
        return repr(expr)
    if isinstance(expr, TypeCast):
        return f"scalar_cast({_dtype_name(expr.dtype)}, {read(expr.inner_expr)})"
    if isinstance(expr, prim.Variable):
        if expr.name in indices:
            return indices[expr.name]
        if expr.name in sizes:
            return sizes[expr.name]
        return f"{bindings[expr.name]}[0]"
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        coords = ", ".join(read(i) for i in expr.index_tuple) or "0"
        return f"{bindings[expr.aggregate.name]}[{coords}]"
    if isinstance(expr, prim.Sum):
        value = read(expr.children[0])
        for child in expr.children[1:]:
            if isinstance(child, prim.Product) and child.children[0] == -1:
                value += " - " + read(prim.flattened_product(child.children[1:]))
            else:
                value += " + " + read(child)
        return "(" + value + ")"
    if isinstance(expr, prim.Product):
        if expr.children[0] == -1:
            return "(-" + read(prim.flattened_product(expr.children[1:])) + ")"
        return "(" + " * ".join(map(read, expr.children)) + ")"
    for cls, symbol in [
        (prim.Quotient, "/"),
        (prim.FloorDiv, "//"),
        (prim.Remainder, "%"),
    ]:
        if isinstance(expr, cls):
            return f"({read(expr.numerator)} {symbol} {read(expr.denominator)})"
    if isinstance(expr, prim.Power):
        return f"({read(expr.base)} ** {read(expr.exponent)})"
    if isinstance(expr, prim.Comparison) and expr.operator in {
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
    }:
        return f"({read(expr.left)} {expr.operator} {read(expr.right)})"
    if isinstance(expr, prim.If):
        return f"({read(expr.then)} if {read(expr.condition)} else {read(expr.else_)})"
    if isinstance(expr, prim.Call) and isinstance(expr.function, prim.Variable):
        name = expr.function.name.removeprefix("pytato.c99.")
        if name in {"sin", "cos", "exp", "log", "sqrt"}:
            return f"lm.{name}({', '.join(map(read, expr.parameters))})"
    if isinstance(expr, Reduce) and isinstance(expr.op, SumReductionOperation):
        inner = dict(indices)
        loops = []
        for name, (lo, hi) in expr.bounds.items():
            extent = _reduction_extent(lo, hi, sizes)
            var = f"reduce_axis_{len(inner)}"
            inner[name] = var
            loops.append(f" for {var} in Fin[{extent}]")
        summand = _expression(expr.inner_expr, bindings, inner, sizes)
        return f"reduce_sum({summand}{''.join(loops)})"
    raise TypeError(f"unsupported array expression {type(expr).__name__}")


def _gather(node, access, bindings, indices, sizes):
    from pytato import Array

    # Pytato deliberately gives out-of-range gathers unspecified behavior and
    # may lower them modulo the full axis. NumPy wraps a negative index once.
    keys = []
    for value, key, size in zip(
        node.indices, access.index_tuple, node.array.shape, strict=True
    ):
        if isinstance(value, Array):
            if value.dtype.kind not in "iu" or not isinstance(size, int | np.integer):
                raise TypeError("a gather needs an integer array and a concrete axis")
            if isinstance(key, prim.Remainder):
                key = key.numerator
            index = _expression(key, bindings, indices, sizes)
            keys.append(f"gather_index({index}, {int(size)})")
        else:
            if isinstance(value, int | np.integer) and isinstance(
                size, int | np.integer
            ):
                if not -int(size) <= int(value) < int(size):
                    raise IndexError(
                        f"index {value} out of bounds for axis of size {size}"
                    )
            keys.append(_expression(key, bindings, indices, sizes))
    return f"{bindings[access.aggregate.name]}[{', '.join(keys)}]"


def _maximum(expr, bindings, indices, sizes, output):
    """Use the next maximum on equality, and keep the first observed NaN."""
    first = dict(indices)
    inner = dict(indices)
    loops = []
    for name, (lo, hi) in expr.bounds.items():
        if isinstance(hi, int | np.integer) and hi <= 0:
            raise ValueError("maximum requires a nonempty reduction axis")
        extent = _reduction_extent(lo, hi, sizes)
        axis = f"reduce_axis_{len(inner)}"
        first[name] = "0"
        inner[name] = axis
        loops.append(f"for {axis} in Fin[{extent}]:")
    indent = "        "
    lines = [
        f"{indent}{output} = {_expression(expr.inner_expr, bindings, first, sizes)}"
    ]
    for loop in loops:
        lines.append(indent + loop)
        indent += "    "
    value = _expression(expr.inner_expr, bindings, inner, sizes)
    lines.append(f"{indent}value = {value}")
    lines.append(
        f"{indent}{output} = value if value >= {output} or value != value else {output}"
    )
    return lines


def _trace_function(function, namespace, inputs, array_type):
    """Observe returned array operations and the names bound by this invocation."""
    locations = {}
    names = {}
    previous = sys.getprofile()
    if previous is not None and not callable(previous):
        return function(namespace, **inputs), locations, names
    frame = None

    def record(current, event, arg):
        nonlocal frame
        if previous is not None:
            previous(current, event, arg)
        if event == "call" and frame is None and current.f_code is function.__code__:
            frame = current
        if event != "return" or frame is None:
            return
        if current.f_back is frame and isinstance(arg, array_type):
            locations.setdefault(arg, frame.f_lineno)
        if current is frame:
            for name, value in current.f_locals.items():
                if isinstance(value, array_type) and name not in inputs:
                    names.setdefault(value, name)
            if isinstance(arg, array_type):
                locations.setdefault(arg, current.f_lineno)
            frame = None

    try:
        sys.setprofile(record)
        result = function(namespace, **inputs)
    finally:
        sys.setprofile(previous)
    return result, locations, names


def program_source(function, /, **examples):
    """Generate Python defining a checked program with one output named result.

    Array arguments specialize the shapes and dtypes. Inputs and the result are
    distinct buffers. A scalar input or result is passed as a length-one array.
    Each shared pytato node is materialized once, including intermediate dtype
    conversions. The source can be saved and used with the ordinary Loopty CLI.
    """
    import pytato as pt
    from pytato.array import (
        AdvancedIndexInContiguousAxes,
        AdvancedIndexInNoncontiguousAxes,
    )
    from pytato.reductions import MaxReductionOperation
    from pytato.scalar_expr import Reduce
    from pytato.transform.lower_to_index_lambda import to_index_lambda

    name = _identifier(function.__name__)
    reserved = {
        "result",
        "np",
        "lm",
        "Arr",
        "Fin",
        "reduce_sum",
        "program",
        "kernel",
        "scalar_cast",
        "gather_index",
    }
    occupied = {name, *examples}
    if len(occupied) != len(examples) + 1 or any(
        _identifier(key) in reserved or key.startswith("array_node_")
        for key in occupied
    ):
        raise ValueError("array program names collide with generated declarations")
    inputs = {
        key: value
        if isinstance(value, pt.Placeholder)
        else pt.make_placeholder(
            key, shape=np.shape(value), dtype=np.asarray(value).dtype
        )
        for key, value in examples.items()
    }
    symbols = {
        n for value in inputs.values() for n in _shape(value) if isinstance(n, str)
    }
    if symbols & (occupied | reserved) or any(
        n.startswith("array_node_") for n in symbols
    ):
        raise ValueError("a size parameter collides with a program declaration")
    extents = _named_extents(inputs.items())

    def axis_reduction(value, axis, kind):
        # Pytato's einsum lowering already represents symbolic bounds as public
        # SizeParam bindings. Reuse it when its sum/amax wrappers require a
        # concrete size. The max then uses the same bounds with its own operator.
        if value.ndim == 0 and isinstance(axis, int | np.integer) and axis in (-1, 0):
            return value
        axes = (
            tuple(range(value.ndim))
            if axis is None
            else np.lib.array_utils.normalize_axis_tuple(axis, value.ndim)
        )
        if not axes:
            return value
        if all(isinstance(value.shape[i], int | np.integer) for i in axes):
            reduction = pt.sum if kind == "sum" else pt.amax
            return reduction(value, axis=axes)
        if kind == "max" and any(
            isinstance(value.shape[i], int | np.integer) and value.shape[i] == 0
            for i in axes
        ):
            raise ValueError("maximum requires a nonempty reduction axis")
        labels = string.ascii_letters[: value.ndim]
        if value.ndim > len(labels):
            raise ValueError("an array reduction supports at most 52 axes")
        kept = "".join(label for i, label in enumerate(labels) if i not in axes)
        node = to_index_lambda(pt.einsum(f"{labels}->{kept}", value))
        if kind == "sum":
            return node
        return node.copy(
            expr=Reduce(node.expr.inner_expr, MaxReductionOperation(), node.expr.bounds)
        )

    class Namespace:
        @staticmethod
        def max(value, axis=None, **kwargs):
            if kwargs:
                return pt.amax(value, axis=axis, **kwargs)
            return axis_reduction(value, axis, "max")

        @staticmethod
        def sum(value, axis=None, dtype=None, **kwargs):
            # NumPy promotes small integers and booleans to the native-width
            # integer accumulator. Pytato's default keeps the element dtype.
            accumulator = np.sum(np.empty(0, dtype=value.dtype), dtype=dtype).dtype
            if accumulator != value.dtype:
                value = value.astype(accumulator)
            if kwargs:
                return pt.sum(value, axis=axis, **kwargs)
            return axis_reduction(value, axis, "sum")

        def __getattr__(self, key):
            return getattr(pt, key)

    namespace = Namespace()
    inspect.signature(function).bind(namespace, **inputs)
    root, locations, local_names = _trace_function(
        function, namespace, inputs, pt.Array
    )
    if not isinstance(root, pt.Array):
        raise TypeError("the array function must return one array")
    code = [
        "from __future__ import annotations",
        "import numpy as np",
        "from loopty import Arr, Fin, kernel, program, reduce_sum",
        "from loopty import math as lm",
        "from loopty.xp import gather_index, scalar_cast",
        "",
    ]
    values = {value: key for key, value in inputs.items()}
    steps = []

    def visit(node):
        if node in values and node is not root:
            return values[node]
        expr = None
        arguments = {}
        size_symbols = {}
        if node in values:
            # The function returned one input: preserve the copy into result.
            deps = [node]
        else:
            index_lambda = to_index_lambda(node)
            expr = index_lambda.expr
            array_bindings = {}
            for key, item in sorted(index_lambda.bindings.items()):
                if isinstance(item, pt.SizeParam):
                    size_symbols[key] = item.name
                else:
                    array_bindings[key] = item
            deps = list(dict.fromkeys(array_bindings.values()))
            for dep in deps:
                visit(dep)
            dep_names = {dep: f"arg_{i}" for i, dep in enumerate(deps)}
            arguments = {key: dep_names[item] for key, item in array_bindings.items()}
        label = f"array_node_{len(steps)}"
        variable = local_names.get(node)
        if (
            variable
            and variable.isascii()
            and variable not in occupied | reserved | symbols
            and f"{variable}_kernel" not in occupied | reserved | symbols
            and not variable.startswith("array_node_")
        ):
            label = variable
            occupied.update((variable, f"{variable}_kernel"))
        target = "result" if node is root else label
        if node in locations:
            filename = Path(function.__code__.co_filename).name
            code.append(f"# {name}.{label} at {filename!r} line {locations[node]}")
        # A Nat plus one makes the seed read at zero valid at every accepted
        # size, including calls with no output rows. NumPy refuses a max of an
        # empty axis even when no row would run.
        positive = {}
        if isinstance(expr, Reduce) and isinstance(expr.op, MaxReductionOperation):
            for _lo, hi in expr.bounds.values():
                if isinstance(hi, prim.Variable) and hi.name in size_symbols:
                    dim = size_symbols[hi.name]
                    positive[dim] = f"array_node_{dim}_minus_one + 1"
        args = [f"arg_{i}: {_annotation(dep, positive)}" for i, dep in enumerate(deps)]
        args.append(f"out: {_annotation(node, positive)}")
        code.extend(["@kernel", f"def {label}_kernel({', '.join(args)}):"])
        axes = [f"axis_{i}" for i in range(len(_shape(node)))]
        indices = {f"_{i}": axis for i, axis in enumerate(axes)}
        keys = ", ".join(axes)
        code.append(f"    for {keys} in out.dom:")
        if expr is None:
            code.append(f"        out[{keys}] = arg_0[{keys}]")
        else:
            named = _named_extents(
                [(f"arg_{i}", dep) for i, dep in enumerate(deps)] + [("out", node)]
            )
            sizes = {key: named[dimension] for key, dimension in size_symbols.items()}
            if isinstance(expr, Reduce) and isinstance(expr.op, MaxReductionOperation):
                code.extend(_maximum(expr, arguments, indices, sizes, f"out[{keys}]"))
            else:
                if isinstance(
                    node,
                    (AdvancedIndexInContiguousAxes, AdvancedIndexInNoncontiguousAxes),
                ):
                    value = _gather(node, expr, arguments, indices, sizes)
                else:
                    value = _expression(expr, arguments, indices, sizes)
                code.append(f"        out[{keys}] = {value}")
        code.append("")
        steps.append((label, target, node, [values[dep] for dep in deps]))
        values[node] = target
        return target

    visit(root)
    args = [f"{key}: {_annotation(value)}" for key, value in inputs.items()]
    code.extend(
        [
            "@program",
            f"def {name}({', '.join([*args, f'result: {_annotation(root)}'])}):",
        ]
    )
    for label, target, node, sources in steps:
        if target != "result":
            dims = []
            for axis in _shape(node):
                if isinstance(axis, str) and axis not in extents:
                    raise TypeError(
                        f"temporary size {axis} needs a matching input extent"
                    )
                dims.append(extents.get(axis, str(axis)))
            shape = "(" + ", ".join(dims) + ",)"
            dtype = _dtype_name(node.dtype)
            code.append(f"    {target} = Arr.zeros({shape}, dtype={dtype})")
        code.append(f"    {label}_kernel({', '.join([*sources, target])})")
    return "\n".join(code) + "\n"

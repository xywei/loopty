"""Translate concrete-shape array expressions to inspectable Loopty programs.

An array function takes its namespace as a first argument and runs eagerly with
NumPy. Pass it to :func:`program_source` to trace the same function with pytato.
"""

from __future__ import annotations

import inspect
import keyword
import linecache
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pymbolic.primitives as prim

from loopty.library import refuse_in_array_function
from loopty.math import _PUBLIC_NAME, FUNCTIONS

# Integer repeated multiplication (ipow) has no NumPy namespace equivalent, and
# neither have the C library's erf and erfc, which an array function reaches
# through scipy rather than numpy.
_MATH = {
    _PUBLIC_NAME.get(name, name)
    for name in FUNCTIONS
    if name != "ipow" and hasattr(np, _PUBLIC_NAME.get(name, name))
}


def _math_call(name, *operands):
    import pytato as pt
    from constantdict import constantdict
    from pytato.utils import (
        get_shape_after_broadcasting,
        update_bindings_and_get_broadcasted_expr,
    )

    operation = getattr(np, name)
    if not any(isinstance(x, pt.Array) for x in operands):
        return operation(*operands)
    # Select NumPy's dtype with the original distinction between arrays,
    # zero-dimensional arrays and weak Python scalars.
    samples = [
        np.ones((1,) if x.shape else (), dtype=x.dtype)
        if isinstance(x, pt.Array)
        else x
        for x in operands
    ]
    dtype = operation(*samples).dtype
    _dtype_name(dtype)
    shape = get_shape_after_broadcasting(operands)
    bindings = {}
    arguments = tuple(
        update_bindings_and_get_broadcasted_expr(x, f"in_{i}", bindings, shape)
        for i, x in enumerate(operands)
    )
    if name in ("fmin", "fmax"):
        left, right = arguments
        better = "<" if name == "fmin" else ">"
        # On a tie NumPy chooses the right operand, even for signed zero.
        expression = prim.If(
            prim.Comparison(right, "!=", right),
            left,
            prim.If(prim.Comparison(left, better, right), left, right),
        )
    elif name in ("real", "conj") or name in ("floor", "ceil") and dtype.kind in "iub":
        expression = arguments[0]
    elif name == "imag":
        expression = 0
    elif name in ("power", "pow"):
        expression = prim.Power(*arguments)
    else:
        expression = prim.Call(prim.Variable(f"loopty.math.{name}"), arguments)
    return pt.IndexLambda(
        shape,
        dtype,
        expression,
        constantdict(bindings),
        constantdict(),
        axes=tuple(pt.Axis(frozenset()) for _ in shape),
        tags=frozenset(),
    )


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


def _annotation(array):
    axes = ", ".join(f"Fin[{n}]" for n in _shape(array))
    return f"Arr[{axes}, {_dtype_name(array.dtype)}]"


def _expression(expr, bindings, indices):
    from pytato.reductions import SumReductionOperation
    from pytato.scalar_expr import Reduce, TypeCast

    def read(value):
        return _expression(value, bindings, indices)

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
        name = expr.function.name.removeprefix("loopty.math.").removeprefix(
            "pytato.c99."
        )
        name = _PUBLIC_NAME.get(name, name)
        if name in _MATH:
            return f"lm.{name}({', '.join(map(read, expr.parameters))})"
    if isinstance(expr, Reduce) and isinstance(expr.op, SumReductionOperation):
        inner = dict(indices)
        loops = []
        for name, (lo, hi) in expr.bounds.items():
            if lo != 0 or not isinstance(hi, int | np.integer):
                raise TypeError("a reduction needs concrete zero-based bounds")
            var = f"reduce_axis_{len(inner)}"
            inner[name] = var
            loops.append(f" for {var} in Fin[{int(hi)}]")
        summand = _expression(expr.inner_expr, bindings, inner)
        return f"reduce_sum({summand}{''.join(loops)})"
    raise TypeError(f"unsupported array expression {type(expr).__name__}")


def _gather(node, access, bindings, indices):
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
            keys.append(
                f"gather_index({_expression(key, bindings, indices)}, {int(size)})"
            )
        else:
            if isinstance(value, int | np.integer) and isinstance(
                size, int | np.integer
            ):
                if not -int(size) <= int(value) < int(size):
                    raise IndexError(
                        f"index {value} out of bounds for axis of size {size}"
                    )
            keys.append(_expression(key, bindings, indices))
    return f"{bindings[access.aggregate.name]}[{', '.join(keys)}]"


def _maximum(expr, bindings, indices, output):
    """Use the next maximum on equality, and keep the first observed NaN."""
    first = dict(indices)
    inner = dict(indices)
    loops = []
    for name, (lo, hi) in expr.bounds.items():
        if lo != 0 or not isinstance(hi, int | np.integer) or hi <= 0:
            raise ValueError("maximum requires a nonempty concrete reduction axis")
        axis = f"reduce_axis_{len(inner)}"
        first[name] = "0"
        inner[name] = axis
        loops.append(f"for {axis} in Fin[{int(hi)}]:")
    indent = "        "
    lines = [f"{indent}{output} = {_expression(expr.inner_expr, bindings, first)}"]
    for loop in loops:
        lines.append(indent + loop)
        indent += "    "
    value = _expression(expr.inner_expr, bindings, inner)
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
    extents = {
        shape[0]: f"{key}.dom.size"
        for key, value in inputs.items()
        if (shape := _shape(value)) and isinstance(shape[0], str)
    }

    class Namespace:
        max = staticmethod(pt.amax)

        @staticmethod
        def sum(value, axis=None, dtype=None, **kwargs):
            # NumPy promotes small integers and booleans to the native-width
            # integer accumulator. Pytato's default keeps the element dtype.
            accumulator = np.sum(np.empty(0, dtype=value.dtype), dtype=dtype).dtype
            if accumulator != value.dtype:
                value = value.astype(accumulator)
            return pt.sum(value, axis=axis, **kwargs)

        def __getattr__(self, key):
            if key in _MATH or key == "power":
                return partial(_math_call, key)
            refuse_in_array_function(key)  # a function of a target's library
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
        if node in values:
            # The function returned one input: preserve the copy into result.
            deps = [node]
            bindings = {}
        else:
            index_lambda = to_index_lambda(node)
            bindings = {
                key: visit(value)
                for key, value in sorted(index_lambda.bindings.items())
            }
            deps = list(dict.fromkeys(index_lambda.bindings.values()))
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
            line = locations[node]
            original = linecache.getline(function.__code__.co_filename, line).strip()
            code.append(f"# {name}.{label} at {filename!r} line {line}: {original}")
        args = [f"arg_{i}: {_annotation(dep)}" for i, dep in enumerate(deps)]
        args.append(f"out: {_annotation(node)}")
        code.extend(["@kernel", f"def {label}_kernel({', '.join(args)}):"])
        axes = [f"axis_{i}" for i in range(len(_shape(node)))]
        indices = {f"_{i}": axis for i, axis in enumerate(axes)}
        keys = ", ".join(axes)
        code.append(f"    for {keys} in out.dom:")
        if node in values:
            code.append(f"        out[{keys}] = arg_0[{keys}]")
        else:
            dep_names = {values[dep]: f"arg_{i}" for i, dep in enumerate(deps)}
            arguments = {key: dep_names[value] for key, value in bindings.items()}
            expr = index_lambda.expr
            if isinstance(expr, Reduce) and isinstance(expr.op, MaxReductionOperation):
                code.extend(_maximum(expr, arguments, indices, f"out[{keys}]"))
            else:
                if isinstance(
                    node,
                    (AdvancedIndexInContiguousAxes, AdvancedIndexInNoncontiguousAxes),
                ):
                    value = _gather(node, expr, arguments, indices)
                else:
                    value = _expression(expr, arguments, indices)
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
                        f"temporary size {axis} needs an input with that leading extent"
                    )
                dims.append(extents.get(axis, str(axis)))
            shape = "(" + ", ".join(dims) + ",)"
            dtype = _dtype_name(node.dtype)
            code.append(f"    {target} = Arr.zeros({shape}, dtype={dtype})")
        code.append(f"    {label}_kernel({', '.join([*sources, target])})")
    return "\n".join(code) + "\n"

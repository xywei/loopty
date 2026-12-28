"""Translate array expressions to inspectable Loopty programs."""

from __future__ import annotations

import inspect
import keyword
import linecache
import math
import string
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pymbolic.primitives as prim

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.library import refuse_in_array_function
from loopty.math import _PUBLIC_NAME, FUNCTIONS

# Integer repeated multiplication (ipow) has no NumPy namespace equivalent, and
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

    from loopty.ir.contract import conversion_name, convert_scalar

    dtype = np.dtype(dtype)
    if isinstance(value, EXPR_NODE_TYPES):
        return Call(Var(conversion_name(dtype)), (value,))
    return convert_scalar(dtype, value)


def gather_index(value, extent):
    """Normalize a NumPy gather index once, leaving invalid indices outside."""
    # Advanced integer arrays are read as signed platform indices by NumPy.
    # Thus an array containing uint64's maximum selects -1 on 64-bit hosts.
    index = scalar_cast(np.intp, value)
    if isinstance(index, EXPR_NODE_TYPES):
        from lanky.ir import Comparison

        from loopty.ir.expr import Select

        return Select(Comparison(index, "<", 0), index + extent, index)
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


def _annotation(array, nonempty=None):
    nonempty = nonempty or {}
    axes = ", ".join(f"Fin[{nonempty.get(n, n)}]" for n in _shape(array))
    return f"Arr[{axes}, {_dtype_name(array.dtype)}]"


def _named_extents(arrays):
    """Where each named size can be read: ``{"cols": "u.shape[1]"}``."""
    extents = {}
    for name, array in arrays:
        for axis, extent in enumerate(_shape(array)):
            if isinstance(extent, str):
                extents.setdefault(extent, f"{name}.shape[{axis}]")
    return extents


def _reduction_extent(bounds, sizes):
    low, high = bounds
    if low == 0:
        if isinstance(high, int | np.integer):
            return str(int(high))
        if isinstance(high, VAR_TYPES) and high.name in sizes:
            return sizes[high.name]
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
    if isinstance(expr, VAR_TYPES):
        if expr.name in indices:
            return indices[expr.name]
        if expr.name in sizes:
            return sizes[expr.name]
        return f"{bindings[expr.name]}[0]"
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        if expr.aggregate.name in sizes and not expr.index_tuple:
            return sizes[expr.aggregate.name]
        coords = ", ".join(read(i) for i in expr.index_tuple) or "0"
        return f"{bindings[expr.aggregate.name]}[{coords}]"
    if isinstance(expr, ADD_TYPES):
        value = read(expr.children[0])
        for child in expr.children[1:]:
            if isinstance(child, PRODUCT_TYPES) and child.children[0] == -1:
                value += " - " + read(prim.flattened_product(child.children[1:]))
            else:
                value += " + " + read(child)
        return "(" + value + ")"
    if isinstance(expr, PRODUCT_TYPES):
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
    if isinstance(expr, POWER_TYPES):
        return f"({read(expr.base)} ** {read(expr.exponent)})"
    if isinstance(expr, COMPARISON_TYPES) and expr.operator in {
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
    }:
        return f"({read(expr.left)} {expr.operator} {read(expr.right)})"
    if isinstance(expr, IF_TYPES):
        return f"({read(expr.then)} if {read(expr.condition)} else {read(expr.else_)})"
    if isinstance(expr, CALL_TYPES) and isinstance(expr.function, VAR_TYPES):
        name = expr.function.name.removeprefix("loopty.math.").removeprefix(
            "pytato.c99."
        )
        name = _PUBLIC_NAME.get(name, name)
        if name in _MATH:
            return f"lm.{name}({', '.join(map(read, expr.parameters))})"
    if isinstance(expr, Reduce) and isinstance(expr.op, SumReductionOperation):
        inner = dict(indices)
        loops = []
        for name, bounds in expr.bounds.items():
            extent = _reduction_extent(bounds, sizes)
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
            if isinstance(key, REMAINDER_TYPES):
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


_EMPTY_MAXIMUM = "a maximum needs a nonempty axis, and this one has no cells"


def _maximum(expr, bindings, indices, sizes, output):
    """Use the next maximum on equality, and keep the first observed NaN."""
    first = dict(indices)
    inner = dict(indices)
    loops = []
    for name, bounds in expr.bounds.items():
        extent = _reduction_extent(bounds, sizes)
        if extent == "0":
            raise ValueError(_EMPTY_MAXIMUM)
        axis = f"reduce_axis_{len(inner)}"
        first[name] = "0"
        inner[name] = axis
        loops.append(f"for {axis} in Fin[{extent}]:")
    indent = "        "
    seed = _expression(expr.inner_expr, bindings, first, sizes)
    lines = [f"{indent}{output} = {seed}"]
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
    """Generate Python defining a checked program with one output named result."""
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

    def reduced(value, axis, kind):
        """A sum or a maximum over some axes, whose lengths may be names."""
        reduction = pt.sum if kind == "sum" else pt.amax
        axes = (
            tuple(range(value.ndim))
            if axis is None
            else np.lib.array_utils.normalize_axis_tuple(axis, value.ndim)
        )
        if not axes:
            return value
        named = [i for i in axes if not isinstance(value.shape[i], int | np.integer)]
        if kind == "max" and any(value.shape[i] == 0 for i in axes if i not in named):
            raise ValueError(_EMPTY_MAXIMUM)
        if not named:
            return reduction(value, axis=axes)
        # Pytato's sum and amax want numbers here, and its einsum takes a name.
        # A maximum has the bounds of the sum, with its own operation.
        if value.ndim > len(string.ascii_letters):
            raise ValueError("an array reduction supports at most 52 axes")
        labels = string.ascii_letters[: value.ndim]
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
            return reduced(value, axis, "max")

        @staticmethod
        def sum(value, axis=None, dtype=None, **kwargs):
            # NumPy promotes small integers and booleans to the native-width
            # integer accumulator. Pytato's default keeps the element dtype.
            accumulator = np.sum(np.empty(0, dtype=value.dtype), dtype=dtype).dtype
            if accumulator != value.dtype:
                value = value.astype(accumulator)
            if kwargs:
                return pt.sum(value, axis=axis, **kwargs)
            return reduced(value, axis, "sum")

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
        "from loopty import Arr, Fin, kernel, reduce_sum",
        "from loopty import math as lm",
        "from loopty.ir.xp import gather_index, scalar_cast",
        "",
    ]
    values = {value: key for key, value in inputs.items()}
    steps = []

    def visit(node):
        if node in values and node is not root:
            return values[node]
        expr = None
        size_names = {}
        if node in values:
            # The function returned one input: preserve the copy into result.
            deps = [node]
            bindings = {}
        else:
            index_lambda = to_index_lambda(node)
            expr = index_lambda.expr
            arrays = {}
            for key, value in sorted(index_lambda.bindings.items()):
                if isinstance(value, pt.SizeParam):
                    size_names[key] = value.name
                else:
                    arrays[key] = value
            bindings = {key: visit(value) for key, value in arrays.items()}
            deps = list(dict.fromkeys(arrays.values()))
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
        # A maximum reads the first cell of its axis, and numpy refuses an empty
        # one. The kernel's type says so: the length is a size plus one.
        nonempty = {}
        if isinstance(expr, Reduce) and isinstance(expr.op, MaxReductionOperation):
            for _low, high in expr.bounds.values():
                if isinstance(high, VAR_TYPES) and high.name in size_names:
                    size = size_names[high.name]
                    less = f"{size}_less_one"
                    while less in symbols:
                        less += "_"
                    nonempty[size] = f"{less} + 1"
        args = [f"arg_{i}: {_annotation(dep, nonempty)}" for i, dep in enumerate(deps)]
        args.append(f"out: {_annotation(node, nonempty)}")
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
            known = _named_extents(
                [*((f"arg_{i}", dep) for i, dep in enumerate(deps)), ("out", node)]
            )
            missing = sorted(set(size_names.values()) - set(known))
            if missing:
                raise TypeError(
                    f"an array expression uses the size {missing[0]}, and none of "
                    "the arrays it reads or writes has an axis of that length"
                )
            sizes = {key: known[size] for key, size in size_names.items()}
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
            "@kernel",
            f"def {name}({', '.join([*args, f'result: {_annotation(root)}'])}):",
        ]
    )
    for label, target, node, sources in steps:
        if target != "result":
            dims = []
            for axis in _shape(node):
                if isinstance(axis, str) and axis not in extents:
                    raise TypeError(
                        f"temporary size {axis} needs an input with an axis "
                        "of that length"
                    )
                dims.append(extents.get(axis, str(axis)))
            shape = "(" + ", ".join(dims) + ",)"
            dtype = _dtype_name(node.dtype)
            code.append(f"    {target} = Arr.zeros({shape}, dtype={dtype})")
        code.append(f"    {label}_kernel({', '.join([*sources, target])})")
    return "\n".join(code) + "\n"

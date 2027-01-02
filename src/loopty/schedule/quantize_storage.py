"""``Schedule.quantize_storage()``: an input kept in 16 or 8 bits, read as a float.

``w`` becomes the array ``w_fp16`` (or ``w_bf16``, ``w_int8``) and the factors
``w_scale``, and each read of ``w[i, j]`` the product of the two in the type the
kernel computes in. :func:`stored` makes both from the numbers, and measures what
the rounding changed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.schedule.quantize_facts import (
    NotSo,
    Rounding,
    check_nearest,
    half_step,
    rounded_up,
)
from loopty.schedule.split_complex import ArgumentsAsWritten, _cells, _is_ragged

if TYPE_CHECKING:
    from loopty.schedule import Schedule

__all__ = ["StorageMeta", "StoredArray", "StoredCompiled", "quantize_storage", "stored"]

_SCALES = ("per_row", "per_array", None)

#: The dtype of the stored numbers. numpy has no bfloat16: its bits are kept.
_KEPT_AS = {"fp16": np.float16, "bf16": np.uint16, "int8": np.int8}

#: ``bits`` and ``least`` of ``max(2**-bits * abs(w), 2**-least * scale)``.
_HALF = {"fp16": (11, 25), "bf16": (8, 134)}

#: The largest number of an int8 array, whose range is taken symmetric.
_INT8_PEAK = 127


@dataclass(frozen=True)
class StorageMeta:
    """What :meth:`Schedule.quantize_storage` did to one array."""

    array: str
    storage: str
    scale: str | None
    compute: Any
    dtype: Any
    fact: Any = None

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters that hold the array now."""
        kept = f"{self.array}_{self.storage}"
        return (kept,) if self.scale is None else (kept, f"{self.array}_scale")

    @property
    def spec(self) -> Any:
        """The format, for the precision report."""
        from loopty.verify.precision import PRECISION_SPECS, get_precision_spec

        if self.storage != "int8":
            return get_precision_spec(self.storage)
        return dataclasses.replace(
            PRECISION_SPECS["fp8_e4m3_scaled"], name="int8", storage_fmt="int8",
            compute_fmt="int8", bytes_per_elem=1.0, exponent_bits=0, mantissa_bits=6,
            unit_roundoff=0.5 / _INT8_PEAK, max_val=127.0, min_normal=1.0,
            min_subnormal=1.0, block_size=None, cuda_peak_multiplier=1.0,
            opencl_peak_multiplier=1.0, cpu_peak_multiplier=1.0,
            max_finite_exact=None, min_normal_exact=None,
        )

    @property
    def bound(self) -> str:
        """How far a stored number is from the one it was made from."""
        s = "" if self.scale is None else f" * {self.array}_scale"
        w = self.array
        if self.storage == "int8":
            return f"|stored - {w}| <= {self._int8_step()[1]} * {w}_scale"
        bits, least = _HALF[self.storage]
        return f"|stored - {w}| <= max(2**-{bits} * |{w}|, 2**-{least}{s})"


    def _int8_step(self) -> tuple[Any, str]:
        """How far an int8 number is from ``w / w_scale``, as a number and its text.

        The scale is rounded up in float64, and the quotient is a float64 number.
        """
        least = float(np.finfo(self.compute).smallest_normal)
        rounding = Rounding(_INT8_PEAK, -_INT8_PEAK, _INT8_PEAK, least)
        return rounded_up(half_step(rounding, np.float64))

    def farthest(self, most: Fraction) -> Fraction:
        """How far a stored number is from the one it was made from, at most, where
        no number of the array is larger than ``most``."""
        compute = np.finfo(self.compute)
        least = Fraction(float(compute.smallest_normal))
        u = Fraction(float(compute.eps))
        if self.storage == "int8":
            # the scale is the largest number over 127, rounded up in the compute type
            return self._int8_step()[0] * (most / 127 * (1 + 2 * u) + least)
        bits, smallest = _HALF[self.storage]
        # the scale is a power of two, and no more than twice the largest number
        scale = Fraction(1) if self.scale is None else 2 * most + 8 * least
        return max(most / 2**bits, scale / 2**smallest)

    def check(self) -> None:
        """Decide :attr:`bound`, or raise ``NotSo``: see ``quantize_facts``.

        The bound of int8 is worked out from the scale. The conversion to fp16 or bf16
        is checked at every number of the format, and the scale there is a power of
        two. One array is stored to see that :func:`stored` does what this takes it
        to do.
        """
        if self.storage != "int8":
            check_nearest(self.storage, *_HALF[self.storage])
        rng = np.random.default_rng(0)
        drawn = rng.uniform(-1, 1, (6, 16)) * 2.0 ** rng.uniform(-3, 3, (6, 1))
        drawn[0], drawn[1, ::2] = 0, 1e-5 * drawn[1, ::2]
        given = drawn.astype(self.dtype)
        made = stored(self, given)
        rows = np.ones(6) if made.scale is None else np.ones(6) * made.scale
        kept = made.values
        if self.storage == "bf16":
            from loopty.backends.c_isa_simd import decode_bf16_u16

            kept = decode_bf16_u16(kept).reshape(given.shape)
        for (i, j), w in np.ndenumerate(given):
            # fractions, so that nothing rounds here
            w, scale = Fraction(float(w)), Fraction(float(rows[i]))
            if self.storage == "int8":
                most = self._int8_step()[0] * scale
            else:
                bits, least = _HALF[self.storage]
                most = max(abs(w) / 2**bits, scale / 2**least)
            if abs(w - scale * Fraction(float(kept[i, j]))) > most:
                raise NotSo(
                    f"{float(w)!r} is stored as {kept[i, j]!s} * {rows[i]!s}, further "
                    "away than that"
                )


@dataclass(frozen=True, eq=False)
class StoredArray:
    """An array in the storage of a schedule: pass it where the array goes."""

    values: Any
    scale: Any
    meta: StorageMeta
    #: The largest absolute difference to the numbers it was made from.
    error: float

    @property
    def nbytes(self) -> int:
        scale = 0 if self.scale is None else np.asarray(self.scale).nbytes
        return _cells(self.values).nbytes + scale


# {{{ the numbers


def _row_of_each(value: Any, cells: np.ndarray) -> tuple[Any, tuple[int, ...]]:
    """The row of each cell, as an index into the peaks, and the shape of those."""
    if _is_ragged(value):
        lengths = np.diff(np.asarray(value.offsets))
        return np.repeat(np.arange(lengths.size), lengths), (lengths.size,)
    return None, cells.shape[:-1]


def _at(value: Any, cells: np.ndarray, where: np.ndarray) -> str:
    """The first cell of ``where``, as a kernel names it, and its number."""
    first = tuple(int(k) for k in np.argwhere(where)[0])
    found = cells[first]
    if _is_ragged(value):
        offsets = np.asarray(value.offsets)
        row = int(np.searchsorted(offsets, first[0], side="right")) - 1
        first = (row, first[0] - int(offsets[row]))
    return f"[{', '.join(map(str, first))}] = {found!s}"


def stored(meta: StorageMeta, value: Any) -> StoredArray:
    """``value`` rounded into the storage ``meta`` describes."""
    from loopty.backends.c_isa_simd import decode_bf16_u16, encode_bf16_u16

    name, compute = meta.array, np.dtype(meta.compute)
    cells = _cells(value)
    if not isinstance(cells, np.ndarray) or cells.dtype != meta.dtype:
        found = getattr(cells, "dtype", type(cells).__name__)
        want = np.dtype(meta.dtype).name
        raise TypeError(
            f"{name} holds {found}, and is made from {want}: pass "
            f"{name}.astype(np.{want})"
        )
    finite = np.isfinite(cells)
    size = np.where(finite, np.abs(cells.astype(np.float64)), 0.0)
    rows = None
    if meta.scale == "per_row":
        rows, shape = _row_of_each(value, cells)
        if rows is None:
            peak = size.max(axis=-1, initial=0.0)
        else:
            peak = np.zeros(shape)
            np.maximum.at(peak, rows, size)
    else:
        peak = np.asarray(size.max(initial=0.0))
    if np.any(too_large := size > np.finfo(compute).max):
        raise OverflowError(
            f"{name}{_at(value, cells, too_large)} is outside {compute}, which the "
            "kernel computes in: pass compute_dtype='fp64' to quantize_storage()"
        )
    if meta.storage == "int8" and not finite.all():
        raise ValueError(
            f"{name}{_at(value, cells, ~finite)}, and int8 has no number for that: "
            "store the array as fp16 or bf16"
        )
    if meta.scale is None:
        scale = np.ones(())
    elif meta.storage == "int8":
        # Rounded up, so that the largest number is stored as 127 and not as 128.
        near = (peak / _INT8_PEAK).astype(compute)
        low = near.astype(np.float64) * _INT8_PEAK < peak
        up = np.where(low, np.nextafter(near, compute.type(np.inf)), near)
        least = np.finfo(compute).smallest_normal
        scale = np.where(peak == 0, 1.0, np.maximum(up, least)).astype(np.float64)
    else:
        # A power of two: neither the quotient here nor the product in the kernel
        # rounds. The largest number of a row is just below 2**15 in fp16, where
        # little of the row is lost to the smallest number the format has.
        top = 15 if meta.storage == "fp16" else 1
        least = np.finfo(compute).minexp + (1 if meta.storage == "fp16" else 0)
        power = np.maximum(np.frexp(peak)[1] - top, least)
        scale = np.ldexp(1.0, np.where(peak == 0, 0, power))
    if meta.scale != "per_row":
        each = scale
    else:
        each = scale[..., None] if rows is None else scale[rows]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = cells / each
        if meta.storage == "int8":
            kept = np.rint(scaled).clip(-_INT8_PEAK, _INT8_PEAK).astype(np.int8)
            read = kept.astype(compute)
        elif meta.storage == "fp16":
            kept = scaled.astype(np.float16)
            read = kept.astype(compute)
        else:
            kept = encode_bf16_u16(np.ascontiguousarray(scaled)).reshape(scaled.shape)
            read = decode_bf16_u16(kept).reshape(kept.shape).astype(compute)
        read = read * each.astype(compute)
        if np.any(lost := finite & ~np.isfinite(read)):
            hint = (
                "pass scale='per_row' or a wider storage_dtype"
                if meta.scale is None
                else "pass compute_dtype='fp64'"
            )
            raise OverflowError(
                f"{name}{_at(value, cells, lost)} is an infinity in {meta.storage}"
                f"{'' if meta.scale is None else f' times {compute}'}: {hint} "
                "to quantize_storage()"
            )
        difference = np.abs(read.astype(np.float64) - cells)
    error = float(np.max(difference, where=finite, initial=0.0))
    if _is_ragged(value):
        kept = type(value)(kept, offsets=value.offsets)
    factor = None if meta.scale is None else scale.astype(compute)
    if meta.scale == "per_array":
        factor = factor[()]
    return StoredArray(kept, factor, meta, error)


# }}}


# {{{ the step


def _format(storage_dtype: Any) -> str:
    from loopty.verify.precision import get_precision_spec

    if storage_dtype in ("int8", "i8") or storage_dtype is np.int8:
        return "int8"
    try:
        found = get_precision_spec(storage_dtype).storage_fmt
    except (TypeError, ValueError, KeyError):
        found = ""
    if found not in _KEPT_AS:
        raise ValueError(
            f"quantize_storage() stores fp16, bf16 or int8, not {storage_dtype!r}"
        )
    return found


def quantize_storage(
    schedule: Schedule,
    array: Any,
    *,
    storage_dtype: Any,
    scale: str | None,
    compute_dtype: Any,
) -> Schedule:
    """``schedule`` with ``array`` in other storage, checked."""
    import pymbolic.primitives as prim
    from lanky.ledger import Fact, Status, fact_id
    from lanky.terms import Subscript, Var

    from loopty.ir.contract import compiled_storage
    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import ArrType, Reduction
    from loopty.ir.trace import accesses_in
    from loopty.math import cast, from_bf16
    from loopty.schedule import rewrites
    from loopty.schedule.batch_lift import _rebuild_expr_children
    from loopty.schedule.helpers import IllegalCast, _call_text
    from loopty.verify.precision import get_precision_spec

    storage = _format(storage_dtype)
    if scale not in _SCALES:
        raise ValueError(
            "quantize_storage(): scale is 'per_row', 'per_array' or None, "
            f"not {scale!r}"
        )
    if storage == "int8" and scale is None:
        raise ValueError(
            "quantize_storage(): int8 holds whole numbers up to 127 and needs a "
            "scale, 'per_row' or 'per_array'"
        )
    compute = {"fp32": np.float32, "fp64": np.float64}.get(
        get_precision_spec(compute_dtype).name
    )
    if compute is None:
        raise ValueError(
            f"quantize_storage() computes in fp32 or fp64, not {compute_dtype!r}"
        )
    options = {
        "storage_dtype": storage, "scale": scale,
        "compute_dtype": "fp32" if compute is np.float32 else "fp64",
    }
    recipe = ("quantize_storage", (array,), options)
    text = _call_text(recipe)
    term = schedule._term
    params = dict(term.params)
    if isinstance(array, str) and array in params:
        name = array
    else:
        name = schedule._array(array, text)

    def refuse(why: str) -> IllegalCast:
        return IllegalCast(f"{text}: {why}")

    taken = schedule._history[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        raise refuse(f"comes after {taken[0]}, and has to come before it")
    typ = params.get(name)
    if not isinstance(typ, ArrType):
        raise refuse(f"{name} is made inside the kernel; only an argument is stored")
    dtype = compiled_storage(typ.dtype)
    if dtype not in (np.float32, np.float64):
        complex_one = dtype is not None and np.dtype(dtype).kind == "c"
        raise refuse(
            f"{name} holds {typ.dtype}, not real numbers"
            + (
                "; take split_complex() first, and then each part, "
                f"{name + '_re'!r} and {name + '_im'!r}"
                if complex_one
                else ""
            )
        )
    if any(stmt.assignee.array == name for stmt in term.stmts):
        raise refuse(
            f"the kernel stores into {name}; only an array it reads can be stored "
            "in fewer bits"
        )
    if scale == "per_row" and (len(typ.axes) < 2 or any(typ.ragged[:-1])):
        raise refuse(
            f"the rows of {name} are what its last index runs over, and it has "
            f"{'one index' if len(typ.axes) < 2 else 'rows inside of rows'}; pass "
            "scale='per_array'"
        )
    meta = StorageMeta(name, storage, scale, compute, np.dtype(dtype))
    clash = {*params, *dict(term.temporaries), *term.sizes, *dict(term.tables)}
    for made in meta.names:
        if made in clash:
            raise refuse(f"the kernel has its own {made}, a name this step gives")
    kept, *factor = meta.names

    def read(indices: tuple[Any, ...]) -> Any:
        cell = Subscript(Var(kept), indices)
        value = from_bf16(cell) if storage == "bf16" else cast(cell, compute)
        if storage == "bf16" and compute is np.float64:
            value = cast(value, compute)
        if not factor:
            return value
        by = (
            Subscript(Var(factor[0]), indices[:-1]) if scale == "per_row"
            else Var(factor[0])
        )
        return value * by

    def walk(node: Any) -> Any:
        if isinstance(node, Reduction):
            return dataclasses.replace(
                node, body=walk(node.body),
                clause=None if node.clause is None else walk(node.clause),
            )
        if (
            isinstance(node, SUBSCRIPT_TYPES)
            and getattr(node.aggregate, "name", None) == name
        ):
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            return read(tuple(map(walk, index)))
        return _rebuild_expr_children(node, walk)

    def reads(node: Any) -> bool:
        return node is not None and any(
            access.array == name for access in accesses_in(node)
        )

    law = rewrites.bounded(f"{name} in {storage}, {meta.bound}")
    origins: dict[str, Any] = {}
    stmts = []
    for stmt in term.stmts:
        asked = (stmt.guard, *(condition for condition, _on in stmt.path))
        if any(map(reads, asked)) or _asks(stmt.expr, reads):
            raise refuse(
                f"a condition of {stmt.text or stmt.id} reads {name}, and a rounded "
                "number can decide it the other way"
            )
        if not reads(stmt.expr) and not any(map(reads, stmt.lets)):
            stmts.append(stmt)
            continue
        origins[stmt.id] = rewrites.Origin(
            stmt.id, tuple((loop, prim.Variable(loop)) for loop in stmt.inames), law
        )
        stmts.append(
            dataclasses.replace(
                stmt, expr=walk(stmt.expr), lets=tuple(map(walk, stmt.lets))
            )
        )

    new_params: list[tuple[str, Any]] = []
    for given, sort in term.params:
        if given != name:
            new_params.append((given, sort))
            continue
        new_params.append((kept, dataclasses.replace(typ, dtype=_KEPT_AS[storage])))
        if scale == "per_row":
            rows = ArrType(axes=typ.axes[:-1], dtype=compute, ragged=typ.ragged[:-1])
            new_params.append((factor[0], rows))
        elif factor:
            new_params.append((factor[0], compute))
    made = dataclasses.replace(
        term, name=f"{term.name}_{kept}", params=tuple(new_params),
        stmts=tuple(stmts), post=None,
    )
    record = rewrites.kept(
        term, made, text, origins, split=((name, (kept,)),),
        arrays=tuple((made_name, f"the factors of {name}") for made_name in factor),
    )
    rewrites.rewritten(term, made, record, schedule=schedule, recipe=recipe)
    try:
        meta.check()
    except NotSo as found:
        status, why = Status.REFUTED, f". That is false: {found}"
    else:
        status, why = Status.DECIDED, ""
    fact = Fact(
        id=fact_id("quant-error-bound", made.name, detail=f"{name}:{storage}"),
        kind="quant-error-bound",
        statement=(
            f"where store() or the call itself stores {name} in {storage}, it is "
            "rounded to nearest, ties to even"
            + (", and clipped to [-127, 127]" if storage == "int8" else "")
            + f": {meta.bound} for a finite {name}"
            + (
                "" if scale is None
                else f", where stored is {kept} * {name}_scale, taken exactly"
            )
            + ". Arrays that a caller passes in its place are not checked"
            + why
        ),
        status=status, decided_by="exact-arithmetic", owner=made.name,
        provenance={
            "tier": "BOUNDED_APPROX", "array": name, "storage": storage,
            "scale": scale, "unit_roundoff": meta.spec.unit_roundoff,
        },
    )
    if status is Status.REFUTED:
        raise refuse(fact.statement)
    meta = dataclasses.replace(meta, fact=fact)
    out = rewrites.rescheduled(schedule, made, text, recipe)
    out._facts = (*schedule._facts, fact)
    out._storage_metas = (*schedule._storage_metas, meta)
    return schedule._kept_within(out, text)


def _asks(node: Any, reads: Any) -> bool:
    """Whether a condition inside an expression reads the array."""
    from lanky.terms import init_args

    from loopty.ir.expr import (
        COMPARISON_TYPES,
        EXPR_NODE_TYPES,
    )
    from loopty.ir.term import Reduction

    if isinstance(node, tuple):
        return any(_asks(part, reads) for part in node)
    if isinstance(node, Reduction):
        return (node.clause is not None and reads(node.clause)) or _asks(
            node.body, reads
        )
    if isinstance(node, COMPARISON_TYPES):
        return reads(node)
    if not isinstance(node, EXPR_NODE_TYPES):
        return False
    return _asks(init_args(node), reads)


# }}}


# {{{ calls


class StoredCompiled(ArgumentsAsWritten):
    """A build that takes ``w`` itself, or ``w`` as ``schedule.store(w=w)`` made it.

    Numbers are rounded into new arrays at every call. A :class:`StoredArray` is
    passed on as it is.
    """

    def __init__(self, inner: Any, meta: StorageMeta, names: Any, title: str) -> None:
        super().__init__(inner, {meta.array: meta.names}, names, title)
        self._meta = meta

    def _again(self, inner: Any) -> StoredCompiled:
        return StoredCompiled(inner, self._meta, self._given, self._title)

    def _split(
        self, given: dict[str, Any], *, keeps: str = ""
    ) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
        meta = self._meta
        name = meta.array
        out = {key: value for key, value in given.items() if key != name}
        if name not in given:
            return out, {}
        value = given[name]
        if isinstance(value, tuple) and len(value) == len(meta.names):
            out.update(zip(meta.names, value, strict=True))
            return out, {}
        if not isinstance(value, StoredArray):
            if keeps:
                raise TypeError(
                    f"{keeps} keeps the arrays it is given, and the {meta.storage} "
                    f"numbers of {name} would be a copy. Make them once: "
                    f"{name}=schedule.store({name}={name})"
                )
            value = stored(meta, value)
        elif (value.meta.storage, value.meta.scale, value.meta.compute) != (
            meta.storage, meta.scale, meta.compute,
        ):
            raise TypeError(
                f"{name} is stored as {value.meta.storage} with "
                f"scale={value.meta.scale!r}, and this kernel reads {meta.storage} "
                f"with scale={meta.scale!r}: make it with store() of this schedule"
            )
        parts = (value.values, value.scale)
        out.update(zip(meta.names, parts, strict=False))
        return out, {}


def store(schedule: Schedule, arrays: Mapping[str, Any]) -> Any:
    """The arrays in the storage of ``schedule``, one alone or several by name."""
    metas = {meta.array: meta for meta in schedule._storage_metas}
    unknown = [name for name in arrays if name not in metas]
    if unknown or not arrays:
        raise TypeError(
            f"store() takes {', '.join(metas) or 'nothing here'}, the arrays that "
            "quantize_storage() names"
            + (f", and not {', '.join(unknown)}" if unknown else "")
        )
    made = {name: stored(metas[name], value) for name, value in arrays.items()}
    return made if len(made) > 1 else next(iter(made.values()))


# }}}

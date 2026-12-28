"""Check a storage rewrite against the actual input and output kernels."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as p
from loopy.symbolic import IdentityMapper
from loopy.tools import LoopyKeyBuilder

from loopty.ir.expr import VAR_TYPES
from loopty.verify.named import as_isl_set


class InvalidStorageEvidence(ValueError):
    """The supplied output does not implement the requested storage rewrite."""


def _versions() -> tuple[str, ...]:
    return tuple(version(package) for package in ("loopy", "islpy", "pymbolic"))


def _keyable(value: Any) -> Any:
    """Convert ``lanky.ir.Term`` and tuple subclasses to ``LoopyKeyBuilder`` keys."""
    from lanky.ir import Term as LankyTerm

    from loopty.ir.expr import structural_value_key

    if isinstance(value, LankyTerm):
        return structural_value_key(value)
    if isinstance(value, tuple):
        return tuple(_keyable(item) for item in value)
    if isinstance(value, list):
        return tuple(_keyable(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_keyable(item) for item in value)
    if isinstance(value, dict):
        return tuple((_keyable(k), _keyable(v)) for k, v in value.items())
    return value


def _request_key(request: Any, name: str, space: Any) -> str:
    pad = getattr(request, "pad", ())
    parts: list[Any] = [
        request.array,
        request.removed,
        request.placement.names,
        request.placement.slots,
        request.extents,
        request.target,
        request.registers,
        request.private,
        request.scratchpad,
        request.producers,
        request.nest,
        request.strides,
        name,
        space,
    ]
    if any(pad):
        parts.append(tuple(pad))
    return LoopyKeyBuilder()(_keyable(tuple(parts)))


@dataclass(frozen=True)
class WindowEvidence:
    """A scoped record of a checked modulo rewrite, not a proof certificate."""

    input_key: str
    output_key: str
    request_key: str
    versions: tuple[str, ...]
    storage_name: str
    address_space: Any
    schema: int = 1

    def verify(self, request: Any, output: Any) -> None:
        if self.schema != 1 or self.versions != _versions():
            raise InvalidStorageEvidence(
                "storage evidence schema or checker inputs changed"
            )
        key = LoopyKeyBuilder()
        if (
            key(request.kernel) != self.input_key
            or key(output) != self.output_key
            or _request_key(request, self.storage_name, self.address_space)
            != self.request_key
        ):
            raise InvalidStorageEvidence(
                "storage evidence belongs to a different request or kernel"
            )
        _check_modulo(request, output, self.storage_name, self.address_space)


def check_modulo_window(
    request: Any, output: Any, name: str, space: Any
) -> WindowEvidence:
    """Check every retained instruction and all unchanged kernel properties."""
    _check_modulo(request, output, name, space)
    key = LoopyKeyBuilder()
    return WindowEvidence(
        key(request.kernel),
        key(output),
        _request_key(request, name, space),
        _versions(),
        name,
        space,
    )


def _check_modulo(request: Any, output: Any, name: str, space: Any) -> None:
    if output is None:
        raise InvalidStorageEvidence("storage output is missing")
    is_gpu = request.target in ("opencl", "cuda")
    required_space = (
        lp.AddressSpace.GLOBAL
        if is_gpu and not request.private
        else lp.AddressSpace.PRIVATE
    )
    if request.scratchpad:
        if not is_gpu or request.private or request.registers:
            raise InvalidStorageEvidence("invalid scratchpad owner")
        required_space = lp.AddressSpace.LOCAL
    if space != required_space:
        raise InvalidStorageEvidence("storage address space contradicts its owners")
    source = request.kernel
    before = source.default_entrypoint
    if request.array not in before.temporary_variables:
        raise InvalidStorageEvidence("the storage request does not name a temporary")
    if name in before.all_variable_names():
        raise InvalidStorageEvidence("the new storage name is not fresh")
    missing = set(request.removed) - set(before.id_to_insn)
    if missing:
        raise InvalidStorageEvidence("the request removes unknown instructions")
    # Removal is licensed by the source-level definedness fact, not by this
    # syntactic check. Preserve loopy's dependency repair for removed nodes.
    if request.removed:
        loops = set().union(
            *(before.id_to_insn[i].within_inames for i in request.removed)
        )
        source = lp.remove_instructions(source, set(request.removed))
        source = lp.remove_unused_inames(source, loops)
    before = source.default_entrypoint

    class ExpectedAccess(IdentityMapper):
        def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            # Reconstruct from the input access, not from any relation the
            # lowerer supplies. All arithmetic outside these accesses remains.
            if expr.aggregate == p.Variable(request.array):
                from loopty.ir.expr import loopty_to_pymbolic

                indices = expr.index if isinstance(expr.index, tuple) else (expr.index,)
                slots = tuple(
                    loopty_to_pymbolic(s)
                    for s in request.placement.at(tuple(self.rec(i) for i in indices))
                )
                return p.Subscript(
                    p.Variable(name), slots[0] if len(slots) == 1 else slots
                )
            return super().map_subscript(expr, *args, **kwargs)

    mapper = ExpectedAccess()
    instructions = [
        instruction.with_transformed_expressions(mapper)
        for instruction in before.instructions
    ]
    temps = dict(before.temporary_variables)
    old = temps.pop(request.array)
    shape = request.extents
    pad = getattr(request, "pad", ())
    pad_tuple = tuple(pad) if len(pad) == len(shape) else (0,) * len(shape)
    if (
        is_gpu
        and (request.private or request.scratchpad)
        and any(not isinstance(x, int) for x in shape)
    ):
        kind = "local" if request.scratchpad else "private"
        fresh = output.default_entrypoint.temporary_variables.get(name)
        bounds = as_isl_set(before.assumptions)
        if (
            fresh is None
            or not isinstance(fresh.shape, tuple)
            or len(fresh.shape) != len(shape)
        ):
            raise InvalidStorageEvidence(f"{kind} allocation rank differs")
        for extent, capacity, p_val in zip(shape, fresh.shape, pad_tuple, strict=True):
            logical = capacity - p_val if type(capacity) is int else capacity
            if isinstance(extent, int) and logical == extent:
                continue
            if (
                not isinstance(extent, VAR_TYPES)
                or type(logical) is not int
                or logical < 1
            ):
                raise InvalidStorageEvidence(f"invalid constant {kind} allocation")
            axis = bounds.find_dim_by_name(isl.dim_type.param, extent.name)
            if (
                axis < 0
                or not bounds.lower_bound_val(
                    isl.dim_type.param, axis, logical + 1
                ).is_empty()
            ):
                raise InvalidStorageEvidence(f"{kind} allocation can be too small")
            if (
                logical > 1
                and bounds.fix_val(isl.dim_type.param, axis, logical).is_empty()
            ):
                raise InvalidStorageEvidence(
                    f"{kind} allocation differs from the checked bound"
                )
        shape = fresh.shape
    elif any(pad_tuple):
        shape = tuple(
            ext + p_val if p_val else ext
            for ext, p_val in zip(shape, pad_tuple, strict=True)
        )
    temps[name] = lp.TemporaryVariable(
        name,
        old.dtype,
        shape=shape,
        address_space=space,
    )
    expected = source.with_kernel(
        before.copy(
            instructions=instructions,
            temporary_variables=temps,
        )
    )
    # Compare structure as well as identity: an omitted instruction, changed
    if expected != output:
        raise InvalidStorageEvidence(
            "the output does not preserve the requested accesses and values "
            f"of {request.array}"
        )

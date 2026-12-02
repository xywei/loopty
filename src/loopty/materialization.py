"""Compare the selected logical values of sequential materialized windows.

Each map is an observation of a candidate's actual operations. Domains are
producer or consumer instances, times are lexicographic sequential timestamps.
The checker chooses the last physical write itself; a backend does not supply
a producer selection to trust.
"""

from __future__ import annotations

from dataclasses import dataclass

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.backend_evidence import InvalidStorageEvidence
from loopty.named import as_isl
from loopty.storage_input import UnsupportedInput
from loopty.window import _walk


@dataclass(frozen=True)
class Residence:
    logical_write: isl.Map
    stored_slot: isl.Map
    write_time: isl.Map
    read_time: isl.Map
    read_slots: tuple[isl.Map, ...]
    capacity: int

    def selected_values(self) -> tuple[isl.Map, ...]:
        """Resolve every physical read to the last earlier write of that slot."""
        writes = self.stored_slot
        readers = self.read_time.domain()
        if self.capacity < 1 or writes.dim(isl.dim_type.out) != 1:
            raise InvalidStorageEvidence(
                "a window needs a positive one-dimensional allocation"
            )
        for mapping in (writes, self.logical_write, self.write_time):
            if not mapping.is_single_valued() or not mapping.domain().is_equal(
                writes.domain()
            ):
                raise InvalidStorageEvidence(
                    "producer observation is partial or ambiguous"
                )
        if not self.write_time.is_injective() or not self.read_time.is_single_valued():
            raise InvalidStorageEvidence(
                "window events have ambiguous sequential times"
            )
        if not self.read_slots:
            raise InvalidStorageEvidence("no observed consumer reads")
        bound = isl.Set(f"{{ [slot] : 0 <= slot < {self.capacity} }}")
        earlier = isl.Map.lex_gt(self.write_time.range().space)
        before_read = self.read_time.apply_range(earlier)
        selected = []
        for slots in self.read_slots:
            if not slots.domain().is_equal(readers) or not slots.is_single_valued():
                raise InvalidStorageEvidence(
                    "consumer observation is partial or ambiguous"
                )
            if not writes.range().union(slots.range()).is_subset(bound):
                raise InvalidStorageEvidence(
                    "materialized address outside the allocation"
                )
            candidates = slots.apply_range(writes.reverse()).apply_range(
                self.write_time
            )
            eligible = candidates.intersect(before_read)
            # Remove every timestamp strictly earlier than another eligible write.
            # This also handles lifted producer domains with modular local axes.
            latest = eligible.subtract(eligible.apply_range(earlier))
            value = latest.apply_range(self.write_time.reverse()).apply_range(
                self.logical_write
            )
            if not value.domain().is_equal(readers):
                raise InvalidStorageEvidence(
                    "consumer reads a slot before initialization"
                )
            selected.append(value)
        return tuple(selected)


def check_residence(expected: tuple[isl.Map, ...], candidate: Residence) -> None:
    selected = candidate.selected_values()
    if len(expected) != len(selected):
        raise InvalidStorageEvidence("consumer read count differs")
    for position, (wanted, actual) in enumerate(zip(expected, selected, strict=True)):
        if not actual.is_equal(wanted):
            raise InvalidStorageEvidence(
                f"window read {position} selects a different logical value"
            )


def _accesses(entry, instruction, array, *, write=False):
    from loopy.symbolic import condition_to_set, get_access_map

    domain = entry.get_inames_domain(instruction.within_inames)
    domain = domain & entry.assumptions
    for predicate in instruction.predicates:
        condition = condition_to_set(domain.var_pw_affs, predicate)
        if condition is None:
            raise UnsupportedInput(
                "cannot reconstruct a non-affine materialization guard"
            )
        domain = domain & condition
    nodes = [instruction.assignee] if write else _walk(instruction.expression)
    return tuple(
        as_isl(get_access_map(domain, node.index_tuple))
        for node in nodes
        if isinstance(node, prim.Subscript) and node.aggregate.name == array
    )


def _value_operation(expr, storage):
    """Keep grouping and literal types; address relations are checked separately."""
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        name = expr.aggregate.name
        return ("stage",) if name == storage else ("input", name)
    if isinstance(expr, prim.Sum | prim.Product):
        return type(expr), tuple(
            _value_operation(arg, storage) for arg in expr.children
        )
    if isinstance(expr, prim.Quotient):
        return (
            prim.Quotient,
            _value_operation(expr.numerator, storage),
            _value_operation(expr.denominator, storage),
        )
    if isinstance(expr, np.generic):
        return expr.dtype.str, expr.tobytes()
    if type(expr) is int:
        return int, expr
    if type(expr) is float:
        return float, expr.hex()
    raise UnsupportedInput(f"unsupported scalar window operation {type(expr).__name__}")


def check_window_values(
    source, actual, source_storage, actual_storage, writers, readers
):
    """Compare the stored type, public interface and arithmetic of both endpoints."""
    if source.args != actual.args:
        raise InvalidStorageEvidence("materialization changed the argument interface")
    if (
        source.temporary_variables[source_storage].dtype
        != actual.temporary_variables[actual_storage].dtype
    ):
        raise InvalidStorageEvidence("materialization changed the stored value type")
    for original, transformed in (writers, readers):
        if _value_operation(original.expression, source_storage) != _value_operation(
            transformed.expression, actual_storage
        ):
            raise InvalidStorageEvidence(
                "materialization changed the scalar operations"
            )


def compare_sequential_window(checkpoint, candidate, storage_name):
    """Check ordinary Burgers-style window reads on actual lowered instructions.

    The source writer must store the logical coordinate that it reads from one
    input. Its candidate's value accesses then identify that writer's logical
    coordinate, independently of its output address. Source and candidate have
    one producer and one consumer in a common loop; at each point the producer
    precedes the consumer. Execution order and target-level floating-point effects
    are separate from this address comparison.
    """
    source = checkpoint.request.kernel.default_entrypoint
    actual = candidate.default_entrypoint
    logical = checkpoint.request.array

    def endpoints(entry, name):
        writers = [i for i in entry.instructions if name in i.assignee_var_names()]
        readers = [i for i in entry.instructions if name in i.read_dependency_names()]
        if len(entry.instructions) != 2 or len(writers) != 1 or len(readers) != 1:
            raise UnsupportedInput(
                "requires one ordinary window producer and one consumer"
            )
        return writers[0], readers[0]

    sw, sr = endpoints(source, logical)
    aw, ar = endpoints(actual, storage_name)
    if any(
        isinstance(node, prim.Subscript) and node.aggregate.name != storage
        for reader, storage in ((sr, logical), (ar, storage_name))
        for node in _walk(reader.expression)
    ):
        raise UnsupportedInput("requires a consumer reading only the staged array")
    check_window_values(source, actual, logical, storage_name, (sw, aw), (sr, ar))
    names = sw.read_dependency_names() & source.arg_dict.keys()
    inputs = [name for name in names if _accesses(source, sw, name)]
    if len(inputs) != 1:
        raise UnsupportedInput("requires one logical input array to the window writer")
    (input_name,) = inputs
    (source_writes,) = _accesses(source, sw, logical, write=True)
    if not all(a.is_equal(source_writes) for a in _accesses(source, sw, input_name)):
        raise UnsupportedInput("the logical writer reads a different coordinate")
    values = _accesses(actual, aw, input_name)
    if not values or not all(a.is_equal(values[0]) for a in values):
        raise InvalidStorageEvidence(
            "materialized writer has no unique logical input coordinate"
        )
    (axis,) = sw.within_inames
    if any(i.within_inames != {axis} for i in (sr, aw, ar)):
        raise UnsupportedInput("requires one shared sequential context")
    if any(entry.iname_tags(axis) for entry in (source, actual)):
        raise UnsupportedInput(
            "hardware lanes require an ownership and synchronization check"
        )
    (stored,) = _accesses(actual, aw, storage_name, write=True)
    slots = _accesses(actual, ar, storage_name)
    (output,) = _accesses(actual, ar, next(iter(ar.assignee_var_names())), write=True)
    if sr.assignee_var_names() != ar.assignee_var_names():
        raise InvalidStorageEvidence("materialized consumer writes a different output")
    (original_output,) = _accesses(
        source, sr, next(iter(sr.assignee_var_names())), write=True
    )
    if not output.is_equal(original_output):
        raise InvalidStorageEvidence(
            "materialized consumer writes different output cells"
        )
    shape = actual.temporary_variables[storage_name].shape
    if len(shape) != 1 or not isinstance(shape[0], int):
        raise UnsupportedInput("requires a constant physical window capacity")

    def time(domain, phase):
        return isl.Map(f"{{ [j] -> [t, k] : t=j and k={phase} }}").intersect_domain(
            domain
        )

    observation = Residence(
        values[0],
        stored,
        time(stored.domain(), 0),
        time(output.domain(), 1),
        slots,
        shape[0],
    )
    check_residence(_accesses(source, sr, logical), observation)

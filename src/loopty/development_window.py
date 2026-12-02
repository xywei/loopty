"""Opt-in parity checks for a sequential scalar window in a development backend.

An adapter running a different Loopy version can load this file by path, then
call describe_window on its actual, typed, linearized translation unit. The
descriptor uses plain JSON values. No experimental backend is imported here.
"""

from __future__ import annotations

import hashlib
import json


class UnsupportedWindow(ValueError):
    """This candidate needs an observation outside the sequential pilot."""


def describe_window(unit, storage, *, domain_of=None):
    """Read operations, address relations and event order from a scheduled unit.

    domain_of(entry, instruction) may specialize domain extraction for the
    adapter's Loopy release. Its result must include assumptions and guards.
    """
    import loopy as lp
    import numpy as np
    import pymbolic.primitives as p
    from loopy.kernel.instruction import Assignment
    from loopy.schedule import (
        CallKernel,
        EnterLoop,
        LeaveLoop,
        ReturnFromKernel,
        RunInstruction,
    )
    from loopy.symbolic import get_access_map
    from loopy.tools import LoopyKeyBuilder

    entry = unit.default_entrypoint
    if (
        entry.options.build_options
        or entry.preambles
        or entry.preamble_generators
        or entry.substitutions
    ):
        raise UnsupportedWindow(
            "compiler flags or custom code require a separate comparison"
        )
    if domain_of is None:
        from loopy.symbolic import condition_to_set

        def domain_of(kernel, instruction):
            dom = kernel.get_inames_domain(instruction.within_inames).to_set()
            dom = dom.intersect_params(kernel.assumptions.to_set())
            for guard in instruction.predicates:
                condition = condition_to_set(dom.space, guard)
                if condition is None:
                    raise UnsupportedWindow("a guard is not affine")
                dom = dom.intersect(condition)
            return dom

    insns = entry.instructions
    if len(insns) != 2 or not all(isinstance(i, Assignment) for i in insns):
        raise UnsupportedWindow("requires two ordinary assignments")
    if any(iname.tags for iname in entry.inames.values()):
        raise UnsupportedWindow("hardware lanes require a different ownership check")
    if set(entry.temporary_variables) != {storage}:
        raise UnsupportedWindow("requires one unaliased staged array")
    temp = entry.temporary_variables[storage]

    def layout(arr):
        if (
            arr.offset != 0
            or len(arr.shape) != 1
            or len(arr.dim_tags) != 1
            or getattr(arr.dim_tags[0], "stride", None) != 1
        ):
            raise UnsupportedWindow("requires contiguous one-dimensional arrays")
        return str(arr.shape[0])

    if (
        temp.base_storage is not None
        or temp.initializer is not None
        or temp.base_indices != (0,)
    ):
        raise UnsupportedWindow("requires unaliased zero-based storage")

    def dtype(obj):
        return obj.dtype.numpy_dtype.str

    arguments = []
    for arg in entry.args:
        if isinstance(arg, lp.ValueArg):
            shape = None
        elif (
            isinstance(arg, lp.ArrayArg) and arg.address_space == lp.AddressSpace.GLOBAL
        ):
            shape = layout(arg)
        else:
            raise UnsupportedWindow("unsupported argument kind")
        arguments.append([arg.name, dtype(arg), shape, arg.is_input, arg.is_output])
    if isinstance(entry.target, (lp.OpenCLTarget, lp.PyOpenCLTarget)):
        target = "opencl"
    elif isinstance(entry.target, lp.CTarget):
        target = "c"
    else:
        raise UnsupportedWindow("unsupported execution target")
    writers = [i for i in insns if storage in i.assignee_var_names()]
    readers = [i for i in insns if storage in i.read_dependency_names()]
    if len(writers) != 1 or len(readers) != 1 or writers[0] == readers[0]:
        raise UnsupportedWindow("requires distinct producer and consumer")
    w, r = writers[0], readers[0]

    stream = entry.linearization
    if (
        not stream
        or not isinstance(stream[0], CallKernel)
        or not isinstance(stream[-1], ReturnFromKernel)
        or stream[0].kernel_name != stream[-1].kernel_name
    ):
        raise UnsupportedWindow("requires one final sequential launch")
    stack, endpoints = [], []
    for event in stream[1:-1]:
        if isinstance(event, EnterLoop):
            stack.append(event.iname)
        elif isinstance(event, LeaveLoop) and stack and event.iname == stack[-1]:
            stack.pop()
        elif isinstance(event, RunInstruction):
            endpoints.append((event.insn_id, tuple(stack)))
        else:
            raise UnsupportedWindow(
                "unsupported control flow or malformed final launch"
            )
    if (
        stack
        or len(endpoints) != 2
        or [v[0] for v in endpoints] != [w.id, r.id]
        or len(endpoints[1][1]) != 1
        or endpoints[0][1][:1] != endpoints[1][1]
        or any(
            set(s) != insn.within_inames
            for (_, s), insn in zip(endpoints, (w, r), strict=True)
        )
    ):
        raise UnsupportedWindow(
            "requires the producer before a consumer in the same outer loop"
        )
    (outer,) = endpoints[1][1]
    # Two separately entered loops of the same name have different times.
    if sum(isinstance(e, EnterLoop) and e.iname == outer for e in stream) != 1:
        raise UnsupportedWindow("both endpoints must execute inside one outer loop")

    def endpoint(insn, phase):
        domain = domain_of(entry, insn)
        reads = []

        def address(indices):
            return str(get_access_map(domain, indices))

        def expression(node):
            if isinstance(node, p.Subscript) and isinstance(node.aggregate, p.Variable):
                label = node.aggregate.name
                reads.append([label, address(node.index_tuple)])
                return ["read", "stage" if label == storage else label]
            if isinstance(node, (p.Sum, p.Product)):
                return [type(node).__name__, *map(expression, node.children)]
            if isinstance(node, p.Quotient):
                return [
                    "quotient",
                    expression(node.numerator),
                    expression(node.denominator),
                ]
            if isinstance(node, np.generic):
                return ["literal", node.dtype.str, node.tobytes().hex()]
            if type(node) is float:
                return ["float", node.hex()]
            if type(node) is int:
                return ["int", node]
            raise UnsupportedWindow(
                f"unsupported scalar operation {type(node).__name__}"
            )

        lhs = insn.assignee
        if not isinstance(lhs, p.Subscript) or not isinstance(
            lhs.aggregate, p.Variable
        ):
            raise UnsupportedWindow("requires one array store at each endpoint")
        return dict(
            arithmetic=expression(insn.expression),
            reads=reads,
            output=lhs.aggregate.name,
            write=address(lhs.index_tuple),
            time=address((p.Variable(outer), phase)),
        )

    return dict(
        schema=1,
        kernel_key=str(LoopyKeyBuilder()(unit)),
        target=target,
        arguments=arguments,
        assumptions=str(entry.assumptions),
        index_dtype=entry.index_dtype.numpy_dtype.str,
        storage=storage,
        capacity=layout(temp),
        stored_dtype=dtype(temp),
        memory=temp.address_space.name,
        producer=endpoint(w, 0),
        consumer=endpoint(r, 1),
    )


def compare_backend_window(schedule, lower):
    """Lower the retained request afresh and check the actual development output.

    lower(request) returns describe_window's JSON result from the optional
    backend. Failure propagates. The returned record names the underlying
    caller and source obligations and records the checked candidate identity.
    """
    import islpy as isl
    from loopy.tools import LoopyKeyBuilder

    from loopty.backend_evidence import InvalidStorageEvidence
    from loopty.execution_evidence import _linearized
    from loopty.materialization import Residence, check_residence
    from loopty.storage_input import UnsupportedInput

    if schedule.target != "opencl":
        raise UnsupportedWindow("the development comparison supports the OpenCL target")
    checkpoints = schedule._storage_checkpoints
    if not checkpoints:
        raise UnsupportedInput("requires an existing checked window")
    checkpoint = checkpoints[-1]
    key = LoopyKeyBuilder()
    if (
        checkpoint.binding is not schedule._storage_binding
        or key(schedule.kernel) != checkpoint.snapshot_key
    ):
        raise UnsupportedInput("the window belongs to an earlier schedule snapshot")
    if (
        not schedule.buildable[0]
        or not checkpoint.result.evidence
        or checkpoint.input_record is None
    ):
        raise UnsupportedInput("requires a buildable, checked modulo window")
    checkpoint.input_record.verify(
        checkpoint.source, checkpoint.request, checkpoint.input_schedule
    )
    checkpoint.result.evidence.verify(checkpoint.request, checkpoint.result.kernel)
    req = checkpoint.request
    source = describe_window(_linearized(req.kernel), req.array)
    observed = lower(req)

    def check(ok, reason):
        if not ok:
            raise InvalidStorageEvidence(reason)

    def mapping(data):
        return isl.Map(data)

    def stores(desc):
        return mapping(desc["producer"]["write"])

    def reads(desc, endpoint):
        return [(name, mapping(text)) for name, text in desc[endpoint]["reads"]]

    if observed["schema"] != 1:
        raise UnsupportedWindow("unknown development observer schema")
    check(
        observed["target"] == source["target"] == schedule.target,
        "candidate target differs",
    )
    check(
        observed["arguments"] == source["arguments"]
        and observed["index_dtype"] == source["index_dtype"],
        "candidate argument interface differs",
    )
    check(
        isl.Set(observed["assumptions"])
        .params()
        .is_equal(isl.Set(source["assumptions"]).params()),
        "candidate assumptions differ",
    )
    check(
        observed["stored_dtype"] == source["stored_dtype"],
        "candidate stored dtype differs",
    )
    check(observed["memory"] == "PRIVATE", "candidate window must be private")
    for endpoint in ("producer", "consumer"):
        check(
            observed[endpoint]["arithmetic"] == source[endpoint]["arithmetic"],
            f"candidate {endpoint} arithmetic differs",
        )
    check(
        observed["consumer"]["output"] == source["consumer"]["output"]
        and mapping(observed["consumer"]["write"]).is_equal(
            mapping(source["consumer"]["write"])
        ),
        "candidate changes the output address",
    )
    source_values = reads(source, "producer")
    candidate_values = reads(observed, "producer")
    if not source_values or any(
        name != source_values[0][0] or not c.is_equal(stores(source))
        for name, c in source_values
    ):
        raise UnsupportedWindow("source producer must read one logical input cell")
    check(
        bool(candidate_values)
        and all(
            name == source_values[0][0] and c.is_equal(candidate_values[0][1])
            for name, c in candidate_values
        ),
        "candidate producer reads a different input cell",
    )
    required = reads(source, "consumer")
    actual = reads(observed, "consumer")
    if any(name != req.array for name, _ in required):
        raise UnsupportedWindow("source consumer must read only the staged value")
    check(
        all(name == observed["storage"] for name, _ in actual),
        "candidate bypasses the stage",
    )
    if not observed["capacity"].isdecimal():
        raise UnsupportedWindow("requires a concrete allocation")
    residence = Residence(
        candidate_values[0][1],
        stores(observed),
        mapping(observed["producer"]["time"]),
        mapping(observed["consumer"]["time"]),
        tuple(slot for _, slot in actual),
        int(observed["capacity"]),
    )
    check_residence(tuple(logical for _, logical in required), residence)
    return dict(
        source=source["kernel_key"],
        candidate=observed["kernel_key"],
        observation=hashlib.sha256(
            json.dumps(observed, sort_keys=True).encode()
        ).hexdigest(),
        schedule=checkpoint.snapshot_key,
        checker=1,
        prerequisites=checkpoint.prerequisites,
    )

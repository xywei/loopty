"""Check every guarded point of maps whose images occupy different cosets."""

import islpy as isl
import numpy as np
import pytest

from loopty import Schedule
from loopty.backends.executor import LoopyExecutor
from loopty.schedule import _common_strides
from loopty.verify.named import as_isl_set, domains_of
from test_examples import _module


def test_coupled_diamond_visits_exactly_the_union_and_runs_both_parities():
    wave = _module("wavefront_acoustic")
    source = wave.acoustic
    expressions = [
        "a=2t+i and b=2t-i",
        "a=2t+1+i and b=2t+1-i",
    ]
    text = "; ".join(
        f"{stmt.id}[t,i] -> [a,b]: {expression}"
        for stmt, expression in zip(source.term.stmts, expressions, strict=True)
    )
    scheduled = Schedule(source).affine("{ " + text + " }")
    assert scheduled.strides == {"b": "2*b_step - a"}
    # The physical common domain before the counter substitution must include
    # exactly one of the two source images at every visited point and size.
    expected = None
    for stmt, expression in zip(source.term.stmts, expressions, strict=True):
        transform = isl.Map("{ [t,i] -> [a,b]: " + expression + " }")
        image = stmt.domain.apply(transform)
        if expected is not None:
            assert expected.intersect(image).is_empty()
            expected = expected.union(image)
        else:
            expected = image
    (physical,) = domains_of(scheduled._kernel.default_entrypoint)
    assert as_isl_set(physical).is_equal(expected)
    executor = LoopyExecutor()
    for nt, nx in ((5, 6), (6, 7)):
        data = wave.initial(nt, nx)
        source(**data)
        result = executor.run(scheduled, **wave.initial(nt, nx))
        for field in ("pressure", "velocity"):
            np.testing.assert_array_equal(result[field], data[field].numpy())


@pytest.mark.parametrize(
    ("partition", "want"),
    [
        ("0, 4, 8", 4),
        ("0, 3, 6, 9", 3),
        ("0, 4, 5", 1),
    ],
)
def test_common_stride_follows_actual_displacements(partition, want):
    pieces = [
        f"[i,j]: 0<=i,j<100 and (j-i-{offset}) mod 12=0"
        for offset in partition.split(", ")
    ]
    images = isl.Set("{ " + "; ".join(pieces) + " }")
    hull = images.polyhedral_hull()
    shared = _common_strides(images, hull).to_set()
    assert images.is_subset(shared)
    assert shared.get_stride_info(1).get_stride().to_python() == want

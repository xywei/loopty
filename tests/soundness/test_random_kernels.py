"""Random kernels: Python, the interpreter and compiled code must agree.

``tests/soundness/run.py`` runs the same comparison over as many seeds as asked.
"""

from __future__ import annotations

import collections
import itertools
import os
import random

import pytest

from loopty.verify.random_kernels.families import FAMILIES, FITS, family_of, kernel_of
from loopty.verify.random_kernels.kernels import parts
from soundness import transforms
from soundness.check import check, open_queue, report, smallest
from soundness.known import expected_failures, known

pytest.importorskip("loopy")

#: The kernels compared as they stand.
SEEDS = range(4 * len(FAMILIES))
#: Of each method, how many accepted steps are run, and how many are tried for it.
ACCEPTED, TRIED = 3, 80


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    with pytest.MonkeyPatch.context() as patch:
        # the option for PoCL is not for the tests of other files
        name = "PYOPENCL_BUILD_OPTIONS"
        patch.setenv(name, os.environ.get(name, ""))
        try:
            made = open_queue()
        except cl.Error as error:
            pytest.skip(f"no OpenCL device: {error}")
        if "PoCL 7.0" in made.device.platform.version:
            pytest.skip("this PoCL has stores run twice under any option: issue 764")
        yield made


def fail(source: str, step: str, device) -> None:
    small = smallest(source, step, device)
    pytest.fail(report(small, step, check(small, step, device)), pytrace=False)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_kernel_computes_what_its_text_says(seed) -> None:
    source = kernel_of(seed)
    outcome = check(source)
    if outcome.kind == "wrong":
        fail(source, "s", None)
    if outcome.kind != "agrees":
        pytest.skip(outcome.detail)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_kernel_computes_what_its_text_says_on_a_device(seed, queue) -> None:
    source = kernel_of(seed)
    outcome = check(source, "s", queue)
    if outcome.kind == "wrong":
        fail(source, "s", queue)
    if outcome.kind != "agrees":
        pytest.skip(outcome.detail)


def steps_of(method: str, target: str):
    """Seeds and steps of ``method``, one step for each kernel it fits."""
    for seed in itertools.count():
        if method not in FITS.get(family_of(seed), (method,)):
            continue
        source = kernel_of(seed)
        rng = random.Random(seed)
        steps = transforms.steps_for(method, parts(source), rng, target)
        if steps:
            yield source, rng.choice(steps)


def holds(method: str, target: str, device) -> None:
    counts: collections.Counter = collections.Counter()
    tried = 4 * TRIED if method.endswith(" loops") else TRIED  # most are refused
    for source, step in itertools.islice(steps_of(method, target), tried):
        outcome = check(source, step, device)
        if outcome.kind == "wrong" and known(step, source) is None:
            fail(source, step, device)
        counts[outcome.kind] += 1
        if counts["agrees"] == ACCEPTED:
            break
    print(f"{method}: {dict(counts)}")
    assert counts["agrees"] == ACCEPTED, (
        f"{method} accepted {counts['agrees']} of {counts.total()} steps, so the "
        "generated kernels hardly test it"
    )


@pytest.mark.parametrize("method", sorted(transforms.STEPS))
def test_a_transform_keeps_what_the_kernel_computes(method) -> None:
    holds(method, "c", None)


@pytest.mark.parametrize("method", sorted(transforms.DEVICE))
def test_a_transform_keeps_what_the_kernel_computes_on_a_device(method, queue) -> None:
    holds(method, "opencl", queue)


def test_every_public_method_is_tried_or_says_why_not() -> None:
    methods = set(transforms.public_methods())
    tried = {name.partition(" ")[0] for name in transforms.STEPS | transforms.DEVICE}
    excused = set(transforms.NOT_TRIED)
    assert not methods - tried - excused, "no generated case, and no reason given"
    assert not (tried | excused) - methods, "no such method of Schedule"
    assert not tried & excused, "tried, and also listed as not tried"


@pytest.mark.parametrize("bug", expected_failures("c"))
def test_a_known_wrong_result(bug) -> None:
    outcome = check(bug.source, bug.step)
    assert outcome.kind != "wrong", report(bug.source, bug.step, outcome)


@pytest.mark.parametrize("bug", expected_failures("opencl"))
def test_a_known_wrong_result_on_a_device(bug, queue) -> None:
    outcome = check(bug.source, bug.step, queue)
    assert outcome.kind != "wrong", report(bug.source, bug.step, outcome)

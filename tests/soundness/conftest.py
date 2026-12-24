"""The OpenCL queue the random kernels and the kernels of old faults run on."""

from __future__ import annotations

import os

import pytest

from soundness.check import open_queue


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

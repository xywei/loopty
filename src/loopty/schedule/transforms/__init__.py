"""Loopy kernel rewriting, domain planning, OpenCL local prep, and lattice steps."""

from __future__ import annotations

from .domains import (
    _alongside as _alongside,
)
from .domains import (
    _as_set as _as_set,
)
from .domains import (
    _check_factor as _check_factor,
)
from .domains import (
    _common_strides as _common_strides,
)
from .domains import (
    _governing as _governing,
)
from .domains import (
    _image as _image,
)
from .domains import (
    _image_of_params as _image_of_params,
)
from .domains import (
    _image_set as _image_set,
)
from .domains import (
    _Inexpressible as _Inexpressible,
)
from .domains import (
    _inverse as _inverse,
)
from .domains import (
    _leading as _leading,
)
from .domains import (
    _named as _named,
)
from .domains import (
    _nested_domain_maps as _nested_domain_maps,
)
from .domains import (
    _one_basic_set as _one_basic_set,
)
from .domains import (
    _picking as _picking,
)
from .domains import (
    _Plan as _Plan,
)
from .domains import (
    _shared_image as _shared_image,
)
from .domains import (
    _shared_plan as _shared_plan,
)
from .domains import (
    _shifts as _shifts,
)
from .domains import (
    _substituted_kernel as _substituted_kernel,
)
from .domains import (
    _substitution as _substitution,
)
from .domains import (
    _unconverted_in_subscripts as _unconverted_in_subscripts,
)
from .domains import (
    _with_bound_maps as _with_bound_maps,
)
from .domains import (
    as_isl,
    domains_of,
    with_domains,
)
from .lowering import (
    _affine_kernel as _affine_kernel,
)
from .lowering import (
    _cut_for as _cut_for,
)
from .lowering import (
    _first as _first,
)
from .lowering import (
    _fused_plan as _fused_plan,
)
from .lowering import (
    _prepare_opencl_local as _prepare_opencl_local,
)
from .stepping import (
    _counted as _counted,
)
from .stepping import (
    _ranked as _ranked,
)
from .stepping import (
    _stepped as _stepped,
)
from .stepping import (
    _stepped_text as _stepped_text,
)
from .stepping import (
    _stride_of as _stride_of,
)
from .stepping import (
    _zero_base_unrolled as _zero_base_unrolled,
)

__all__ = [
    "as_isl",
    "domains_of",
    "with_domains",
]

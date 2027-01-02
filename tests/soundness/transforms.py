"""What each public ``Schedule`` method is tried with, as text.

A step is the text of an expression over ``s``, the schedule, and ``k``, the
kernel: ``s.split(k.i, 2)``. Text is what a failure prints, and what the
shrinker tries again on a smaller kernel. :data:`STEPS` has one function for
each method, which reads the names of a kernel and returns steps to try, and
one for each storage step among loop steps. :data:`NOT_TRIED` says of every other
method why it has none.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from loopty.verify.random_kernels.kernels import Parts

__all__ = ["DEVICE", "NOT_TRIED", "STEPS", "Shape", "public_methods", "steps_for"]


def public_methods() -> list[str]:
    """The public methods of ``Schedule``, its mixins included, off the class."""
    from loopty.schedule import Schedule

    return sorted(
        name
        for name in dir(Schedule)
        if not name.startswith("_") and callable(getattr(Schedule, name))
    )


@dataclass(frozen=True)
class Shape:
    """The names one step is written from, and the choices it makes."""

    parts: Parts
    rng: random.Random

    @property
    def loops(self) -> list[str]:
        return [name for name, _around, _bound in self._named()]

    @property
    def outer(self) -> list[str]:
        return [name for name, around, _bound in self._named() if not around]

    def _named(self) -> list[tuple[str, tuple[str, ...], str]]:
        """The loops whose name is the name of one loop only."""
        names = [name for name, _around, _bound in self.parts.loops]
        names += self.parts.sums
        return [loop for loop in self.parts.loops if names.count(loop[0]) == 1]

    @property
    def pairs(self) -> list[tuple[str, str]]:
        """Every loop with one directly inside it."""
        return [
            (around[-1], name) for name, around, _bound in self._named() if around
        ]

    @property
    def sums(self) -> list[str]:
        loops = [name for name, _around, _bound in self.parts.loops]
        return [name for name in self.parts.sums if name not in loops]

    @property
    def arrays(self) -> list[str]:
        # ``k._x`` is no handle
        return [name for name in self.parts.names if not name.startswith("_")]

    @property
    def read_only(self) -> list[str]:
        return [name for name in self.arrays if name not in self.parts.written]

    def has(self, element: str) -> bool:
        return any(typ == element for _name, _axes, typ in self.parts.arrays)

    def width(self) -> int:
        return self.rng.choice((2, 3, 4))

    def size_of(self, loop: str) -> str:
        """The size a loop's full range has: the first one its bound names."""
        bound = next(b for name, _around, b in self.parts.loops if name == loop)
        for name, axes, _element in self.parts.arrays:
            if bound == f"{name}.dom":
                bound = axes[0]
        return "m" if "m" in bound else "n"


Step = Callable[[Shape], list[str]]


def _each_loop(text: str) -> Step:
    return lambda x: [
        text.format(loop=f"k.{name}", w=x.width(), size=f"k.sizes.{x.size_of(name)}")
        for name in x.loops
    ]


def _each_pair(text: str) -> Step:
    return lambda x: [
        text.format(a=f"k.{a}", b=f"k.{b}", v=x.width(), w=x.width())
        for a, b in x.pairs
    ]


def _loop_and_sum(x: Shape) -> list[str]:
    return [
        f"s.interchange(k.{name}, k.{loop}, accumulate=True)"
        for name in x.sums for loop in x.loops[:2]
    ]


def _fusions(x: Shape) -> list[str]:
    tops = x.outer
    pairs = list(zip(tops, tops[1:], strict=False))
    out = [f"s.fuse(k.{a}, k.{b})" for a, b in pairs]
    out += [f"s.fuse(k.{a}, k.{b}, shift=1)" for a, b in pairs]
    if len(tops) > 2:
        out.append(f"s.fuse({', '.join('k.' + name for name in tops)})")
    return out


def _own(text: str) -> Step:
    return lambda x: [text.format(a=f"k.{name}") for name in x.parts.locals]


def _cache(method: str) -> Step:
    return lambda x: [
        f"s.{method}(k.{name}, at=k.{loop}, name='held')"
        for name in x.arrays for loop in x.outer
    ]


def _tables(x: Shape) -> list[str]:
    return [
        f"s.precompute(k.{out}.read(k.{name}), over=k.{loop}, name='held')"
        for out in x.parts.written for name in x.arrays for loop in x.loops
    ]


def _plans(x: Shape) -> list[str]:
    return [
        f"staged(s, s.part(k.{out}.read(k.{name}), over=(k.{loop},)), "
        f"at=(k.{loop},))"
        for out in x.parts.written for name in x.arrays for loop in x.loops
    ]


def _each_sum(text: str) -> Step:
    return lambda x: [
        text.format(sum=f"k.{name}", name=name, w=x.width()) for name in x.sums
    ]


def _blocks(x: Shape) -> list[str]:
    """A sum run block by block."""
    return [
        f"s.split(k.{out}.{name}, {x.width()}).running(k.{out}.{name}.outer, keep='R')"
        for name, out in x.parts.summed
    ]


def _histories(x: Shape) -> list[str]:
    """A sum with every partial sum kept."""
    return [f"s.running(k.{out}.{name}, keep='R')" for name, out in x.parts.summed]


def _stores(text: str) -> Step:
    return lambda x: [text.format(a=f"k.{name}") for name in x.parts.written]


def _folds(x: Shape) -> list[str]:
    parities = ("even_odd", "even", "odd", "alternating")
    return [
        f"s.fold_symmetric({name!r}, parity={parity!r})"
        for name in x.sums for parity in parities
    ]


def _rings(x: Shape) -> list[str]:
    return [
        f"s.ring_buffer({name!r}, {loop!r}, mode={mode!r})"
        for name in x.parts.locals for loop in x.loops
        for mode in ("registers", "modulo")
    ]


def _loop_steps(x: Shape) -> str:
    """One to three steps on the loops; a loop that is split is left alone after."""
    chain, whole = "", set(x.loops)
    for _ in range(x.rng.choice((1, 1, 2, 3))):
        moves = []
        if whole:
            loop, w = x.rng.choice(sorted(whole)), x.width()
            moves = [(f".split(k.{loop}, {w})", {loop})]
        nested = [pair for pair in x.pairs if set(pair) <= whole]
        if nested:
            a, b = x.rng.choice(nested)
            factor = x.rng.choice((-1, 1, x.width(), x.width()))
            moves += 2 * [(f".skew(k.{b}, by=k.{a}, factor={factor})", set())]
            moves += [
                (f".interchange(k.{b}, k.{a})", set()),
                (f".reorder(k.{b}, k.{a})", set()),
                (f".tile(k.{a}, k.{b}, {x.width()}, {x.width()})", {a, b}),
            ]
        tops = zip(x.outer, x.outer[1:], strict=False)
        next_to = [pair for pair in tops if set(pair) <= whole]
        if next_to:
            a, b = x.rng.choice(next_to)
            moves.append((f".fuse(k.{a}, k.{b})", {b}))
        if moves:
            move, spent = x.rng.choice(moves)
            chain, whole = chain + move, whole - spent
    return chain


def _with_loop_steps(text: str) -> Step:
    """A step on the cells of a local, ``text``, with loop steps at its ``{moves}``."""

    def steps(x: Shape) -> list[str]:
        if not x.parts.locals or not x.loops:
            return []
        # a window follows the innermost loop of the nest that fills the local
        loop = x.pairs[0][1] if x.pairs else x.loops[0]
        return list(dict.fromkeys(
            text.format(moves=_loop_steps(x), a=x.rng.choice(x.parts.locals), loop=loop)
            for _ in range(12)
        ))

    return steps


#: The steps each method is tried with. Every accepted one is run and compared.
STEPS: dict[str, Step] = {
    "affine": lambda x: [
        *_each_loop("s.affine({{{loop}: {size} - 1 - {loop}}})")(x),
        *_each_pair("s.affine({{{a}: {b}, {b}: {a}}})")(x),
    ],
    "assume": _each_loop("s.assume({size} % {w} == 0).split({loop}, {w})"),
    "auto_tile": lambda x: ["s.auto_tile(small, host_isa=False)"],
    "batch": lambda x: [
        "s.batch('copy', 3)", "s.batch('copy', 3, layout='leading')",
    ],
    "cache_private": _cache("cache_private"),
    "compile": lambda x: ["s.compile()"],
    "compile_c": lambda x: ["s.compile_c()", "s.compile_c(openmp=False, opt_level=1)"],
    "compiled": lambda x: ["s"],
    "contract after loops": _with_loop_steps("s{moves}.contract(k.{a})"),
    # after a loop step it is refused, whatever the kernel: see planted_steps.py
    "ring_buffer before loops": _with_loop_steps(
        "s.ring_buffer({a!r}, {loop!r}, mode='registers'){moves}"
    ),
    "substitute after loops": _with_loop_steps("s{moves}.substitute(k.{a})"),
    "contract": lambda x: [
        *_own("s.contract({a})")(x),
        *_own("s.contract({a}, memory='private')")(x),
        *(
            f"s.fuse(k.{a}, k.{b}).contract(k.{name})"
            for a, b in zip(x.outer, x.outer[1:], strict=False)
            for name in x.parts.locals
        ),
    ],
    "expand_reduction": lambda x: [
        *_stores("s.expand_reduction({a})")(x),
        *_each_sum("s.expand_reduction({sum})")(x),
    ],
    "fast_path": _each_loop(
        "s.fast_path(Divisible('n', {w}), lambda s: s.split({loop}, {w}))"
    ),
    "fold_symmetric": _folds,
    "fuse": _fusions,
    "implement": lambda x: [
        f"s.implement(k.y, using=fused, inputs=(k.{a}, k.{b}, k.{c}))"
        for a in "abc" for b in "abc" for c in "abc"
        if len({a, b, c}) == 3 and {a, b, c} <= set(x.arrays)
    ],
    "interchange": lambda x: [
        *_each_pair("s.interchange({b}, {a})")(x), *_loop_and_sum(x),
    ],
    "materialize": _plans,
    "pack": lambda x: [
        f"s.pack(k.{name}, tile=(4, 4), micro_tile=(2, 2))" for name in x.read_only
    ],
    "parallel": _each_loop("s.parallel({loop})"),
    "parallelize": _each_loop("s.parallelize({loop})"),
    "part": _plans,
    "precision": lambda x: ["s.precision('fp32', strict=False)"],
    "precompute": _tables,
    "prioritize": _each_pair("s.prioritize({b}, {a})"),
    "realize": lambda x: [
        *_stores("s.realize({a})")(x),
        *(
            f"s.split(k.{name}, 4).simd(k.{name}.inner).realize(k.{out})"
            for name in x.sums for out in x.parts.written
        ),
    ],
    "tile_sums": lambda x: [
        *_each_loop("s.tile_sums({loop}, {w})")(x),
        *_each_loop("s.tile_sums({loop}, 4).parallel({loop}.outer)")(x),
    ],
    "reorder": _each_pair("s.reorder({b}, {a})"),
    "rename": _own("s.rename({a})"),
    "retarget": _each_loop("s.split({loop}, {w}).retarget('opencl').retarget('c')"),
    "ring_buffer": _rings,
    "rewrite": lambda x: [
        f"s.rewrite(k.{name}, by=two_passes{keep})"
        for name in x.parts.written for keep in ("", ", keep=('V',)")
    ],
    "running": lambda x: [*_blocks(x), *_histories(x)],
    "split_reduce": lambda x: [
        f"{step}.split_reduce({step.split('running(')[1].split(',')[0]}, parts=2)"
        for step in _blocks(x)
    ],
    "simd": _each_loop("s.simd({loop})"),
    "set_memory": _own("s.set_memory({a}, 'private')"),
    "skew": lambda x: [
        *_each_pair("s.skew({b}, by={a})")(x),
        *_each_pair("s.skew({b}, by={a}).tile({a}, {b}, {v}, {w})")(x),
        *_each_pair("s.skew({b}, by={a}, factor=-1)")(x),
    ],
    "specialize": lambda x: ["s.specialize({T: np.float64})"] * x.has("T"),
    "specialize_when": _each_loop(
        "s.specialize_when(Divisible('n', {w}), lambda s: s.split({loop}, {w}))"
    ),
    "split": lambda x: [
        *_each_loop("s.split({loop}, {w})")(x),
        *_each_loop("s.split({loop}, {w}).interchange({loop}.inner, {loop}.outer)")(x),
        *_each_sum("s.split({sum}, {w})")(x),
    ],
    # the inputs are small whole numbers, which the first two formats hold
    "quantize_storage": lambda x: [
        f"s.quantize_storage(k.{name}, {kind!r}, scale={scale!r}, compute_dtype='fp64')"
        for name in x.read_only
        for kind in ("fp16", "bf16")
        for scale in ("per_row", "per_array", None)
    ] * x.has("Real"),
    "split_complex": lambda x: ["s.split_complex()"] * x.has("np.complex128"),
    "storage": _plans,
    "substitute": _own("s.substitute({a})"),
    "tag": _each_loop("s.split({loop}, {w}).tag({loop}.inner, 'ilp')"),
    "tile": _each_pair("s.tile({a}, {b}, {v}, {w})"),
    "tile_image": _each_pair(
        "s.tile_image({{k.loops.u: {a} + {b}}}, {{k.loops.u: {w}}}, within=({a}, {b}))"
    ),
    "tile_waterfall": lambda x: [
        f"s.tile_waterfall({name!r}, widths=(4, 2, 1))" for name in x.loops
    ],
    "unroll": _each_loop("s.unroll({loop}, {w})"),
    "vectorize": lambda x: [
        *_each_loop("s.vectorize({loop}, 4)")(x),
        *_each_sum("s.vectorize({sum}, 4)")(x),
    ],
    "with_host_isa": lambda x: ["s.with_host_isa()"],
}


#: The steps that need an OpenCL queue: these methods' and more of the others'.
DEVICE: dict[str, Step] = {
    "alias_scratchpads": lambda x: [
        f"s.contract(k.{a}, lambda i, j: (0, 0), memory='local')"
        f".contract(k.{b}, lambda i, j: (0, 0), memory='local')"
        f".alias_scratchpads(k.{a}, k.{b}).on_groups(k.{loop})"
        for a, b in zip(x.parts.locals, x.parts.locals[1:], strict=False)
        for loop in x.outer
    ],
    "atomic": lambda x: [
        f"s.atomic(k.{name}).on_items(k.{loop})"
        for name in x.parts.written for loop in x.outer
    ],
    "batch": lambda x: [
        f"s.batch('copy', 3, layout={layout!r}).on_groups(k.{loop})"
        for loop in x.outer for layout in ("trailing", "leading")
    ],
    "beside": lambda x: [
        f"s.beside(k.{a}, k.{b})"
        for a, b in zip(x.outer, x.outer[1:], strict=False) if "." in a
    ],
    "cache_local": lambda x: [
        f"{step}.on_groups(k.{loop})"
        for loop in x.outer for step in _cache("cache_local")(x) if f"k.{loop}," in step
    ],
    "compiled": lambda x: ["s"],
    "contract": lambda x: [
        f"s.contract(k.{name}, memory='private').on_groups(k.{loop})"
        for name in x.parts.locals for loop in x.outer
    ],
    "fuse_stages": lambda x: [
        f"s.fuse_stages((k.{a}, k.{b}), shared=(k.{name},), memory='private')"
        for a, b in zip(x.outer, x.outer[1:], strict=False) for name in x.parts.locals
    ],
    "launch": lambda x: ["lambda **given: s.launch(queue, **given)"],
    "on_groups": _each_loop("s.on_groups({loop})"),
    "on_items": lambda x: [
        *_each_loop("s.on_items({loop})")(x),
        *_each_loop(
            "s.split({loop}, {w}).on_groups({loop}.outer).on_items({loop}.inner)"
        )(x),
    ],
    "parallel_for": _each_loop("s.parallel_for({loop}, local_size={w})"),
    "parallel_reduce": _each_sum("s.parallel_reduce({sum}, {w})"),
    "set_memory": lambda x: [
        f"s.set_memory(k.{name}, 'local').on_groups(k.{loop})"
        for name in x.parts.locals for loop in x.outer
    ],
    "vectorize": _each_loop("s.vectorize({loop}, 4)"),
}

#: Methods without a generated case, each with the reason.
_READS = "it reads the schedule and changes no kernel"
_CUDA = "only the CUDA target takes it, and these tests have no CUDA device"
_ROUNDS = "its result is approximate; test_approximate_steps compares within a bound"
NOT_TRIED: dict[str, str] = {
    **dict.fromkeys(
        (
            "arena_plan", "artifact_facts", "audit_conditioning", "build_aot",
            "certify", "check_cancellation", "check_contracts", "compile_cuda",
            "compile_opencl",
            "compile_wasm", "conditioning_report", "cross_check",
            "distribute_mpi", "emit_c", "emit_cuda_driver", "enforce_contracts",
            "example", "explain", "fact_id", "facts", "fit_budget", "listing",
            "loop", "loop_names", "minimal_order", "overlap_mpi_halo",
            "precision_report", "profile",
            "prove_value", "region", "region_lineage", "regions",
            "require_buildable", "roofline", "scheduled_facts", "show_regions",
            "storage_facts", "store", "strict_soundness",
            "suggest_optimizations", "to_aot_spec", "tolerance_report",
            "verify_numerics", "waive", "wasm_arena_layout",
        ),
        _READS,
    ),
    **dict.fromkeys(("mma_tile", "swizzle_local", "warp_specialize"), _CUDA),
    **dict.fromkeys(("offset", "quantize", "tabulate"), _ROUNDS),
    "use_tensor_core": "it takes sums of products of bytes, which no generated kernel "
    "has; test_tensor_core.py compares random bytes of every signedness",
    "apply_preset": "it composes named presets over target-specific schedules; "
    "test_presets_and_c_cache.py tests every preset end to end",
    **dict.fromkeys(
        (
            "chunk_ragged", "double_buffer", "fission", "hoist_invariant",
            "on_region", "optimize_lir", "overlap_comm", "parallelize_disjoint",
            "schedule_dynamic", "split_roles", "stage_gather",
        ),
        "it operates on LIR regions outside random polyhedral kernels; "
        "test_lir_schedule.py, test_u2a_unified_kernel_and_regions.py, and "
        "test_non_polyhedral_ux_and_multilayer.py test it",
    ),
    **dict.fromkeys(
        ("equilibrate_edges", "propagate_layouts", "prune_dead_slices"),
        "it transforms multi-stage schedules; multi-stage test suites check parity",
    ),
    **dict.fromkeys(
        ("scale_output", "with_epilogue", "with_prologue"),
        "it fuses a caller-supplied operation that changes the kernel's result; "
        "test_natural_boundaries_pilot1.py checks parity and strict C99 readback",
    ),
    "with_compiler_hint": "opt-in backend compiler hints/quirks; "
    "test_v023_ergonomics.py and test_compiler_quirks.py check parity and readback",
    "with_ftz": "opt-in fp_relaxed MXCSR subnormal flushing; "
    "test_v020_w3_linalg_special_csr.py checks parity, speedup, and MXCSR restore",
}


def steps_for(method: str, parts: Parts, rng: random.Random, target: str) -> list[str]:
    """The steps ``method`` is tried with on a kernel with these names."""
    table = STEPS if target == "c" else DEVICE
    return table[method](Shape(parts, rng)) if method in table else []

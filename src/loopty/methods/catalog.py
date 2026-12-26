"""Core descriptor and registry types for :mod:`loopty.methods`.

This module stays strictly lightweight: importing it loads neither ``loopy``
nor ``islpy`` nor ``pyopencl``. Heavy compiler and runtime modules are loaded
lazily only when a method's kernel, schedule, or compiled artifact is requested.
"""

from __future__ import annotations

import difflib
import importlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_REGISTRY",
    "Method",
    "MethodRegistry",
    "MethodSpec",
    "get_method",
    "list_methods",
    "register_method",
    "search_methods",
]

#: Built-in domain modules discovered lazily by :class:`MethodRegistry`.
BUILTIN_DOMAINS: tuple[str, ...] = (
    "fft",
    "krylov",
    "linalg",
    "ml",
    "ode",
    "parallel",
    "quadrature",
    "sparse",
    "special",
    "stencil",
)

_COMPILE_KWARG_NAMES: frozenset[str] = frozenset(
    {"queue", "static_inputs", "checking_once", "auto_check_once"}
)


def _import_dotted(ref: str) -> Any:
    """Import and return the Python object named by ``'module.path.attr'``."""
    if "." not in ref:
        return importlib.import_module(ref)
    module_name, attr_name = ref.rsplit(".", 1)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        # Allow bare module paths such as "lanky.known" or "lanky.hpc".
        return importlib.import_module(ref)
    if not hasattr(module, attr_name):
        raise AttributeError(
            f"module {module_name!r} has no attribute {attr_name!r} "
            f"(requested by {ref!r})"
        )
    return getattr(module, attr_name)


def _is_loopty_ir_callable(obj: Any) -> bool:
    """Return True if ``obj`` is already a traced Loopty ``Kernel`` or ``Program``."""
    cls_name = type(obj).__name__
    return cls_name in ("Kernel", "Program") and hasattr(obj, "term")


@dataclass(frozen=True)
class MethodSpec:
    """Mathematical specification and ``lanky`` cross-link for a numerical method.

    Attributes
    ----------
    lanky_ref:
        Dotted path into ``lanky`` (or a verified claim module) naming the
        mathematical specification, correctness theorem, or rounding bound
        associated with this method, e.g. ``"lanky.known.horner_rounding_bound"``
        or ``"lanky.hpc.exclusive_scan_monotone"``.
    lanky_object:
        Optional directly imported ``lanky`` claim, condition, or constructive
        definition. When present, :meth:`resolve` returns it directly.
    preconditions:
        Human-readable mathematical preconditions required for soundness or
        convergence (e.g. ``"A is symmetric positive definite"``).
    invariants:
        Mathematical postconditions, conservation laws, or accuracy invariants
        maintained by the method.
    lanky_fallbacks:
        Optional compatible ``lanky`` dotted paths consulted when ``lanky_ref``
        targets a newer ``lanky`` release than the one currently installed.
    """

    lanky_ref: str
    lanky_object: Any = None
    preconditions: tuple[str, ...] = ()
    invariants: tuple[str, ...] = ()
    lanky_fallbacks: tuple[str, ...] = ()

    def resolve(self, *, strict: bool = False) -> Any:
        """Resolve and return the linked ``lanky`` specification object.

        Parameters
        ----------
        strict:
            If True, require ``lanky_ref`` itself to resolve without consulting
            ``lanky_fallbacks``.
        """
        if self.lanky_object is not None:
            return self.lanky_object

        candidates = (
            (self.lanky_ref,)
            if strict
            else (self.lanky_ref, *self.lanky_fallbacks)
        )
        errors: list[str] = []
        for ref in candidates:
            try:
                return _import_dotted(ref)
            except (ImportError, AttributeError) as exc:
                errors.append(f"{ref}: {exc}")

        joined = "; ".join(errors)
        raise ImportError(
            f"Could not resolve lanky specification {self.lanky_ref!r} ({joined})"
        )


def _assert_results_close(
    got: Any,
    expected: Any,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Recursively compare compiled outputs against a NumPy/exact reference."""
    import numpy as np

    if hasattr(got, "x") and not isinstance(got, (np.ndarray, dict, tuple, list)):
        got = got.x
    if hasattr(expected, "x") and not isinstance(
        expected, (np.ndarray, dict, tuple, list)
    ):
        expected = expected.x

    if isinstance(expected, Mapping):
        if not isinstance(got, Mapping):
            raise AssertionError(
                f"Expected mapping result with keys {sorted(expected)}, "
                f"got {type(got).__name__}"
            )
        for key, exp_val in expected.items():
            if key not in got:
                raise AssertionError(f"Missing output key {key!r} in compiled result")
            _assert_results_close(got[key], exp_val, rtol=rtol, atol=atol)
        return

    if isinstance(expected, tuple):
        if not isinstance(got, (tuple, list)) or len(got) != len(expected):
            raise AssertionError(
                f"Expected {len(expected)}-tuple result, got {type(got).__name__}"
            )
        for g_item, e_item in zip(got, expected, strict=True):
            _assert_results_close(g_item, e_item, rtol=rtol, atol=atol)
        return

    got_arr = got.numpy() if hasattr(got, "numpy") else np.asarray(got)
    exp_arr = expected.numpy() if hasattr(expected, "numpy") else np.asarray(expected)
    np.testing.assert_allclose(got_arr, exp_arr, rtol=rtol, atol=atol)


@dataclass(frozen=True)
class Method:
    """Descriptor for a verified, schedulable numerical method in :mod:`loopty.methods`.

    Attributes
    ----------
    name:
        Unique registry identifier (e.g. ``"cg"``, ``"gemm"``, ``"spmv_csr"``).
    domain:
        Catalogue domain (e.g. ``"krylov"``, ``"linalg"``, ``"sparse"``,
        ``"special"``, ``"parallel"``, ``"stencil"``, ``"ml"``).
    summary:
        One-line description of the numerical method.
    kernel:
        Declarative Loopty ``@kernel``, ``@program``, or callable factory
        returning one (or a mapping of building-block kernels for composite
        solvers).
    spec:
        :class:`MethodSpec` linking this method to ``lanky`` and stating its
        preconditions and invariants.
    reference:
        Optional pure-NumPy / exact differential reference callable.
    schedule_builder:
        Optional checked schedule preset builder ``(target="c", **opts) -> Schedule``
        (or mapping of schedules for multi-kernel methods).
    complexity:
        Asymptotic arithmetic/memory complexity note (e.g. ``"O(2 M N K) flops"``).
    runner:
        Optional compiled execution driver ``(*args, target="c", **kwargs)``
        used by :meth:`check_parity` for composite solvers or convenience
        wrappers.
    """

    name: str
    domain: str
    summary: str
    kernel: Any
    spec: MethodSpec
    reference: Callable[..., Any] | None = None
    schedule_builder: Callable[..., Any] | None = None
    complexity: str = ""
    runner: Callable[..., Any] | None = None

    def resolve_kernel(self, *args: Any, **kwargs: Any) -> Any:
        """Return the underlying ``@kernel`` / ``@program`` (calling a factory)."""
        if _is_loopty_ir_callable(self.kernel):
            if args or kwargs:
                raise TypeError(
                    f"Method {self.name!r} kernel is already concrete and takes "
                    "no factory arguments"
                )
            return self.kernel
        if callable(self.kernel):
            return self.kernel(*args, **kwargs)
        return self.kernel

    def schedule(self, target: str = "c", **opts: Any) -> Any:
        """Build a checked ``Schedule`` (or schedule map) for ``target``."""
        if self.schedule_builder is not None:
            return self.schedule_builder(target=target, **opts)
        from loopty import Schedule

        knl = self.resolve_kernel()
        if isinstance(knl, Mapping):
            return {k: Schedule(v, target=target, **opts) for k, v in knl.items()}
        return Schedule(knl, target=target, **opts)

    def compile(self, target: str = "c", **opts: Any) -> Any:
        """Compile this method's checked schedule for ``target``."""
        compile_opts = {
            k: v for k, v in opts.items() if k in _COMPILE_KWARG_NAMES
        }
        sched_opts = {
            k: v for k, v in opts.items() if k not in _COMPILE_KWARG_NAMES
        }
        built = self.schedule(target=target, **sched_opts)
        if isinstance(built, Mapping):
            return {k: s.compile(**compile_opts) for k, s in built.items()}
        if hasattr(built, "compile"):
            return built.compile(**compile_opts)
        return built

    def resolve_lanky_spec(self, *, strict: bool = False) -> Any:
        """Resolve and return the linked ``lanky`` specification object."""
        return self.spec.resolve(strict=strict)

    def check_parity(
        self,
        *args: Any,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        target: str = "c",
        **kwargs: Any,
    ) -> Any:
        """Run the compiled method on ``target`` and check parity with ``reference``.

        Returns the compiled method's result after asserting numerical agreement
        against :attr:`reference` within ``(rtol, atol)``.
        """
        if self.reference is None:
            raise ValueError(
                f"Method {self.name!r} defines no reference implementation"
            )
        expected = self.reference(*args, **kwargs)
        if self.runner is not None:
            got = self.runner(*args, target=target, **kwargs)
        else:
            compiled = self.compile(target=target)
            got = compiled(*args, **kwargs)
        _assert_results_close(got, expected, rtol=rtol, atol=atol)
        return got


@dataclass
class MethodRegistry:
    """Discoverable registry of verified numerical methods."""

    _methods: dict[str, Method] = field(default_factory=dict)
    _loaded_domains: set[str] = field(default_factory=set)
    _builtin_domains: tuple[str, ...] = BUILTIN_DOMAINS

    def _ensure_domain(self, domain: str) -> None:
        if domain in self._loaded_domains:
            return
        if domain in self._builtin_domains:
            self._loaded_domains.add(domain)
            mod = importlib.import_module(f"loopty.methods.{domain}")
            registrar = getattr(mod, "register_methods", None)
            if callable(registrar):
                registrar(self)

    def _ensure_all(self) -> None:
        for domain in self._builtin_domains:
            self._ensure_domain(domain)

    def register_method(self, method: Method, *, replace: bool = False) -> Method:
        """Register a :class:`Method` in this registry."""
        if not isinstance(method, Method):
            raise TypeError(
                "register_method expects a Method instance, "
                f"got {type(method).__name__}"
            )
        if not replace and method.name in self._methods:
            existing = self._methods[method.name]
            if existing is method:
                return method
            raise ValueError(
                f"Method {method.name!r} is already registered "
                f"(domain={existing.domain!r}); pass replace=True to overwrite"
            )
        self._methods[method.name] = method
        return method

    def get_method(self, name: str) -> Method:
        """Look up a registered :class:`Method` by exact name."""
        if name not in self._methods:
            self._ensure_all()
        if name not in self._methods:
            close = difflib.get_close_matches(name, self._methods.keys(), n=3)
            hint = (
                f"; did you mean {', '.join(repr(c) for c in close)}?"
                if close
                else ""
            )
            raise KeyError(f"Unknown method {name!r}{hint}")
        return self._methods[name]

    def list_methods(self, domain: str | None = None) -> tuple[Method, ...]:
        """List registered methods, optionally filtered by ``domain``."""
        if domain is None:
            self._ensure_all()
            items: Iterable[Method] = self._methods.values()
        else:
            self._ensure_domain(domain)
            items = (m for m in self._methods.values() if m.domain == domain)
        return tuple(sorted(items, key=lambda m: (m.domain, m.name)))

    def search_methods(self, query: str) -> tuple[Method, ...]:
        """Case-insensitive substring search over names, domains, and specs."""
        self._ensure_all()
        needle = query.strip().lower()
        if not needle:
            return self.list_methods()
        matched: list[Method] = []
        for method in self._methods.values():
            haystack = " ".join(
                (
                    method.name,
                    method.domain,
                    method.summary,
                    method.complexity,
                    method.spec.lanky_ref,
                    *method.spec.preconditions,
                    *method.spec.invariants,
                )
            ).lower()
            if needle in haystack:
                matched.append(method)
        return tuple(sorted(matched, key=lambda m: (m.domain, m.name)))

    def domains(self) -> tuple[str, ...]:
        """Return sorted names of all domains present in the registry."""
        self._ensure_all()
        return tuple(sorted({m.domain for m in self._methods.values()}))


#: Process-wide default numerical methods registry.
DEFAULT_REGISTRY = MethodRegistry()


def register_method(method: Method, *, replace: bool = False) -> Method:
    """Register ``method`` in :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.register_method(method, replace=replace)


def get_method(name: str) -> Method:
    """Retrieve a registered :class:`Method` by name from :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.get_method(name)


def list_methods(domain: str | None = None) -> tuple[Method, ...]:
    """List registered methods in :data:`DEFAULT_REGISTRY`, optionally by domain."""
    return DEFAULT_REGISTRY.list_methods(domain=domain)


def search_methods(query: str) -> tuple[Method, ...]:
    """Search :data:`DEFAULT_REGISTRY` by name, domain, summary, or ``lanky`` ref."""
    return DEFAULT_REGISTRY.search_methods(query)

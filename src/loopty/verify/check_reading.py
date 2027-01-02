"""Read the text of a size check back, and decide what it implies.

A check is code, in Python or in C, that runs before a kernel. It is worth
something only if every size it lets through satisfies the condition it stands for.
Here its text is read again, by other code than wrote it, as the set of sizes that
pass. Isl then decides whether that set lies inside the condition.

C computes in 64 bits. :func:`largest_size_in_64_bits` bounds the sizes for which
no step of a check overflows, and the check refuses larger ones.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import islpy as isl

__all__ = [
    "Reading",
    "Unreadable",
    "as_set",
    "check_of_set",
    "implies",
    "largest_size_in_64_bits",
    "sizes_passing",
]

Language = Literal["python", "c"]

_INT64_MAX = 2**63 - 1
_NOT = "loopty_not"
_FLOOR_HELPERS = {"loopty_ec_floordiv": "//", "loopty_ec_floormod": "%"}


class Unreadable(ValueError):
    """The text uses something this reader has no meaning for."""


@dataclass(frozen=True)
class Reading:
    """Whether a check implies its condition: ``True``, ``False`` or not decided."""

    implied: bool | None
    #: Sizes that pass the check and break the condition, or why nothing is decided.
    why: str = ""


def _parse(text: str, language: Language) -> ast.expr:
    if language == "c":
        text = text.replace("(int64_t)", " ")
        text = re.sub(r"\b(\d+)(?:LL|L|ll|l)\b", r"\1", text)
        # a call binds as tightly as ! does, and Python's ``not`` does not
        text = re.sub(r"!\s*(?=\()", f" {_NOT}", text)
        text = text.replace("&&", " and ").replace("||", " or ")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise Unreadable(f"{text!r} is not an expression") from exc


def _names(tree: ast.expr) -> set[str]:
    called = {
        id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and id(node) not in called
    }


class _Reader:
    """Evaluates a parsed check over isl's piecewise affine functions."""

    def __init__(
        self,
        names: Iterable[str],
        language: Language,
        values: Mapping[str, ast.expr],
    ) -> None:
        import islpy as isl

        self.isl = isl
        self.language = language
        self.values = values
        space = isl.Space.create_from_names(
            isl.DEFAULT_CONTEXT, set=[], params=sorted(names)
        )
        self.local = isl.LocalSpace.from_space(space)
        self.at = {name: axis for axis, name in enumerate(sorted(names))}

    def constant(self, value: int) -> isl.PwAff:
        isl = self.isl
        val = isl.Val.read_from_str(isl.DEFAULT_CONTEXT, str(value))
        zero = isl.Aff.zero_on_domain(self.local)
        return isl.PwAff.from_aff(zero.set_constant_val(val))

    @property
    def space(self) -> Any:
        return self.local.get_space()

    def number(self, node: ast.expr) -> isl.PwAff:
        isl = self.isl
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return self.constant(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.values:
                return self.number(self.values[node.id])
            return isl.PwAff.from_aff(
                isl.Aff.var_on_domain(
                    self.local, isl.dim_type.param, self.at[node.id]
                )
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.number(node.operand).neg()
        if isinstance(node, ast.BinOp):
            left = self.number(node.left)
            if isinstance(node.op, ast.Add):
                return left.add(self.number(node.right))
            if isinstance(node.op, ast.Sub):
                return left.sub(self.number(node.right))
            if isinstance(node.op, ast.Mult):
                right = self.number(node.right)
                if not (left.is_cst() or right.is_cst()):
                    raise Unreadable("a product of two sizes")
                return left.mul(right)
            if self.language == "c" and isinstance(node.op, ast.Div | ast.Mod):
                # C rounds a quotient toward zero
                divisor = self.constant(_divisor(node.right))
                if isinstance(node.op, ast.Div):
                    return left.tdiv_q(divisor)
                return left.tdiv_r(divisor)
            if self.language == "python" and isinstance(
                node.op, ast.FloorDiv | ast.Mod
            ):
                return self.floored(left, node.op, _divisor(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if self.language == "c" and name in _FLOOR_HELPERS and len(node.args) == 2:
                op = ast.Mod() if _FLOOR_HELPERS[name] == "%" else ast.FloorDiv()
                return self.floored(
                    self.number(node.args[0]), op, _divisor(node.args[1])
                )
            if self.language == "python" and name in ("min", "max") and node.args:
                first, *rest = (self.number(each) for each in node.args)
                for each in rest:
                    first = first.min(each) if name == "min" else first.max(each)
                return first
        raise Unreadable(ast.unparse(node))

    def floored(self, left: isl.PwAff, op: ast.operator, divisor: int) -> isl.PwAff:
        val = self.isl.Val.read_from_str(self.isl.DEFAULT_CONTEXT, str(divisor))
        if isinstance(op, ast.Mod):
            return left.mod_val(val)
        return left.scale_down_val(val).floor()

    def passing(self, node: ast.expr) -> isl.Set:
        if isinstance(node, ast.BoolOp):
            first, *rest = (self.passing(each) for each in node.values)
            for each in rest:
                both = isinstance(node.op, ast.And)
                first = first.intersect(each) if both else first.union(each)
            return first
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.passing(node.operand).complement()
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == _NOT
            and len(node.args) == 1
        ):
            return self.passing(node.args[0]).complement()
        if isinstance(node, ast.Compare):
            out = self.isl.Set.universe(self.space)
            left = self.number(node.left)
            if self.language == "c" and len(node.ops) > 1:
                raise Unreadable("a chained comparison, which C reads otherwise")
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                right = self.number(comparator)
                compare: Callable[..., isl.Set] | None = {
                    ast.Eq: left.eq_set,
                    ast.NotEq: left.ne_set,
                    ast.Lt: left.lt_set,
                    ast.LtE: left.le_set,
                    ast.Gt: left.gt_set,
                    ast.GtE: left.ge_set,
                }.get(type(op))
                if compare is None:
                    raise Unreadable(ast.unparse(node))
                out = out.intersect(compare(right))
                left = right
            return out
        raise Unreadable(ast.unparse(node))


def _divisor(node: ast.expr) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
        return node.value
    raise Unreadable("a division by something other than a positive number")


def sizes_passing(
    text: str,
    *,
    language: Language = "python",
    values: Mapping[str, str] | None = None,
) -> isl.Set:
    """The sizes for which ``text`` is true, over isl's unbounded integers.

    ``values`` gives names a meaning: ``{"n": "4*k"}`` reads ``n`` as ``4*k``. Raises
    :class:`Unreadable` for anything that is not affine in the sizes.
    """
    if values and language != "python":
        raise TypeError("values are for a check in Python")
    tree = _parse(text, language)
    given = {
        name: _parse(value, "python")
        for name, value in (values or {}).items()
        if name in _names(tree)
    }
    names = (_names(tree) - given.keys()).union(*map(_names, given.values()))
    # a value may use a name that means another size in the text
    own = {name: f"_{name}_of_the_caller" for name in names}
    meaning: dict[str, ast.expr] = {
        name: ast.Name(id=mine) for name, mine in own.items()
    }
    for name, value in given.items():
        meaning[name] = _Renamed(own).visit(value)
    passing = _Reader(own.values(), language, meaning).passing(tree).params()
    for name, mine in own.items():
        passing = _rename(passing, mine, name)
    return passing


class _Renamed(ast.NodeTransformer):
    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return ast.Name(id=self.names.get(node.id, node.id))


def _rename(passing: isl.Set, old: str, new: str) -> isl.Set:
    import islpy as isl

    axis = passing.find_dim_by_name(isl.dim_type.param, old)
    return passing.set_dim_name(isl.dim_type.param, axis, new)


def implies(
    check: str,
    condition: str | isl.Set,
    *,
    language: Language = "python",
) -> Reading:
    """Decide whether all sizes that pass ``check`` satisfy ``condition``.

    ``condition`` is isl text over the same names, ``"n mod 4 = 0"``, or a set.
    """
    import islpy as isl

    try:
        passing = sizes_passing(check, language=language)
        if isinstance(condition, str):
            condition = as_set(condition)
        wanted = condition.params()
        passing = passing.align_params(wanted.get_space())
        wanted = wanted.align_params(passing.get_space())
        broken = passing.subtract(wanted)
        if broken.is_empty():
            return Reading(True)
        at = broken.sample_point()
        return Reading(
            False,
            ", ".join(
                f"{at.get_space().get_dim_name(isl.dim_type.param, axis)} = "
                f"{at.get_coordinate_val(isl.dim_type.param, axis).to_python()}"
                for axis in range(at.get_space().dim(isl.dim_type.param))
            ),
        )
    except Unreadable as exc:
        return Reading(None, str(exc))
    except isl.Error as exc:
        return Reading(None, f"isl: {exc}")


def as_set(condition: str) -> isl.Set:
    """The sizes that satisfy ``condition``, in isl's own notation."""
    import islpy as isl

    names = sorted(set(re.findall(r"[^\W\d]\w*", condition)) - _ISL_WORDS)
    return isl.Set(f"[{', '.join(names)}] -> {{ : {condition} }}")


def check_of_set(wanted: isl.Set) -> str:
    """A C check, over 64-bit integers, that lets through only sizes in ``wanted``.

    Isl writes the check. It is read back here, and a check that would accept more
    raises ``RuntimeError``.
    """
    import islpy as isl

    wanted = wanted.params().coalesce()
    build = isl.AstBuild.from_context(isl.Set.universe(wanted.get_space()))
    text = build.expr_from_set(wanted).to_C_str()
    try:
        largest = largest_size_in_64_bits(text)
        names = sorted(_names(_parse(text, "c")))
    except Unreadable:
        return text
    if largest is None:
        raise ValueError(f"64-bit integers cannot check {text}")
    if largest < _INT64_MAX:
        small = " && ".join(f"{name} <= {largest}LL" for name in names)
        text = f"{small} && ({text})"
    found = implies(text, wanted, language="c")
    if found.implied is False:
        raise RuntimeError(
            f"the check {text} accepts {found.why}, which {wanted} excludes. "
            "This is a bug in loopty"
        )
    return text


_ISL_WORDS = frozenset(
    "and or not mod floor floord ceil ceild exists min max implies".split()
)


def largest_size_in_64_bits(check: str, *, language: Language = "c") -> int | None:
    """The largest ``b`` of the form ``2**k - 1`` such that no step of ``check``
    leaves 64 bits while every size is in ``0 <= n <= b``. ``None`` if there is none.
    """
    tree = _parse(check, language)

    def largest(node: ast.AST, size: int) -> int:
        """A bound for the magnitude of ``node``; raises where a step passes 2**63."""
        inner = [largest(each, size) for each in ast.iter_child_nodes(node)]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = abs(node.value)
        elif isinstance(node, ast.Name):
            value = 0 if node.id in (*_FLOOR_HELPERS, _NOT) else size
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            value = inner[0] * inner[2]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub):
            value = inner[0] + inner[2]
        elif isinstance(node, ast.BinOp | ast.Call | ast.Compare | ast.BoolOp):
            # a remainder is below its divisor, a floored quotient at most one further
            # from zero than the number it divides
            value = max(inner) + isinstance(node, ast.Call)
        else:
            value = max(inner, default=0)
        if value > _INT64_MAX:
            raise OverflowError
        return value

    for bits in range(63, 0, -1):
        try:
            largest(tree, 2**bits - 1)
        except OverflowError:
            continue
        return 2**bits - 1
    return None

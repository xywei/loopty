"""What a body's bytecode says about the statement running it."""

from __future__ import annotations

import dis
import functools
import sys
import types
from typing import Any

__all__ = [
    "UNKNOWN_CALL",
    "called_function",
    "for_targets",
    "loops_back",
    "normalize_offset",
    "overwritten_before_read",
    "starts_a_for",
]

#: Instructions that do nothing here: ``NOT_TAKEN``, which 3.14 puts after a
#: conditional jump, ``NOP``, and ``EXTENDED_ARG``, the high bits of the next
#: instruction's argument, which a jump over a long loop body needs: ``GET_ITER``
#: is followed by ``EXTENDED_ARG`` and then ``FOR_ITER`` where the body is
#: longer than 255 instructions.
_INERT = ("NOT_TAKEN", "NOP", "EXTENDED_ARG")

#: The instructions that end a statement, or start a loop's next pass, which
#: the evaluation of a condition has none of.
_STATEMENT_ENDS = (
    *("STORE_FAST", "STORE_NAME", "STORE_GLOBAL", "STORE_DEREF", "STORE_ATTR"),
    *("STORE_SUBSCR", "STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST"),
    *("POP_TOP", "FOR_ITER", "END_FOR", "POP_ITER", "JUMP_FORWARD"),
    *("JUMP_BACKWARD", "RETURN_VALUE"),
)

#: The instructions that store one name, the target of a ``for`` or a part
#: of it.
_STORES = ("STORE_FAST", "STORE_NAME", "STORE_GLOBAL", "STORE_DEREF")


@functools.lru_cache(maxsize=256)
def _instructions(code: Any) -> tuple[tuple[Any, ...], dict[int, int]]:
    """The instructions of a code object, and an offset-to-index table."""
    listing = tuple(dis.get_instructions(code))
    index_of = {instruction.offset: index for index, instruction in enumerate(listing)}
    return listing, index_of


@functools.lru_cache(maxsize=4096)
def normalize_offset(code: Any, offset: int) -> int:
    """Normalize a bytecode offset back to its owning instruction's start."""
    if offset < 0:
        return offset
    listing, index_of = _instructions(code)
    if offset in index_of or not listing:
        return offset
    lo, hi = 0, len(listing) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if listing[mid].offset <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    if hi >= 0:
        return listing[hi].offset
    return offset


def _next(listing: tuple[Any, ...], position: int) -> int:
    """The index of the first instruction from ``position`` on that does something."""
    while position < len(listing) and listing[position].opname in _INERT:
        position += 1
    return position


@functools.lru_cache(maxsize=1024)
def for_targets(code: Any, offset: int) -> tuple[str, ...] | None:
    """The names the ``for`` at ``offset`` of ``code`` binds, or ``None``."""
    listing, index_of = _instructions(code)
    position = index_of.get(normalize_offset(code, offset))
    if position is None:
        return None
    current = listing[position]
    if current.opname == "GET_ITER":
        after = _next(listing, position + 1)
        if after >= len(listing):
            return None
        if listing[after].opname == "FOR_ITER":
            return _targets_from(listing, after + 1)
        if listing[after].opname == "CALL" and listing[after].arg == 0:
            generator = _generator_code(listing, position)
            return None if generator is None else _first_targets(generator)
        return None
    if current.opname == "FOR_ITER":
        return _targets_from(listing, position + 1)
    if (
        position > 0
        and listing[position - 1].opname == "FOR_ITER"
        and (current.opname.startswith("STORE_") or current.opname == "UNPACK_SEQUENCE")
    ):
        return _targets_from(listing, position)
    return None


def starts_a_for(code: Any, offset: int) -> bool:
    """Whether ``offset`` asks for the iterator of a ``for`` in ``code`` itself.

    A generator expression asks for its first iterator the same way and hands
    it to the generator (``sum(x for s in D)``); that is not such a loop.
    """
    listing, index_of = _instructions(code)
    position = index_of.get(normalize_offset(code, offset))
    if position is None or listing[position].opname != "GET_ITER":
        return False
    after = _next(listing, position + 1)
    return (
        code.co_name != "<genexpr>"
        and after < len(listing)
        and listing[after].opname == "FOR_ITER"
    )


def _targets_from(listing: tuple[Any, ...], position: int) -> tuple[str, ...] | None:
    """The names stored by the instructions at ``position``, a ``for``'s target."""
    position = _next(listing, position)
    if position >= len(listing):
        return None
    first = listing[position]
    if first.opname.startswith("STORE_"):
        name = first.argval
        if isinstance(name, tuple) and name:
            # 3.13 fuses a store with the instruction after it on one line:
            # STORE_FAST_LOAD_FAST ('i', 's') stores i first.
            name = name[0]
        return (name,) if isinstance(name, str) and name.isidentifier() else ("",)
    if first.opname != "UNPACK_SEQUENCE":
        return None
    count = first.arg
    names: list[str] = []
    position += 1
    while len(names) < count and position < len(listing):
        instruction = listing[position]
        if instruction.opname in _STORES:
            names.append(instruction.argval)
        elif instruction.opname == "STORE_FAST_STORE_FAST":
            names.extend(instruction.argval)
        elif instruction.opname == "STORE_FAST_LOAD_FAST":
            names.append(instruction.argval[0])
        else:
            # A nested unpacking, an attribute or a subscript: no plain name.
            names.append("")
            break
        position += 1
    names.extend([""] * (count - len(names)))
    return tuple(names[:count])


def _generator_code(listing: tuple[Any, ...], position: int) -> Any:
    """The code of the generator expression made just before ``position``."""
    for index in range(position - 1, 0, -1):
        if listing[index].opname != "MAKE_FUNCTION":
            continue
        loaded = listing[index - 1]
        value = loaded.argval
        named = getattr(value, "co_name", "")
        if loaded.opname == "LOAD_CONST" and named == "<genexpr>":
            return value
        return None
    return None


def _first_targets(code: Any) -> tuple[str, ...] | None:
    """The names the first ``for`` of a generator's code binds."""
    listing, _ = _instructions(code)
    for position, instruction in enumerate(listing):
        if instruction.opname == "FOR_ITER":
            return _targets_from(listing, position + 1)
    return None


def loops_back(code: Any, offset: int) -> bool:
    """Whether the truth value asked for at ``offset`` decides whether a loop goes on.
    """
    listing, index_of = _instructions(code)
    position = index_of.get(normalize_offset(code, offset))
    if position is None:
        return False
    asked = position
    if not listing[position].opname.startswith("POP_JUMP_IF"):
        position = _next(listing, position + 1)
        if position >= len(listing) or not listing[position].opname.startswith(
            "POP_JUMP_IF"
        ):
            return False
    jump = listing[position]
    after = _next(listing, position + 1)
    if after < len(listing):
        back = listing[after]
        target = jump.argval if isinstance(jump.argval, int) else -1
        if back.opname == "JUMP_BACKWARD" and target > back.offset:
            start = index_of.get(back.argval)
            if start is None or listing[start].opname != "FOR_ITER":
                return True
    return _tested_at_the_top(listing, index_of, asked, position)


def _tested_at_the_top(
    listing: tuple[Any, ...], index_of: dict[int, int], asked: int, jump: int
) -> bool:
    """Whether a pass of a loop ends with a jump back to the condition at ``asked``."""
    line = _line(listing[asked])
    if line is None:
        return False
    first = asked
    while first > 0 and _line(listing[first - 1]) in (line, None):
        if listing[first - 1].opname in _STATEMENT_ENDS:
            break
        first -= 1
    span = range(listing[first].offset, listing[asked].offset + 1)
    for instruction in listing[jump + 1 :]:
        if instruction.opname != "JUMP_BACKWARD" or instruction.argval not in span:
            continue
        start = index_of.get(instruction.argval)
        if start is not None and listing[start].opname != "FOR_ITER":
            return True
    return False


def _line(instruction: Any) -> int | None:
    """The source line an instruction is on, if it is on one."""
    positions = getattr(instruction, "positions", None)
    return getattr(positions, "lineno", None)


#: :func:`called_function`'s answer for a call it cannot read.
UNKNOWN_CALL = object()

#: The instructions that load the function a call makes, which
#: :func:`called_function` follows; anything else is a call it cannot read.
_LOADS = (
    *("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FAST", "LOAD_FAST_CHECK"),
    *("LOAD_FAST_BORROW", "LOAD_DEREF", "LOAD_ATTR", "PUSH_NULL"),
)

#: The instructions that make a call, with the count of values above the
#: function and its ``self`` slot beyond the positional arguments.
_CALLS = {"CALL": 0, "CALL_KW": 1}

#: Where the ``NULL`` a call's ``self`` slot holds for a plain function goes,
#: when ``LOAD_GLOBAL`` or ``LOAD_ATTR`` pushes it with the function (the low
#: bit of their argument). 3.12 puts it below the function, ``NULL + np`` as
#: ``dis`` lists it, and calls with ``NULL, function, arguments`` on the
#: stack; 3.13 and 3.14 put it above, ``np + NULL``, and call with
#: ``function, NULL, arguments``. ``PUSH_NULL`` is an instruction of its own,
#: before the function's load on 3.12 and after it on 3.13, so it lands
#: where the interpreter calls with it either way.
_NULL_BELOW = sys.version_info < (3, 13)


def called_function(frame: Any) -> Any:
    """The function the call ``frame`` is at makes, ``None``, or :data:`UNKNOWN_CALL`.
    """
    import builtins
    import types

    listing, index_of = _instructions(frame.f_code)
    position = index_of.get(normalize_offset(frame.f_code, frame.f_lasti))
    if position is None:
        return UNKNOWN_CALL
    current = listing[position]
    if current.opname not in _CALLS:
        return UNKNOWN_CALL if current.opname == "CALL_FUNCTION_EX" else None
    above = (current.arg or 0) + _CALLS[current.opname]
    total = 0
    reached: int | None = 0 if above == 0 else None
    start = None
    for back in range(position - 1, -1, -1):
        instruction = listing[back]
        if instruction.is_jump_target or "JUMP" in instruction.opname or (
            instruction.opname in _STATEMENT_ENDS
        ):
            return UNKNOWN_CALL
        try:
            arg = instruction.arg if instruction.opcode >= dis.HAVE_ARGUMENT else None
            total += dis.stack_effect(instruction.opcode, arg, jump=False)
        except ValueError:
            return UNKNOWN_CALL
        if reached is None and total == above:
            reached = back
        elif reached is None and total > above:
            return UNKNOWN_CALL
        if reached is not None and total == above + 2:
            start = back
            break
        if reached is not None and total > above + 2:
            return UNKNOWN_CALL
    if start is None or reached is None:
        return UNKNOWN_CALL
    end = position if above == 0 else reached
    null = object()
    stack: list[Any] = []
    names = frame.f_locals
    for instruction in listing[start:end]:
        name = instruction.argval
        if instruction.opname not in _LOADS:
            return UNKNOWN_CALL
        if instruction.opname == "PUSH_NULL":
            stack.append(null)
            continue
        if instruction.opname == "LOAD_ATTR":
            if not stack or stack[-1] is null:
                return UNKNOWN_CALL
            base = stack.pop()
            if not isinstance(base, types.ModuleType | type):
                return UNKNOWN_CALL
            try:
                value = getattr(base, name)
            except AttributeError:
                return UNKNOWN_CALL
            _push(stack, value, null if instruction.arg & 1 else None)
            continue
        scopes: tuple[Any, ...]
        if instruction.opname == "LOAD_GLOBAL":
            scopes = (frame.f_globals, vars(builtins))
        elif instruction.opname == "LOAD_NAME":
            scopes = (names, frame.f_globals, vars(builtins))
        else:
            scopes = (names,)
        for scope in scopes:
            if isinstance(name, str) and name in scope:
                value = scope[name]
                break
        else:
            return UNKNOWN_CALL
        with_null = instruction.opname == "LOAD_GLOBAL" and instruction.arg & 1
        _push(stack, value, null if with_null else None)
    if len(stack) != 2:
        return UNKNOWN_CALL
    lower, upper = stack
    function, slot = (upper, lower) if _NULL_BELOW else (lower, upper)
    if slot is not null or function is null:
        return UNKNOWN_CALL
    return function


def _push(stack: list[Any], value: Any, null: Any) -> None:
    """Push ``value`` as a load does, with ``null`` where it pushes one."""
    if null is not None and _NULL_BELOW:
        stack.append(null)
    stack.append(value)
    if null is not None and not _NULL_BELOW:
        stack.append(null)


#: Unconditional jump opcodes whose sole successor is their jump target.
_UNCONDITIONAL_JUMPS = frozenset({
    "JUMP_FORWARD",
    "JUMP_BACKWARD",
    "JUMP_BACKWARD_NO_INTERRUPT",
    "JUMP",
    "JUMP_NO_INTERRUPT",
})

#: Opcodes that terminate control flow in the current frame.
_TERMINATORS = frozenset({
    "RETURN_VALUE",
    "RETURN_CONST",
    "RAISE_VARARGS",
    "RERAISE",
})

#: Single-operand opcodes that unconditionally write a local or cell name.
_SINGLE_STORES = frozenset({
    "STORE_FAST",
    "STORE_FAST_MAYBE_NULL",
    "STORE_DEREF",
})

#: Single-operand opcodes that read or delete a local or cell name.
_SINGLE_READS = frozenset({
    "LOAD_FAST",
    "LOAD_FAST_CHECK",
    "LOAD_FAST_BORROW",
    "LOAD_FAST_AND_CLEAR",
    "LOAD_DEREF",
    "LOAD_FROM_DICT_OR_DEREF",
    "LOAD_NAME",
    "DELETE_FAST",
    "DELETE_DEREF",
    "DELETE_NAME",
})

#: Paired load opcodes that read two local names (3.13 and 3.14).
_PAIR_READS = frozenset({
    "LOAD_FAST_LOAD_FAST",
    "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
})


def _nested_code_safe(code: Any, name: str) -> bool:
    """Whether nested code objects in ``code`` cannot mutate cell ``name``."""
    stack = [
        const for const in code.co_consts if isinstance(const, types.CodeType)
    ]
    while stack:
        nested = stack.pop()
        if nested.co_name != "<genexpr>":
            return False
        listing, _ = _instructions(nested)
        for ins in listing:
            if ins.opname in ("STORE_DEREF", "DELETE_DEREF") and ins.argval == name:
                return False
        stack.extend(
            const for const in nested.co_consts if isinstance(const, types.CodeType)
        )
    return True


@functools.lru_cache(maxsize=1024)
def overwritten_before_read(code: Any, offset: int, name: str) -> bool:
    """Whether ``name`` is dead at both entry and exit of the ``for`` at ``offset``."""
    if getattr(code, "co_exceptiontable", b""):
        return False
    if name in code.co_freevars:
        return False
    in_cell = name in code.co_cellvars
    if not in_cell and name not in code.co_varnames:
        return False
    if in_cell and not _nested_code_safe(code, name):
        return False

    listing, index_of = _instructions(code)
    pos = index_of.get(normalize_offset(code, offset))
    if pos is None or listing[pos].opname != "FOR_ITER":
        return False
    body_start = pos + 1
    exit_offset = listing[pos].argval
    loop_exit = index_of.get(exit_offset) if isinstance(exit_offset, int) else None
    if loop_exit is None or body_start >= len(listing):
        return False

    def is_live(start: int) -> bool:
        visited: set[int] = set()
        stack = [start]
        while stack:
            idx = stack.pop()
            if idx in visited or idx >= len(listing):
                continue
            visited.add(idx)
            ins = listing[idx]
            op = ins.opname
            argval = ins.argval

            if op == "STORE_FAST_LOAD_FAST":
                if isinstance(argval, tuple) and len(argval) == 2:
                    if argval[0] == name:
                        continue
                    if argval[1] == name:
                        return True
            elif op in _SINGLE_STORES:
                if argval == name:
                    continue
            elif op == "STORE_FAST_STORE_FAST":
                if isinstance(argval, tuple) and name in argval:
                    continue
            elif op in _SINGLE_READS:
                if argval == name:
                    return True
            elif op in _PAIR_READS:
                if isinstance(argval, tuple) and name in argval:
                    return True
            elif op == "LOAD_LOCALS":
                return True
            elif op == "MAKE_FUNCTION" and in_cell:
                return True

            if op in _TERMINATORS:
                continue
            is_jump = ins.opcode in dis.hasjrel or ins.opcode in dis.hasjabs
            target_idx = (
                index_of.get(argval) if is_jump and isinstance(argval, int) else None
            )
            if op in _UNCONDITIONAL_JUMPS:
                if target_idx is None:
                    return True
                stack.append(target_idx)
            elif is_jump:
                if target_idx is None:
                    return True
                stack.append(idx + 1)
                stack.append(target_idx)
            else:
                stack.append(idx + 1)
        return False

    return not is_live(body_start) and not is_live(loop_exit)

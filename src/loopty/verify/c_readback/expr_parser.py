# SPDX-License-Identifier: MIT
"""Token cursor, scope table, type specifier, and expression parser for C99 readback."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .lexer import (
    _ALLOWED_MATH_CALLS,
    _HELPER_BINARY_OPS,
    _HELPER_UNARY_OPS,
    _classify_unsupported_call,
    _Tok,
)
from .types import (
    _C_TYPE_MAP,
    _FLOAT_SCALARS,
    _INT_SCALARS,
    _TYPE_START_WORDS,
    CBinary,
    CCall,
    CCast,
    CConst,
    CExpr,
    CLoad,
    CReadbackParseError,
    CSelect,
    CUnary,
    CVar,
    _usual_arith_type,
)


class _C99ParserBase:
    """Shared token cursor, symbol scopes, type parsing, and C99 expression grammar."""

    _BINOP_PREC: dict[str, int] = {
        "||": 1,
        "&&": 2,
        "|": 3,
        "^": 4,
        "&": 5,
        "==": 6,
        "!=": 6,
        "<": 7,
        "<=": 7,
        ">": 7,
        ">=": 7,
        "<<": 8,
        ">>": 8,
        "+": 9,
        "-": 9,
        "*": 10,
        "/": 10,
        "%": 10,
    }

    def __init__(self, tokens: Sequence[_Tok], fp_contract_off: bool) -> None:
        self.tokens = tokens
        self.pos = 0
        self.fp_contract_off = fp_contract_off
        self.helpers: set[str] = set()
        self.heap_alloc_helpers: bool = False
        self.tampered_helpers: list[tuple[str, int]] = []
        # Scoped symbol tables: name -> (dtype, is_buffer, is_const)
        self._scopes: list[dict[str, tuple[str, bool, bool]]] = []
        # Verified heap-allocation count temps: __alloc_n_k -> i64 size expr
        self._heap_count_vars: dict[str, CExpr] = {}
        # Active heap allocations per block that must be freed before block exit
        self._heap_allocs_stack: list[list[tuple[str, int]]] = []

    # --- Token cursor & symbol scopes ---

    def _peek(self, offset: int = 0) -> _Tok:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _next(self) -> _Tok:
        tok = self._peek()
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def _expect(self, text: str, construct: str = "syntax") -> _Tok:
        tok = self._peek()
        if tok.text != text:
            raise CReadbackParseError(
                construct,
                f"expected {text!r}, found {tok.text!r}",
                tok.line,
            )
        return self._next()

    def _push_scope(self) -> None:
        self._scopes.append({})

    def _pop_scope(self) -> None:
        self._scopes.pop()

    def _bind(self, name: str, dtype: str, *, is_buffer: bool, is_const: bool) -> None:
        self._scopes[-1][name] = (dtype, is_buffer, is_const)

    def _lookup(self, name: str, line: int) -> tuple[str, bool, bool]:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        raise CReadbackParseError(
            f"undeclared identifier {name}",
            f"identifier {name!r} is not declared in scope",
            line,
        )

    def _looks_like_type_start(self) -> bool:
        tok = self._peek()
        if tok.kind != "IDENT":
            return False
        return tok.text in _TYPE_START_WORDS

    def _parse_type_spec(
        self, *, allow_void: bool = False, allow_const: bool = True
    ) -> tuple[str | None, bool]:
        """Parse optional ``const`` + C99 scalar type (or ``void``)."""
        is_const = False
        words: list[str] = []
        start_line = self._peek().line
        while self._peek().kind == "IDENT":
            w = self._peek().text
            if w == "const":
                if not allow_const:
                    raise CReadbackParseError(
                        "unexpected const",
                        "const qualifier not allowed here",
                        self._peek().line,
                    )
                is_const = True
                self._next()
                continue
            if w in _TYPE_START_WORDS:
                words.append(w)
                self._next()
                continue
            break
        if not words:
            tok = self._peek()
            raise CReadbackParseError(
                "type specifier",
                f"expected C99 type specifier, found {tok.text!r}",
                tok.line,
            )
        if words == ["void"]:
            if not allow_void:
                raise CReadbackParseError(
                    "void type", "void is not a valid scalar type here", start_line
                )
            return None, is_const
        if words == ["char"]:
            raise CReadbackParseError(
                "unqualified char",
                "plain char has implementation-defined signedness; use int8_t/uint8_t",
                start_line,
            )
        key = tuple(words)
        if key not in _C_TYPE_MAP:
            raise CReadbackParseError(
                f"unsupported C type {' '.join(words)}",
                f"type {' '.join(words)!r} is outside the plain-C99 readback subset",
                start_line,
            )
        return _C_TYPE_MAP[key], is_const

    # --- Expressions (C99 precedence via precedence climbing) ---

    def _parse_expr(self) -> CExpr:
        expr = self._parse_binop(1)
        if self._peek().text == "?":
            self._next()
            then_expr = self._parse_expr()
            self._expect(":", "ternary expression")
            else_expr = self._parse_expr()
            dtype = _usual_arith_type(then_expr.dtype, else_expr.dtype)
            return CSelect(expr, then_expr, else_expr, dtype)
        return expr

    def _parse_binop(self, min_prec: int) -> CExpr:
        left = self._parse_unary()
        while True:
            tok = self._peek()
            prec = self._BINOP_PREC.get(tok.text)
            if prec is None or prec < min_prec:
                break
            op = self._next().text
            right = self._parse_binop(prec + 1)
            if op in ("||", "&&", "==", "!=", "<", "<=", ">", ">="):
                left = CBinary(op, left, right, "bool")
            elif op in ("|", "^", "&"):
                if left.dtype not in _INT_SCALARS or right.dtype not in _INT_SCALARS:
                    raise CReadbackParseError(
                        f"bitwise operator {op}",
                        f"bitwise {op!r} requires integer operands, "
                        f"got {left.dtype}, {right.dtype}",
                        tok.line,
                    )
                res_ty = _usual_arith_type(left.dtype, right.dtype)
                left = CBinary(op, left, right, res_ty)
            elif op in ("<<", ">>"):
                if left.dtype not in _INT_SCALARS or right.dtype not in _INT_SCALARS:
                    raise CReadbackParseError(
                        f"shift operator {op}",
                        f"shift {op!r} requires integer operands, "
                        f"got {left.dtype}, {right.dtype}",
                        tok.line,
                    )
                left = CBinary(op, left, right, _usual_arith_type(left.dtype, "i32"))
            else:
                dtype = _usual_arith_type(left.dtype, right.dtype)
                if op == "%" and dtype not in _FLOAT_SCALARS:
                    # Distinguish raw C truncating integer % from Euclidean floor mod.
                    left = CBinary("c_rem", left, right, dtype)
                else:
                    left = CBinary(op, left, right, dtype)
        return left

    def _is_cast_ahead(self) -> bool:
        if self._peek().text != "(":
            return False
        t1 = self._peek(1)
        if t1.kind != "IDENT" or t1.text not in _TYPE_START_WORDS:
            return False
        k = 1
        while self._peek(k).kind == "IDENT" and self._peek(k).text in _TYPE_START_WORDS:
            k += 1
        return self._peek(k).text == ")"

    def _parse_unary(self) -> CExpr:
        tok = self._peek()
        if self._is_cast_ahead():
            self._next()  # '('
            target_dtype, _ = self._parse_type_spec(allow_void=False, allow_const=False)
            assert target_dtype is not None
            self._expect(")", "type cast")
            inner = self._parse_unary()
            return CCast(target_dtype, inner)
        if tok.text in ("-", "!", "~"):
            self._next()
            operand = self._parse_unary()
            if tok.text == "!":
                dtype = "bool"
            elif operand.dtype in _FLOAT_SCALARS:
                dtype = operand.dtype
            else:
                dtype = _usual_arith_type(operand.dtype, "i32")
            return CUnary(tok.text, operand, dtype)
        if tok.text == "+":
            self._next()
            return self._parse_unary()
        if tok.text in ("*", "&", "++", "--"):
            raise CReadbackParseError(
                f"unsupported unary operator {tok.text!r}",
                f"unary {tok.text!r} is outside the plain-C99 readback subset",
                tok.line,
            )
        if tok.kind == "IDENT" and tok.text == "sizeof":
            raise CReadbackParseError(
                "sizeof operator", "sizeof is outside the readback subset", tok.line
            )
        return self._parse_postfix()

    def _parse_postfix(self) -> CExpr:
        expr = self._parse_primary()
        if self._peek().text in ("++", "--", "->", "."):
            tok = self._peek()
            raise CReadbackParseError(
                f"unsupported postfix operator {tok.text!r}",
                f"postfix {tok.text!r} is outside the readback subset",
                tok.line,
            )
        return expr

    def _parse_primary(self) -> CExpr:
        tok = self._peek()
        if tok.text == "(":
            self._next()
            inner = self._parse_expr()
            self._expect(")", "parenthesized expression")
            return inner
        if tok.kind == "INT":
            self._next()
            return _parse_int_literal(tok.text, tok.line)
        if tok.kind == "FLOAT":
            self._next()
            return _parse_float_literal(tok.text, tok.line)
        if tok.kind == "IDENT":
            self._next()
            name = tok.text
            if name == "true":
                return CConst(True, "bool")
            if name == "false":
                return CConst(False, "bool")
            if name == "INT64_MIN":
                return CConst(-(1 << 63), "i64")
            if name == "INT32_MIN":
                return CConst(-(1 << 31), "i32")
            if name == "NAN":
                return CConst(math.nan, "f32")
            if name == "INFINITY":
                return CConst(math.inf, "f32")

            if self._peek().text == "(":
                self._next()
                args: list[CExpr] = []
                if self._peek().text != ")":
                    while True:
                        args.append(self._parse_expr())
                        if self._peek().text == ",":
                            self._next()
                            continue
                        break
                self._expect(")", f"call to {name}")
                return self._build_call(name, tuple(args), tok.line)

            if name in self._heap_count_vars:
                return self._heap_count_vars[name]
            dtype, is_buffer, _is_const = self._lookup(name, tok.line)
            if self._peek().text == "[":
                if not is_buffer:
                    raise CReadbackParseError(
                        "subscript on scalar",
                        f"scalar {name!r} cannot be indexed",
                        tok.line,
                    )
                self._next()
                idx = self._parse_expr()
                self._expect("]", "array load")
                if self._peek().text == "[":
                    raise CReadbackParseError(
                        "multi-dimensional subscript",
                        "array loads must be 1D linearized",
                        self._peek().line,
                    )
                return CLoad(buffer=name, index=idx, dtype=dtype)
            if is_buffer:
                raise CReadbackParseError(
                    "unindexed pointer value",
                    f"buffer {name!r} used as a pointer value without subscript",
                    tok.line,
                )
            return CVar(name=name, dtype=dtype)

        raise CReadbackParseError(
            "unexpected expression token",
            f"unexpected token {tok.text!r} in expression",
            tok.line,
        )

    def _build_call(self, name: str, args: tuple[CExpr, ...], line: int) -> CExpr:
        if name in _HELPER_BINARY_OPS:
            if name not in self.helpers:
                raise CReadbackParseError(
                    f"undeclared helper {name}",
                    f"call to {name!r} without matching static inline helper",
                    line,
                )
            if len(args) != 2:
                raise CReadbackParseError(
                    f"arity mismatch for {name}",
                    f"{name} takes 2 arguments, got {len(args)}",
                    line,
                )
            bin_op, ret_dt = _HELPER_BINARY_OPS[name]
            return CBinary(bin_op, args[0], args[1], ret_dt)

        if name in _HELPER_UNARY_OPS:
            if name not in self.helpers:
                raise CReadbackParseError(
                    f"undeclared helper {name}",
                    f"call to {name!r} without matching static inline helper",
                    line,
                )
            if len(args) != 1:
                raise CReadbackParseError(
                    f"arity mismatch for {name}",
                    f"{name} takes 1 argument, got {len(args)}",
                    line,
                )
            canon_u, ret_dt = _HELPER_UNARY_OPS[name]
            return CCall(func=canon_u, args=args, dtype=ret_dt)

        entry = _ALLOWED_MATH_CALLS.get(name)
        if entry is None:
            construct = _classify_unsupported_call(name)
            raise CReadbackParseError(
                construct,
                f"function {name!r} is outside the plain-C99 math allowlist",
                line,
            )
        canon, arity, ret_dtype = entry
        if len(args) != arity:
            raise CReadbackParseError(
                f"arity mismatch for {name}",
                f"{name} takes {arity} argument(s), got {len(args)}",
                line,
            )
        if canon in ("min", "max", "pow"):
            return CBinary(canon, args[0], args[1], ret_dtype)
        return CCall(func=canon, args=args, dtype=ret_dtype)


def _parse_int_literal(text: str, line: int) -> CConst:
    m = re.fullmatch(r"(0[xX][0-9a-fA-F]+|[0-9]+)([uUlL]*)", text)
    if m is None:
        raise CReadbackParseError("integer literal", f"invalid literal {text!r}", line)
    digits, suffix = m.group(1), m.group(2).upper()
    val = int(digits, 0)
    if suffix == "":
        dtype = "i32" if val < (1 << 31) else "i64"
    elif suffix == "U":
        dtype = "u32" if val < (1 << 32) else "u64"
    elif suffix in ("L", "LL"):
        dtype = "i64"
    elif suffix in ("UL", "LU", "ULL", "LLU"):
        dtype = "u64"
    else:
        raise CReadbackParseError(
            "integer literal suffix", f"unsupported suffix {suffix!r}", line
        )
    return CConst(val, dtype)


def _parse_float_literal(text: str, line: int) -> CConst:
    if text[-1] in ("f", "F"):
        return CConst(float(text[:-1]), "f32")
    if text[-1] in ("l", "L"):
        raise CReadbackParseError(
            "long double literal",
            "long double is outside the C99 readback subset",
            line,
        )
    return CConst(float(text), "f64")

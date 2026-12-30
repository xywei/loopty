# SPDX-License-Identifier: MIT
"""Recursive-descent C99 kernel parser for independent readback."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .lexer import (
    _ALLOWED_MATH_CALLS,
    _CANONICAL_HELPER_TOKENS,
    _FORBIDDEN_STATEMENTS,
    _HELPER_BINARY_OPS,
    _HELPER_UNARY_OPS,
    _classify_unsupported_call,
    _preprocess_and_lex,
    _Tok,
)
from .types import (
    _C_TYPE_MAP,
    _FLOAT_SCALARS,
    _INT_SCALARS,
    _TYPE_START_WORDS,
    CAlloc,
    CAtomic,
    CBarrier,
    CBinary,
    CCall,
    CCast,
    CConst,
    CExpr,
    CIf,
    CKernel,
    CLet,
    CLoad,
    CLoop,
    CParam,
    CReadbackMismatch,
    CReadbackParseError,
    CSelect,
    CStmt,
    CStore,
    CUnary,
    CVar,
    _usual_arith_type,
)

# ---------------------------------------------------------------------------
# Independent Recursive-Descent C99 Parser
# ---------------------------------------------------------------------------


class _C99Parser:
    """Strict recursive-descent parser for plain Loopty C99 kernels."""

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

    def parse_file(self) -> CKernel:
        kernel: CKernel | None = None
        while self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind == "MARKER" and tok.text == "heap_alloc_helpers":
                self._next()
                self.heap_alloc_helpers = True
                self.helpers.update(
                    {
                        "loopty_dim_to_size",
                        "loopty_checked_mul_size",
                        "loopty_heap_alloc",
                    }
                )
                continue
            if tok.kind == "IDENT" and tok.text == "static":
                self._parse_helper()
                continue
            if kernel is not None:
                raise CReadbackParseError(
                    "multiple function definitions",
                    f"unexpected top-level token {tok.text!r} "
                    f"after kernel {kernel.name!r}",
                    tok.line,
                )
            kernel = self._parse_kernel_function()
        if kernel is None:
            raise CReadbackParseError(
                "missing kernel function",
                "no non-static kernel function found in C99 source",
                self._peek().line,
            )
        return kernel

    def _parse_helper(self) -> None:
        start_pos = self.pos
        start_line = self._peek().line
        # Collect tokens through matching '}' of this static helper.
        depth = 0
        seen_brace = False
        helper_tokens: list[str] = []
        while self._peek().kind != "EOF":
            tok = self._next()
            if tok.kind == "MARKER":
                raise CReadbackParseError(
                    "helper marker",
                    "unexpected marker inside static helper",
                    tok.line,
                )
            helper_tokens.append(tok.text)
            if tok.text == "{":
                depth += 1
                seen_brace = True
            elif tok.text == "}":
                depth -= 1
                if seen_brace and depth == 0:
                    break
        if not seen_brace or depth != 0:
            raise CReadbackParseError(
                "malformed helper function",
                "unbalanced braces in static helper",
                start_line,
            )
        # Identify helper name: static inline int64_t <name>(...)
        name = helper_tokens[3] if len(helper_tokens) > 4 else "<unknown>"
        expected = _CANONICAL_HELPER_TOKENS.get(name)
        if expected is None:
            raise CReadbackParseError(
                f"unsupported helper function {name}",
                f"unknown static helper {name!r} at token {start_pos}",
                start_line,
            )
        if tuple(helper_tokens) != expected:
            # Record tampered helper so verification reports a semantic refusal!
            self.tampered_helpers.append((name, start_line))
        self.helpers.add(name)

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

    def _parse_kernel_function(self) -> CKernel:
        tok = self._peek()
        if tok.kind == "IDENT" and tok.text in _FORBIDDEN_STATEMENTS:
            raise CReadbackParseError(
                f"unsupported construct {tok.text}",
                f"{tok.text!r} is not allowed at top level",
                tok.line,
            )
        ret_type, ret_const = self._parse_type_spec(allow_void=True, allow_const=False)
        if ret_const:
            raise CReadbackParseError(
                "const return type", "const return type unsupported", tok.line
            )
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "kernel name",
                f"expected kernel identifier, found {name_tok.text!r}",
                name_tok.line,
            )
        self._next()
        self._expect("(", "parameter list")
        params: list[CParam] = []
        if self._peek().text == "void" and self._peek(1).text == ")":
            self._next()
        elif self._peek().text != ")":
            while True:
                p_line = self._peek().line
                p_dtype, p_const = self._parse_type_spec(
                    allow_void=False, allow_const=True
                )
                assert p_dtype is not None
                is_ptr = False
                is_restrict = False
                if self._peek().text == "*":
                    is_ptr = True
                    self._next()
                    if self._peek().text == "*":
                        raise CReadbackParseError(
                            "pointer-to-pointer",
                            "double pointers are outside the plain-C99 subset",
                            self._peek().line,
                        )
                    while self._peek().kind == "IDENT" and self._peek().text in (
                        "restrict",
                        "__restrict",
                        "__restrict__",
                        "const",
                    ):
                        q = self._next().text
                        if "restrict" in q:
                            is_restrict = True
                pname_tok = self._peek()
                if pname_tok.kind != "IDENT":
                    raise CReadbackParseError(
                        "parameter name",
                        f"expected parameter name, found {pname_tok.text!r}",
                        pname_tok.line,
                    )
                self._next()
                if self._peek().text == "[":
                    raise CReadbackParseError(
                        "array parameter syntax",
                        "use pointer parameters for buffers",
                        self._peek().line,
                    )
                params.append(
                    CParam(
                        name=pname_tok.text,
                        dtype=p_dtype,
                        is_pointer=is_ptr,
                        is_const=p_const,
                        is_restrict=is_restrict,
                        line=p_line,
                    )
                )
                if self._peek().text == ",":
                    self._next()
                    continue
                break
        self._expect(")", "parameter list")
        self._expect("{", "kernel body")

        self._push_scope()
        try:
            for p in params:
                self._bind(p.name, p.dtype, is_buffer=p.is_pointer, is_const=p.is_const)
            body = self._parse_block_stmts()
        finally:
            self._pop_scope()
        self._expect("}", "kernel body")

        return CKernel(
            name=name_tok.text,
            return_type=ret_type,
            params=tuple(params),
            body=body,
            helpers=frozenset(self.helpers),
            fp_contract_off=self.fp_contract_off,
        )

    def _looks_like_type_start(self) -> bool:
        tok = self._peek()
        if tok.kind != "IDENT":
            return False
        if tok.text in _TYPE_START_WORDS:
            # Make sure it isn't a variable named something else — C keywords/types
            # cannot be identifiers in our subset.
            return True
        return False

    def _parse_block_stmts(self) -> tuple[CStmt, ...]:
        stmts: list[CStmt] = []
        self._heap_allocs_stack.append([])
        try:
            while self._peek().kind != "EOF" and self._peek().text != "}":
                tok = self._peek()
                if (
                    self.heap_alloc_helpers
                    and tok.kind == "IDENT"
                    and tok.text == "const"
                    and self._peek(1).text == "size_t"
                ):
                    self._parse_heap_count_decl()
                    continue
                if (
                    self.heap_alloc_helpers
                    and tok.kind == "IDENT"
                    and tok.text == "free"
                    and self._peek(1).text == "("
                ):
                    self._parse_heap_free()
                    continue
                stmts.append(self._parse_stmt())
            unfreed = self._heap_allocs_stack[-1]
            if unfreed:
                buf_name, alloc_line = unfreed[0]
                raise CReadbackMismatch(
                    "heap_leak",
                    f"heap-allocated local buffer {buf_name!r} is never freed",
                    alloc_line,
                )
        finally:
            self._heap_allocs_stack.pop()
        return tuple(stmts)

    def _parse_heap_size_expr(self) -> CExpr:
        """Parse verified ``loopty_dim_to_size`` / ``loopty_checked_mul_size`` tree."""
        tok = self._peek()
        if tok.kind == "IDENT" and tok.text == "loopty_dim_to_size":
            self._next()
            self._expect("(", "loopty_dim_to_size")
            inner = self._parse_expr()
            self._expect(")", "loopty_dim_to_size")
            return inner
        if tok.kind == "IDENT" and tok.text == "loopty_checked_mul_size":
            self._next()
            self._expect("(", "loopty_checked_mul_size")
            lhs = self._parse_heap_size_expr()
            self._expect(",", "loopty_checked_mul_size")
            rhs = self._parse_heap_size_expr()
            self._expect(")", "loopty_checked_mul_size")
            return CBinary("*", lhs, rhs, "i64")
        raise CReadbackParseError(
            "heap allocation size",
            f"expected loopty_dim_to_size or loopty_checked_mul_size, "
            f"found {tok.text!r}",
            tok.line,
        )

    def _parse_heap_count_decl(self) -> None:
        self._expect("const", "heap count declaration")
        self._expect("size_t", "heap count declaration")
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "heap count declaration",
                f"expected count variable name, found {name_tok.text!r}",
                name_tok.line,
            )
        self._next()
        self._expect("=", "heap count declaration")
        size_expr = self._parse_heap_size_expr()
        self._expect(";", "heap count declaration")
        self._heap_count_vars[name_tok.text] = size_expr

    def _parse_heap_free(self) -> None:
        line = self._expect("free", "heap free").line
        self._expect("(", "heap free")
        buf_tok = self._peek()
        if buf_tok.kind != "IDENT":
            raise CReadbackParseError(
                "memory management call free",
                f"expected heap buffer identifier in free(), found {buf_tok.text!r}",
                buf_tok.line,
            )
        self._next()
        self._expect(")", "heap free")
        self._expect(";", "heap free")
        pending = self._heap_allocs_stack[-1]
        idx = next((k for k, (nm, _ln) in enumerate(pending) if nm == buf_tok.text), -1)
        if idx < 0:
            raise CReadbackParseError(
                "memory management call free",
                f"free({buf_tok.text!r}) does not match an active local heap buffer",
                line,
            )
        pending.pop(idx)

    def _parse_stmt(self) -> CStmt:
        tok = self._peek()
        if tok.kind == "MARKER":
            self._next()
            if tok.text.startswith("barrier:"):
                return CBarrier(scope=tok.text.split(":", 1)[1], line=tok.line)
            if tok.text.startswith("atomic:"):
                return self._parse_atomic_stmt(tok.text.split(":", 1)[1], tok.line)
            raise CReadbackParseError(
                "marker", f"unknown marker {tok.text!r}", tok.line
            )

        if tok.text == ";":
            raise CReadbackParseError(
                "empty statement", "empty ';' statement is refused", tok.line
            )
        if tok.text == "*":
            raise CReadbackParseError(
                "pointer dereference",
                "raw pointer arithmetic/dereference is refused",
                tok.line,
            )
        if tok.kind == "IDENT":
            if tok.text in _FORBIDDEN_STATEMENTS:
                raise CReadbackParseError(
                    f"unsupported statement {tok.text}",
                    f"{tok.text!r} is outside the plain-C99 readback subset",
                    tok.line,
                )
            if tok.text == "return":
                raise CReadbackParseError(
                    "return statement",
                    "early return inside kernel body is outside the readback subset",
                    tok.line,
                )
            if tok.text == "for":
                return self._parse_for()
            if tok.text == "if":
                return self._parse_if()
            if self._looks_like_type_start():
                return self._parse_decl()
            return self._parse_assign_or_store()

        raise CReadbackParseError(
            "unexpected statement token",
            f"unexpected token {tok.text!r} at start of statement",
            tok.line,
        )

    def _parse_for(self) -> CLoop:
        line = self._expect("for", "for loop").line
        self._expect("(", "for header")
        loop_dtype, is_const = self._parse_type_spec(
            allow_void=False, allow_const=False
        )
        assert loop_dtype is not None and not is_const
        if loop_dtype not in _INT_SCALARS:
            raise CReadbackParseError(
                "non-integer loop counter",
                f"loop counter must be an integer type, got {loop_dtype}",
                line,
            )
        var_tok = self._peek()
        if var_tok.kind != "IDENT":
            raise CReadbackParseError(
                "loop variable",
                f"expected loop variable, found {var_tok.text!r}",
                var_tok.line,
            )
        var_name = self._next().text
        self._expect("=", "for init")
        start_expr = self._parse_expr()
        self._expect(";", "for init")

        self._push_scope()
        try:
            self._bind(var_name, loop_dtype, is_buffer=False, is_const=False)

            # Condition: var < stop  OR  var <= stop
            cond_lhs = self._peek()
            if cond_lhs.kind != "IDENT" or cond_lhs.text != var_name:
                raise CReadbackParseError(
                    "non-canonical loop condition",
                    f"expected loop variable {var_name!r} on LHS of condition, "
                    f"found {cond_lhs.text!r}",
                    cond_lhs.line,
                )
            self._next()
            cmp_tok = self._next()
            if cmp_tok.text == "<":
                inclusive = False
            elif cmp_tok.text == "<=":
                inclusive = True
            else:
                raise CReadbackParseError(
                    f"unsupported loop bound operator {cmp_tok.text!r}",
                    "for-loop condition must use '<' or '<='",
                    cmp_tok.line,
                )
            stop_expr = self._parse_expr()
            self._expect(";", "for condition")

            # Step: var += step  OR  ++var  OR  var++  OR  var = var + step
            step_expr = self._parse_for_step(var_name, loop_dtype)
            self._expect(")", "for header")
            self._expect("{", "for body")
            body = self._parse_block_stmts()
            self._expect("}", "for body")
        finally:
            self._pop_scope()

        return CLoop(
            var=var_name,
            dtype=loop_dtype,
            start=start_expr,
            stop=stop_expr,
            step=step_expr,
            inclusive=inclusive,
            body=body,
            line=line,
        )

    def _parse_for_step(self, var_name: str, loop_dtype: str) -> CExpr:
        tok = self._peek()
        if tok.text == "++":
            self._next()
            v = self._next()
            if v.kind != "IDENT" or v.text != var_name:
                raise CReadbackParseError(
                    "loop step mismatch",
                    f"expected ++{var_name}, found ++{v.text}",
                    v.line,
                )
            return CConst(1, loop_dtype)
        if tok.kind == "IDENT" and tok.text == var_name:
            self._next()
            op = self._next()
            if op.text == "++":
                return CConst(1, loop_dtype)
            if op.text == "+=":
                return self._parse_expr()
            if op.text == "=":
                lhs = self._next()
                plus = self._next()
                if lhs.kind == "IDENT" and lhs.text == var_name and plus.text == "+":
                    return self._parse_expr()
                raise CReadbackParseError(
                    "unsupported loop step",
                    f"loop step must increment {var_name}",
                    op.line,
                )
            raise CReadbackParseError(
                f"unsupported loop step operator {op.text!r}",
                "for-loop step must be ascending (+= or ++)",
                op.line,
            )
        raise CReadbackParseError(
            "unsupported loop step",
            f"expected ascending step for {var_name!r}, found {tok.text!r}",
            tok.line,
        )

    def _parse_if(self) -> CIf:
        line = self._expect("if", "if statement").line
        self._expect("(", "if condition")
        cond = self._parse_expr()
        self._expect(")", "if condition")
        self._expect("{", "if body")
        self._push_scope()
        try:
            then_body = self._parse_block_stmts()
        finally:
            self._pop_scope()
        self._expect("}", "if body")
        else_body: tuple[CStmt, ...] = ()
        if self._peek().kind == "IDENT" and self._peek().text == "else":
            self._next()
            if self._peek().kind == "IDENT" and self._peek().text == "if":
                else_body = (self._parse_if(),)
            else:
                self._expect("{", "else body")
                self._push_scope()
                try:
                    else_body = self._parse_block_stmts()
                finally:
                    self._pop_scope()
                self._expect("}", "else body")
        return CIf(cond=cond, then_body=then_body, else_body=else_body, line=line)

    def _parse_decl(self) -> CStmt:
        line = self._peek().line
        dtype, is_const = self._parse_type_spec(allow_void=False, allow_const=True)
        assert dtype is not None
        if self._peek().text == "*":
            if not self.heap_alloc_helpers or is_const:
                raise CReadbackParseError(
                    "local pointer declaration",
                    "local pointer variables are outside the plain-C99 readback subset",
                    self._peek().line,
                )
            return self._parse_heap_buffer_decl(dtype, line)
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "declaration name",
                f"expected variable name, found {name_tok.text!r}",
                name_tok.line,
            )
        name = self._next().text

        # Local array declaration: T buf[size];
        if self._peek().text == "[":
            if is_const:
                raise CReadbackParseError(
                    "const local array", "const local array not supported", line
                )
            self._next()
            size_expr = self._parse_expr()
            self._expect("]", "array size")
            if self._peek().text == "[":
                raise CReadbackParseError(
                    "multi-dimensional local array",
                    "local arrays must be 1D linearized",
                    self._peek().line,
                )
            self._expect(";", "array declaration")
            self._bind(name, dtype, is_buffer=True, is_const=False)
            return CAlloc(name=name, dtype=dtype, size=size_expr, init=None, line=line)

        # Immutable let: const T name = expr;
        if is_const:
            self._expect("=", "const let binding")
            val = self._parse_expr()
            self._expect(";", "const let binding")
            self._bind(name, dtype, is_buffer=False, is_const=True)
            return CLet(name=name, dtype=dtype, value=val, line=line)

        # Mutable scalar alloc: T name [= expr];
        init_expr: CExpr | None = None
        if self._peek().text == "=":
            self._next()
            init_expr = self._parse_expr()
        self._expect(";", "scalar declaration")
        self._bind(name, dtype, is_buffer=False, is_const=False)
        return CAlloc(name=name, dtype=dtype, size=None, init=init_expr, line=line)

    def _parse_heap_buffer_decl(self, dtype: str, line: int) -> CAlloc:
        """Parse ``T *[__restrict__] name = (T *)loopty_heap_alloc(...);``."""
        self._expect("*", "heap buffer declaration")
        while self._peek().kind == "IDENT" and self._peek().text in (
            "restrict",
            "__restrict",
            "__restrict__",
        ):
            self._next()
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "declaration name",
                f"expected variable name, found {name_tok.text!r}",
                name_tok.line,
            )
        name = self._next().text
        self._expect("=", "heap buffer declaration")
        self._expect("(", "heap buffer cast")
        cast_dtype, _ = self._parse_type_spec(allow_void=False, allow_const=False)
        self._expect("*", "heap buffer cast")
        self._expect(")", "heap buffer cast")
        self._expect("loopty_heap_alloc", "heap buffer allocation")
        self._expect("(", "loopty_heap_alloc")
        count_tok = self._peek()
        if count_tok.kind == "IDENT" and count_tok.text in self._heap_count_vars:
            self._next()
            size_expr = self._heap_count_vars[count_tok.text]
        else:
            raw_count = self._parse_expr()
            if (
                isinstance(raw_count, CCast)
                and raw_count.dtype == "u64"
                and isinstance(raw_count.expr, CConst)
                and isinstance(raw_count.expr.value, int)
            ):
                size_expr = CConst(raw_count.expr.value, "i64")
            elif isinstance(raw_count, CConst) and isinstance(raw_count.value, int):
                size_expr = CConst(raw_count.value, "i64")
            else:
                raise CReadbackParseError(
                    "heap allocation count",
                    f"unsupported count argument to loopty_heap_alloc: {raw_count!r}",
                    line,
                )
        self._expect(",", "loopty_heap_alloc")
        self._expect("sizeof", "loopty_heap_alloc")
        self._expect("(", "sizeof")
        sizeof_dtype, _ = self._parse_type_spec(allow_void=False, allow_const=False)
        self._expect(")", "sizeof")
        self._expect(")", "loopty_heap_alloc")
        self._expect(";", "heap buffer declaration")
        if cast_dtype != dtype or sizeof_dtype != dtype:
            raise CReadbackMismatch(
                "alloc",
                f"heap buffer {name!r} type mismatch: decl={dtype}, "
                f"cast={cast_dtype}, sizeof={sizeof_dtype}",
                line,
            )
        self._bind(name, dtype, is_buffer=True, is_const=False)
        if self._heap_allocs_stack:
            self._heap_allocs_stack[-1].append((name, line))
        return CAlloc(name=name, dtype=dtype, size=size_expr, init=None, line=line)

    def _parse_assign_or_store(self) -> CStore:
        name_tok = self._next()
        line = name_tok.line
        if self._peek().text == "(":
            # Bare statement-level function call (e.g. cblas_dgemm(...);)
            construct = _classify_unsupported_call(name_tok.text)
            raise CReadbackParseError(
                construct,
                f"statement-level call {name_tok.text!r} is outside plain C99",
                line,
            )
        _dtype, is_buffer, is_const = self._lookup(name_tok.text, line)
        index_expr: CExpr | None = None
        if self._peek().text == "[":
            if not is_buffer:
                raise CReadbackParseError(
                    "subscript on scalar",
                    f"scalar {name_tok.text!r} cannot be indexed",
                    line,
                )
            self._next()
            index_expr = self._parse_expr()
            self._expect("]", "subscript")
            if self._peek().text == "[":
                raise CReadbackParseError(
                    "multi-dimensional subscript",
                    "array accesses must be 1D linearized",
                    self._peek().line,
                )
        elif is_buffer:
            raise CReadbackParseError(
                "pointer assignment",
                f"direct assignment to pointer {name_tok.text!r} is refused",
                line,
            )

        op_tok = self._next()
        op_map = {"=": None, "+=": "+", "-=": "-", "*=": "*", "/=": "/"}
        if op_tok.text not in op_map:
            raise CReadbackParseError(
                f"unsupported assignment operator {op_tok.text!r}",
                f"expected one of =, +=, -=, *=, /=, found {op_tok.text!r}",
                op_tok.line,
            )
        if is_const:
            kind_s = "buffer" if is_buffer else "variable"
            raise CReadbackParseError(
                f"write to const {name_tok.text}",
                f"cannot assign to const {kind_s} {name_tok.text!r}",
                line,
            )
        val_expr = self._parse_expr()
        self._expect(";", "assignment")
        return CStore(
            buffer=name_tok.text,
            index=index_expr,
            op=op_map[op_tok.text],
            value=val_expr,
            line=line,
        )

    def _parse_atomic_stmt(self, op: str, line: int) -> CAtomic:
        if op in ("min", "max"):
            # /* atomic_min */ if ((val) < buf[idx]) buf[idx] = val;
            self._expect("if", "atomic min/max")
            self._expect("(", "atomic min/max")
            val_cmp = self._parse_expr()
            cmp_tok = self._next()
            expected_cmp = "<" if op == "min" else ">"
            if cmp_tok.text != expected_cmp:
                raise CReadbackParseError(
                    "malformed atomic min/max",
                    f"expected {expected_cmp!r} in atomic_{op}, found {cmp_tok.text!r}",
                    cmp_tok.line,
                )
            lhs_load = self._parse_expr()
            if not isinstance(lhs_load, CLoad):
                raise CReadbackParseError(
                    "malformed atomic target",
                    "atomic min/max must compare against a buffer load",
                    line,
                )
            self._expect(")", "atomic min/max")
            store = self._parse_assign_or_store()
            if (
                store.op is not None
                or store.buffer != lhs_load.buffer
                or store.index != lhs_load.index
                or store.value != val_cmp
            ):
                raise CReadbackParseError(
                    "malformed atomic min/max",
                    "atomic min/max assignment does not match its comparison",
                    line,
                )
            return CAtomic(
                buffer=store.buffer,
                index=lhs_load.index,
                op=op,
                value=store.value,
                result_var=None,
                line=line,
            )

        # /* atomic_add|and|or|xor|xchg */ buf[idx] <op>= val;
        name_tok = self._next()
        _dtype, is_buffer, is_const = self._lookup(name_tok.text, name_tok.line)
        if not is_buffer or is_const:
            raise CReadbackParseError(
                "invalid atomic target",
                f"atomic target {name_tok.text!r} must be a writable buffer",
                name_tok.line,
            )
        self._expect("[", "atomic subscript")
        idx_expr = self._parse_expr()
        self._expect("]", "atomic subscript")
        expected_assign = {
            "add": "+=",
            "and": "&=",
            "or": "|=",
            "xor": "^=",
            "xchg": "=",
        }[op]
        self._expect(expected_assign, f"atomic_{op}")
        val_expr = self._parse_expr()
        self._expect(";", f"atomic_{op}")
        return CAtomic(
            buffer=name_tok.text,
            index=idx_expr,
            op=op,
            value=val_expr,
            result_var=None,
            line=line,
        )

    # --- Expressions (C99 precedence via precedence climbing) ---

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
        # Scan type words up to closing ')'.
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

            # Function call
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


def parse_c99_kernel(code: str) -> CKernel:
    """Parse standalone plain C99 kernel text into a canonical :class:`CKernel`.

    Raises :class:`CReadbackParseError` on any construct outside the verified
    plain-C99 subset (e.g. OpenMP pragmas, SIMD intrinsics, BLAS calls,
    ``while``/``goto``, pointer arithmetic, macros).
    """
    tokens, fp_contract_off = _preprocess_and_lex(code)
    parser = _C99Parser(tokens, fp_contract_off)
    kernel = parser.parse_file()
    if parser.tampered_helpers:
        name, line = parser.tampered_helpers[0]
        raise CReadbackMismatch(
            "helper_tampered",
            f"helper function {name!r} does not match its canonical "
            "floor/mod/min/max definition",
            line,
        )
    return kernel

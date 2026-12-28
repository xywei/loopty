"""Strict canonical ISL affine string parser and cached IR helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .cache import (
    _IR_CACHE_CAPACITY,
    _LOCK,
    _MAP_IR_CACHE,
    _get_dim_type,
    _is_basic_isl_map,
    _is_basic_isl_set,
    _StructKey,
)

_FORBIDDEN_SUBSTRINGS = (
    "exists",
    "floor",
    "ceil",
    "mod",
    "/",
    "(",
    ")",
    " or ",
    "not ",
)


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")


_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+)\s*\*?\s*([A-Za-z_][A-Za-z0-9_']*)|([A-Za-z_][A-Za-z0-9_']*)|(\d+))"
)


_CMP_SPLIT_RE = re.compile(r"\s*(<=|>=|<|>|=)\s*")


_AND_SPLIT_RE = re.compile(r"\s+and\s+")


@dataclass(frozen=True)
class _LinConstraint:
    """Linear constraint: ``const + sum(c * v) == 0`` (if ``is_eq``) else ``>= 0``."""

    const: int
    coeffs: tuple[tuple[str, int], ...]
    is_eq: bool

    def coeff_dict(self) -> dict[str, int]:
        return dict(self.coeffs)


@dataclass(frozen=True)
class _ParsedSet:
    tuple_name: str
    params: tuple[str, ...]
    dims: tuple[str, ...]
    constraints: tuple[_LinConstraint, ...]
    is_false: bool = False


@dataclass(frozen=True)
class _ParsedMapPiece:
    in_tuple_name: str
    out_tuple_name: str
    params: tuple[str, ...]
    in_dims: tuple[str, ...]
    out_dims: tuple[str, ...]
    constraints: tuple[_LinConstraint, ...]
    is_false: bool = False


def _split_cmp_atom(atom: str) -> list[str]:
    """Fast non-regex split of comparison chains like ``0 <= i < m``."""
    parts: list[str] = []
    n = len(atom)
    start = 0
    i = 0
    while i < n:
        ch = atom[i]
        if ch == "<" or ch == ">":
            parts.append(atom[start:i])
            if i + 1 < n and atom[i + 1] == "=":
                parts.append(atom[i : i + 2])
                i += 2
            else:
                parts.append(ch)
                i += 1
            start = i
        elif ch == "=":
            parts.append(atom[start:i])
            parts.append("=")
            i += 1
            start = i
        else:
            i += 1
    parts.append(atom[start:])
    return parts


def _parse_lin_expr(
    text: str, allowed_vars: frozenset[str]
) -> tuple[int, dict[str, int]] | None:
    """Parse an integer affine expression like ``-3 + 2x0 - y1`` strictly."""
    s = text.strip()
    if not s:
        return None
    # Ultra-fast paths for the 85%+ of ISL constraint atoms that are 1-2 tokens.
    if s in allowed_vars:
        return 0, {s: 1}
    c0 = s[0]
    if "0" <= c0 <= "9" and s.isdigit():
        return int(s), {}
    if c0 == "-" and len(s) >= 2:
        rest = s[1:]
        if rest in allowed_vars:
            return 0, {rest: -1}
        if rest.isdigit():
            return -int(rest), {}

    # Fast path for two-token ISL canonical sums: ``-1 + m``, ``i + j``, ``n - 1``
    if " + " in s:
        p = s.find(" + ")
        if s.find(" + ", p + 3) < 0 and " - " not in s:
            a, b = s[:p].strip(), s[p + 3 :].strip()
            if a in allowed_vars:
                if b in allowed_vars:
                    return (0, {a: 2}) if a == b else (0, {a: 1, b: 1})
                if b.isdigit():
                    return int(b), {a: 1}
            elif b in allowed_vars:
                if a.isdigit():
                    return int(a), {b: 1}
                if a.startswith("-") and a[1:].isdigit():
                    return -int(a[1:]), {b: 1}
    elif " - " in s:
        p = s.find(" - ")
        if s.find(" - ", p + 3) < 0:
            a, b = s[:p].strip(), s[p + 3 :].strip()
            if a in allowed_vars:
                if b in allowed_vars:
                    return (0, {}) if a == b else (0, {a: 1, b: -1})
                if b.isdigit():
                    return -int(b), {a: 1}
            elif b in allowed_vars and a.isdigit():
                return int(a), {b: -1}

    const = 0
    coeffs: dict[str, int] = {}
    pos = 0
    n = len(s)
    first = True
    while pos < n:
        while pos < n and s[pos] == " ":
            pos += 1
        if pos >= n:
            break
        m = _TERM_RE.match(s, pos)
        if m is None:
            return None
        sign_str, num_var_c, num_var_name, bare_var, bare_num = m.groups()
        if not first and not sign_str:
            return None
        sign = -1 if sign_str == "-" else 1
        if num_var_name is not None:
            if num_var_name not in allowed_vars:
                return None
            coeffs[num_var_name] = coeffs.get(num_var_name, 0) + sign * int(num_var_c)
        elif bare_var is not None:
            if bare_var not in allowed_vars:
                return None
            coeffs[bare_var] = coeffs.get(bare_var, 0) + sign
        elif bare_num is not None:
            const += sign * int(bare_num)
        else:
            return None
        pos = m.end()
        first = False
    if not coeffs:
        return const, coeffs
    cleaned = {k: v for k, v in coeffs.items() if v != 0}
    return const, cleaned


def _sorted_items(d: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """Fast canonical sorted tuple of nonzero ``(var, coeff)`` pairs."""
    n = len(d)
    if n == 0:
        return ()
    if n == 1:
        k, v = next(iter(d.items()))
        return ((k, v),) if v != 0 else ()
    if n == 2:
        it = iter(d.items())
        a = next(it)
        b = next(it)
        if a[1] == 0:
            return (b,) if b[1] != 0 else ()
        if b[1] == 0:
            return (a,)
        return (a, b) if a[0] < b[0] else (b, a)
    return tuple(sorted((k, v) for k, v in d.items() if v != 0))


def _make_constraint(
    lhs_const: int,
    lhs_coeffs: dict[str, int],
    op: str,
    rhs_const: int,
    rhs_coeffs: dict[str, int],
) -> _LinConstraint:
    """Convert ``lhs <op> rhs`` over Z into ``const + sum >= 0`` or ``== 0``."""
    is_eq = op == "="
    if is_eq or op == ">=" or op == ">":
        c = lhs_const - rhs_const - (1 if op == ">" else 0)
        if not rhs_coeffs:
            return _LinConstraint(c, _sorted_items(lhs_coeffs), is_eq)
        if not lhs_coeffs:
            d = {k: -v for k, v in rhs_coeffs.items()}
            return _LinConstraint(c, _sorted_items(d), is_eq)
        d = dict(lhs_coeffs)
        for k, v in rhs_coeffs.items():
            d[k] = d.get(k, 0) - v
        return _LinConstraint(c, _sorted_items(d), is_eq)
    if op == "<=" or op == "<":
        c = rhs_const - lhs_const - (1 if op == "<" else 0)
        if not lhs_coeffs:
            return _LinConstraint(c, _sorted_items(rhs_coeffs), False)
        if not rhs_coeffs:
            d = {k: -v for k, v in lhs_coeffs.items()}
            return _LinConstraint(c, _sorted_items(d), False)
        d = dict(rhs_coeffs)
        for k, v in lhs_coeffs.items():
            d[k] = d.get(k, 0) - v
        return _LinConstraint(c, _sorted_items(d), False)
    raise ValueError(f"unexpected comparison operator: {op!r}")  # pragma: no cover


def _parse_conjunction(
    body: str, allowed_vars: frozenset[str]
) -> tuple[list[_LinConstraint], bool] | None:
    """Parse ``c1 and c2 and ...`` into linear constraints + ``is_false`` flag."""
    body = body.strip()
    if not body or body == "true":
        return [], False
    if body == "false":
        return [], True
    out: list[_LinConstraint] = []
    atoms = body.split(" and ") if " and " in body else [body]
    for atom in atoms:
        atom = atom.strip()
        if not atom or atom == "true":
            continue
        if atom == "false":
            return [], True
        parts = _split_cmp_atom(atom)
        # parts = [expr0, op0, expr1, op1, expr2, ...]
        n_parts = len(parts)
        if n_parts < 3 or (n_parts & 1) == 0:
            return None
        prev = _parse_lin_expr(parts[0], allowed_vars)
        if prev is None:
            return None
        for idx in range(1, n_parts, 2):
            nxt = _parse_lin_expr(parts[idx + 1], allowed_vars)
            if nxt is None:
                return None
            out.append(_make_constraint(prev[0], prev[1], parts[idx], nxt[0], nxt[1]))
            prev = nxt
    return out, False


def _split_params_and_braces(text: str) -> tuple[tuple[str, ...], str] | None:
    """Split ``[p0, p1] -> { inner }`` or ``{ inner }``."""
    s = text.strip()
    brace_l = s.find("{")
    brace_r = s.rfind("}")
    if brace_l < 0 or brace_r != len(s) - 1:
        return None
    prefix = s[:brace_l].strip()
    inner = s[brace_l + 1 : brace_r].strip()
    if not prefix:
        return (), inner
    if not (prefix.startswith("[") and prefix.endswith("->")):
        return None
    p_part = prefix[:-2].strip()
    if not (p_part.startswith("[") and p_part.endswith("]")):
        return None
    raw_params = p_part[1:-1].strip()
    if not raw_params:
        return (), inner
    params = tuple(p.strip() for p in raw_params.split(","))
    if any(not _IDENT_RE.match(p) for p in params):
        return None
    if len(set(params)) != len(params):
        return None
    return params, inner


def _parse_tuple_header(
    tuple_text: str,
    known_vars: set[str],
    synth_prefix: str,
) -> tuple[str, list[str], list[tuple[str, str]]] | None:
    """Parse ``TupleName[slot0, slot1, ...]``."""
    s = tuple_text.strip()
    lb = s.find("[")
    rb = s.rfind("]")
    if lb < 0 or rb != len(s) - 1:
        return None
    tuple_name = s[:lb].strip()
    if tuple_name and not _IDENT_RE.match(tuple_name):
        return None
    inside = s[lb + 1 : rb].strip()
    if not inside:
        return tuple_name, [], []
    dims: list[str] = []
    deferred_eqs: list[tuple[str, str]] = []
    for idx, raw_slot in enumerate(inside.split(",")):
        slot = raw_slot.strip()
        if not slot:
            return None
        if "=" in slot:
            lhs, rhs = slot.split("=", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            if not _IDENT_RE.match(lhs) or lhs in known_vars:
                return None
            known_vars.add(lhs)
            dims.append(lhs)
            deferred_eqs.append((lhs, rhs))
        elif _IDENT_RE.match(slot) and slot not in known_vars:
            known_vars.add(slot)
            dims.append(slot)
        else:
            synth = f"{synth_prefix}{idx}"
            if synth in known_vars:
                return None
            known_vars.add(synth)
            dims.append(synth)
            deferred_eqs.append((synth, slot))
    return tuple_name, dims, deferred_eqs


def _get_map_pieces_cached(
    a_map: Any, *, max_pieces: int = 16
) -> list[_ParsedMapPiece] | None:
    if _MAP_IR_CACHE:
        lookup_key = (_StructKey(a_map, copy=False), max_pieces)
        with _LOCK:
            if lookup_key in _MAP_IR_CACHE:
                _MAP_IR_CACHE.move_to_end(lookup_key)
                return _MAP_IR_CACHE[lookup_key]
    pieces = _parse_map_pieces(a_map, max_pieces=max_pieces)
    store_key = (_StructKey(a_map, copy=True), max_pieces)
    with _LOCK:
        if len(_MAP_IR_CACHE) >= _IR_CACHE_CAPACITY:
            _MAP_IR_CACHE.popitem(last=False)
        _MAP_IR_CACHE[store_key] = pieces
    return pieces


def _parse_single_set(a_set: Any) -> _ParsedSet | None:
    """Strictly parse a single-basic-set ``isl.Set`` with no local divs."""
    if not _is_basic_isl_set(a_set):
        return None
    if a_set.involves_locals():
        return None
    n_bs = a_set.n_basic_set()
    if n_bs == 0:
        return _ParsedSet("", (), (), (), is_false=True)
    if n_bs != 1:
        return None
    text = a_set.to_str()
    if ";" in text or any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    if ":" in inner:
        header, body = inner.split(":", 1)
    else:
        header, body = inner, ""
    known = set(params)
    parsed_hdr = _parse_tuple_header(header, known, "__d_")
    if parsed_hdr is None:
        return None
    tuple_name, dims, deferred_eqs = parsed_hdr
    allowed = frozenset(known)
    constraints: list[_LinConstraint] = []
    for dim_name, rhs_text in deferred_eqs:
        rhs = _parse_lin_expr(rhs_text, allowed)
        if rhs is None:
            return None
        constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
    parsed_body = _parse_conjunction(body, allowed)
    if parsed_body is None:
        return None
    body_cs, is_false = parsed_body
    if is_false:
        return _ParsedSet(tuple_name, params, tuple(dims), (), is_false=True)
    constraints.extend(body_cs)
    # Cross-check exact dimension counts against ISL metadata.
    dt = _get_dim_type()
    if len(params) != a_set.dim(dt.param):
        return None
    if len(dims) != a_set.dim(dt.set):
        return None
    return _ParsedSet(tuple_name, params, tuple(dims), tuple(constraints), False)


def _parse_set_pieces(a_set: Any, *, max_pieces: int = 8) -> list[_ParsedSet] | None:
    """Strictly parse an ``isl.Set`` with ``<= max_pieces`` disjuncts (no locals)."""
    if not _is_basic_isl_set(a_set):
        return None
    if a_set.involves_locals():
        return None
    n_bs = a_set.n_basic_set()
    if n_bs == 0:
        return [_ParsedSet("", (), (), (), is_false=True)]
    if n_bs > max_pieces:
        return None
    text = a_set.to_str()
    if any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    dt = _get_dim_type()
    if len(params) != a_set.dim(dt.param):
        return None
    expected_dims = a_set.dim(dt.set)
    pieces: list[_ParsedSet] = []
    for raw_piece in inner.split(";"):
        piece = raw_piece.strip()
        if not piece:
            return None
        if ":" in piece:
            header, body = piece.split(":", 1)
        else:
            header, body = piece, ""
        known = set(params)
        parsed_hdr = _parse_tuple_header(header, known, "__d_")
        if parsed_hdr is None:
            return None
        tuple_name, dims, deferred_eqs = parsed_hdr
        if len(dims) != expected_dims:
            return None
        allowed = frozenset(known)
        constraints: list[_LinConstraint] = []
        for dim_name, rhs_text in deferred_eqs:
            rhs = _parse_lin_expr(rhs_text, allowed)
            if rhs is None:
                return None
            constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
        parsed_body = _parse_conjunction(body, allowed)
        if parsed_body is None:
            return None
        body_cs, is_false = parsed_body
        if is_false:
            pieces.append(_ParsedSet(tuple_name, params, tuple(dims), (), True))
        else:
            constraints.extend(body_cs)
            pieces.append(
                _ParsedSet(tuple_name, params, tuple(dims), tuple(constraints), False)
            )
    return pieces


def _parse_map_pieces(
    a_map: Any, *, max_pieces: int = 16
) -> list[_ParsedMapPiece] | None:
    """Strictly parse an ``isl.Map`` into ``<= max_pieces`` affine basic-map pieces."""
    if not _is_basic_isl_map(a_map):
        return None
    n_bm = a_map.n_basic_map()
    if n_bm == 0:
        return []
    if n_bm > max_pieces:
        return None
    text = a_map.to_str()
    if any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    dt = _get_dim_type()
    if len(params) != a_map.dim(dt.param):
        return None
    expected_in = a_map.dim(dt.in_)
    expected_out = a_map.dim(dt.out)
    pieces: list[_ParsedMapPiece] = []
    for raw_piece in inner.split(";"):
        piece = raw_piece.strip()
        if not piece:
            return None
        if ":" in piece:
            header, body = piece.split(":", 1)
        else:
            header, body = piece, ""
        if "->" not in header:
            return None
        in_hdr, out_hdr = header.split("->", 1)
        known = set(params)
        parsed_in = _parse_tuple_header(in_hdr, known, "__in_")
        if parsed_in is None:
            return None
        in_tname, in_dims, in_eqs = parsed_in
        parsed_out = _parse_tuple_header(out_hdr, known, "__out_")
        if parsed_out is None:
            return None
        out_tname, out_dims, out_eqs = parsed_out
        if len(in_dims) != expected_in or len(out_dims) != expected_out:
            return None
        allowed = frozenset(known)
        constraints: list[_LinConstraint] = []
        for dim_name, rhs_text in (*in_eqs, *out_eqs):
            rhs = _parse_lin_expr(rhs_text, allowed)
            if rhs is None:
                return None
            constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
        parsed_body = _parse_conjunction(body, allowed)
        if parsed_body is None:
            return None
        body_cs, is_false = parsed_body
        if is_false:
            continue
        constraints.extend(body_cs)
        pieces.append(
            _ParsedMapPiece(
                in_tname,
                out_tname,
                params,
                tuple(in_dims),
                tuple(out_dims),
                tuple(constraints),
                False,
            )
        )
    return pieces

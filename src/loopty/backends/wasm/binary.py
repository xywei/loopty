"""WebAssembly binary parser and exact SIMD128 (0xFD) instruction analyzer."""

from __future__ import annotations

from typing import Any

_SIMD_MNEMONICS_SPEC = """
00:v128.load 01:v128.load8x8_s 02:v128.load8x8_u 03:v128.load16x4_s 04:v128.load16x4_u
05:v128.load32x2_s 06:v128.load32x2_u 07:v128.load8_splat 08:v128.load16_splat
09:v128.load32_splat 0a:v128.load64_splat 0b:v128.store 0c:v128.const 0d:i8x16.shuffle
0e:i8x16.swizzle 0f:i8x16.splat 10:i16x8.splat 11:i32x4.splat 12:i64x2.splat
13:f32x4.splat 14:f64x2.splat 1b:i32x4.extract_lane 1c:i32x4.replace_lane
1f:f32x4.extract_lane 20:f32x4.replace_lane 21:f64x2.extract_lane
22:f64x2.replace_lane 41:f32x4.eq 42:f32x4.ne 43:f32x4.lt 44:f32x4.gt 45:f32x4.le
46:f32x4.ge 4e:v128.and 50:v128.or 51:v128.xor 52:v128.bitselect 54:v128.load8_lane
55:v128.load16_lane 56:v128.load32_lane 57:v128.load64_lane 58:v128.store8_lane
59:v128.store16_lane 5a:v128.store32_lane 5b:v128.store64_lane 5c:v128.load32_zero
5d:v128.load64_zero 60:i8x16.abs 61:i8x16.neg 65:i8x16.narrow_i16x8_s
66:i8x16.narrow_i16x8_u 67:f32x4.ceil 68:f32x4.floor 69:f32x4.trunc 6a:f32x4.nearest
6b:i8x16.shl 6c:i8x16.shr_s 6d:i8x16.shr_u 6e:i8x16.add 71:i8x16.sub 76:i8x16.min_s
78:i8x16.max_s 7c:i16x8.extadd_pairwise_i8x16_s 7d:i16x8.extadd_pairwise_i8x16_u
7e:i32x4.extadd_pairwise_i16x8_s 7f:i32x4.extadd_pairwise_i16x8_u
85:i16x8.narrow_i32x4_s 86:i16x8.narrow_i32x4_u 87:i16x8.extend_low_i8x16_s
88:i16x8.extend_high_i8x16_s 89:i16x8.extend_low_i8x16_u 8a:i16x8.extend_high_i8x16_u
8e:i16x8.add 91:i16x8.sub 95:i16x8.mul 9c:i16x8.extmul_low_i8x16_s
9d:i16x8.extmul_high_i8x16_s a7:i32x4.extend_low_i16x8_s a8:i32x4.extend_high_i16x8_s
a9:i32x4.extend_low_i16x8_u aa:i32x4.extend_high_i16x8_u ab:i32x4.shl ac:i32x4.shr_s
ad:i32x4.shr_u ae:i32x4.add b1:i32x4.sub b5:i32x4.mul ba:i32x4.dot_i16x8_s
bc:i32x4.extmul_low_i16x8_s bd:i32x4.extmul_high_i16x8_s e0:f32x4.abs e1:f32x4.neg
e3:f32x4.sqrt e4:f32x4.add e5:f32x4.sub e6:f32x4.mul e7:f32x4.div e8:f32x4.min
e9:f32x4.max ea:f32x4.pmin eb:f32x4.pmax ec:f64x2.abs ed:f64x2.neg ef:f64x2.sqrt
f0:f64x2.add f1:f64x2.sub f2:f64x2.mul f3:f64x2.div f8:i32x4.trunc_sat_f32x4_s
f9:i32x4.trunc_sat_f32x4_u fa:f32x4.convert_i32x4_s fb:f32x4.convert_i32x4_u
100:i8x16.relaxed_swizzle 101:i32x4.relaxed_trunc_f32x4_s
102:i32x4.relaxed_trunc_f32x4_u 105:f32x4.relaxed_madd 106:f32x4.relaxed_nmadd
107:f64x2.relaxed_madd 108:f64x2.relaxed_nmadd 109:i8x16.relaxed_laneselect
10a:i16x8.relaxed_laneselect 10b:i32x4.relaxed_laneselect
10c:i64x2.relaxed_laneselect 10d:f32x4.relaxed_min 10e:f32x4.relaxed_max
111:i16x8.relaxed_q15mulr_s 112:i16x8.relaxed_dot_i8x16_i7x16_s
113:i32x4.relaxed_dot_i8x16_i7x16_add_s
"""

_SIMD_MNEMONICS: dict[int, str] = {
    int(k, 16): v for tok in _SIMD_MNEMONICS_SPEC.split() for k, v in (tok.split(":"),)
}


def _read_u32_leb(data: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7


def _skip_sleb(data: bytes, pos: int) -> int:
    while data[pos] & 0x80:
        pos += 1
    return pos + 1


def _scan_code_body_simd(
    data: bytes, start: int, end: int, counts: dict[str, int]
) -> int:
    """Decode one Wasm function body and count exact ``0xFD`` SIMD128 instructions."""
    local_groups, pos = _read_u32_leb(data, start)
    for _ in range(local_groups):
        _, pos = _read_u32_leb(data, pos)
        pos += 1
    total = 0
    while pos < end:
        op = data[pos]
        pos += 1
        if op in (0x02, 0x03, 0x04, 0x41, 0x42):
            pos = _skip_sleb(data, pos)
        elif op in (
            0x0C,
            0x0D,
            0x10,
            0x20,
            0x21,
            0x22,
            0x23,
            0x24,
            0x25,
            0x26,
            0x3F,
            0x40,
        ):
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x0E:
            n_targets, pos = _read_u32_leb(data, pos)
            for _ in range(n_targets + 1):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0x11 or 0x28 <= op <= 0x3E:
            _, pos = _read_u32_leb(data, pos)
            _, pos = _read_u32_leb(data, pos)
        elif op == 0x1C:
            n_types, pos = _read_u32_leb(data, pos)
            pos += n_types
        elif op == 0x43:
            pos += 4
        elif op == 0x44:
            pos += 8
        elif op == 0xFC:
            sub, pos = _read_u32_leb(data, pos)
            if sub in (8, 10, 12, 14):
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub in (9, 11, 13, 15, 16, 17):
                _, pos = _read_u32_leb(data, pos)
        elif op == 0xFD:
            sub, pos = _read_u32_leb(data, pos)
            total += 1
            mnem = _SIMD_MNEMONICS.get(sub, f"simd_0x{sub:02x}")
            counts[mnem] = counts.get(mnem, 0) + 1
            if sub <= 0x0B or sub in (0x5C, 0x5D):
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
            elif sub in (0x0C, 0x0D):
                pos += 16
            elif 0x15 <= sub <= 0x22:
                pos += 1
            elif 0x54 <= sub <= 0x5B:
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
                pos += 1
        elif op == 0xFE:
            sub, pos = _read_u32_leb(data, pos)
            if sub == 0x03:
                pos += 1
            else:
                _, pos = _read_u32_leb(data, pos)
                _, pos = _read_u32_leb(data, pos)
    return total


def inspect_wasm_binary(wasm_bytes: bytes) -> dict[str, Any]:
    """Parse a compiled ``.wasm`` binary and return exports and SIMD128 stats."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("invalid WebAssembly binary (missing \\x00asm magic)")
    pos, exported_names, simd_count, simd_breakdown, code_bytes = 8, [], 0, {}, 0
    while pos < len(wasm_bytes):
        sec_id = wasm_bytes[pos]
        sec_size, pos = _read_u32_leb(wasm_bytes, pos + 1)
        sec_end = pos + sec_size
        if sec_id == 7:
            n_exp, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_exp):
                name_len, cur = _read_u32_leb(wasm_bytes, cur)
                exported_names.append(
                    wasm_bytes[cur : cur + name_len].decode("utf-8", "replace")
                )
                _, cur = _read_u32_leb(wasm_bytes, cur + name_len + 1)
        elif sec_id == 10:
            code_bytes = sec_size
            n_funcs, cur = _read_u32_leb(wasm_bytes, pos)
            for _ in range(n_funcs):
                body_size, cur = _read_u32_leb(wasm_bytes, cur)
                simd_count += _scan_code_body_simd(
                    wasm_bytes, cur, cur + body_size, simd_breakdown
                )
                cur += body_size
        pos = sec_end
    return {
        "size_bytes": len(wasm_bytes),
        "code_bytes": code_bytes,
        "exports": tuple(exported_names),
        "simd_opcode_count": simd_count,
        "simd_opcode_breakdown": dict(
            sorted(simd_breakdown.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
    }



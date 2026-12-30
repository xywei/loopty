"""Independent soundness definitions for ``loopty.stdlib.llm`` primitives."""

from __future__ import annotations

import numpy as np

from loopty.stdlib import llm
from soundness.library import close, defines, run

SHAPES = ((0, 3), (3, 0), (1, 1), (2, 2), (4, 5))


def _some(*shape: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(sum(shape) + 97 * seed + 13)
    return rng.uniform(-2.0, 2.0, shape).astype(np.float32)


def _near(got, want) -> None:
    close(got, want, 3e-6)


def _none(*shape: int, dtype=np.float32) -> np.ndarray:
    return np.zeros(shape, dtype)


@defines("llm.rms_norm", "llm.fused_residual_rms_norm")
def llm_rms_norms() -> None:
    eps = np.float32(1e-3)
    for t, d in SHAPES:
        x = _some(t, d)
        res = _some(t, d, seed=1)
        w = _some(d, seed=2)

        x64 = x.astype(float)
        if d > 0:
            rms_x = np.sqrt(np.mean(x64 * x64, axis=1, keepdims=True) + float(eps))
            want_rms = (x64 / rms_x) * w.astype(float)[None, :]
        else:
            want_rms = np.zeros((t, 0), dtype=float)
        got_rms = run(llm.rms_norm, x=x, weight=w, eps=eps, out=_none(t, d))
        _near(got_rms["out"], want_rms)

        both = np.add(x, res, dtype=float)
        if d > 0:
            rms_h = np.sqrt(np.mean(both * both, axis=1, keepdims=True) + float(eps))
            want_fused = (both / rms_h) * w.astype(float)[None, :]
        else:
            want_fused = np.zeros((t, 0), dtype=float)
        got_fused = run(
            llm.fused_residual_rms_norm,
            x=x,
            residual=res,
            weight=w,
            eps=eps,
            h_out=_none(t, d),
            out=_none(t, d),
        )
        _near(got_fused["h_out"], both)
        _near(got_fused["out"], want_fused)


@defines("llm.rope_apply")
def llm_rope() -> None:
    max_pos = 16
    for nt, nh, hd_half in ((0, 2, 2), (1, 1, 1), (3, 2, 4)):
        x = _some(nt, nh, 2 * hd_half)
        angles = np.outer(
            np.arange(max_pos, dtype=float),
            np.linspace(0.1, 1.0, hd_half, dtype=float),
        )
        cos_c = np.cos(angles).astype(np.float32)
        sin_c = np.sin(angles).astype(np.float32)
        pos_ids = (
            np.arange(nt, dtype=np.int32) * 5 + 3
        ) % max_pos
        pos_ids = pos_ids.astype(np.int32)

        want = np.zeros((nt, nh, 2 * hd_half), dtype=float)
        for ti in range(nt):
            p = int(pos_ids[ti])
            for hi in range(nh):
                for j in range(hd_half):
                    xe = float(x[ti, hi, 2 * j])
                    xo = float(x[ti, hi, 2 * j + 1])
                    c = float(cos_c[p, j])
                    s = float(sin_c[p, j])
                    want[ti, hi, 2 * j] = xe * c - xo * s
                    want[ti, hi, 2 * j + 1] = xe * s + xo * c

        got = run(
            llm.rope_apply,
            x=x,
            cos_cache=cos_c,
            sin_cache=sin_c,
            pos_ids=pos_ids,
            out=_none(nt, nh, 2 * hd_half),
        )
        _near(got["out"], want)


@defines("llm.swiglu")
def llm_swiglu() -> None:
    for t, d in SHAPES:
        gate = 2.5 * _some(t, d)
        up = _some(t, d, seed=1)
        g64 = gate.astype(float)
        want = (g64 / (1.0 + np.exp(-g64))) * up.astype(float)
        got = run(llm.swiglu, gate=gate, up=up, out=_none(t, d))
        _near(got["out"], want)


@defines("llm.paged_gqa_decode")
def llm_paged_gqa() -> None:
    cases = (
        (
            0, 2, 2, 2, 4, 2, 2,
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        ),
        (
            2, 1, 2, 3, 4, 0, 2,
            np.zeros((2, 0), dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
        ),
        (
            2, 2, 2, 3, 5, 2, 2,
            np.array([[3, 1], [4, 0]], dtype=np.int32),
            np.array([3, 2], dtype=np.int32),
        ),
        (
            2, 2, 2, 3, 5, 2, 2,
            np.array([[2, 4], [1, 0]], dtype=np.int32),
            np.array([4, 0], dtype=np.int32),
        ),
    )
    for bs, n_kv, g, hd, n_blks, max_blks, blk_sz, bt, sl in cases:
        q = _some(bs, n_kv, g, hd)
        kc = _some(n_blks, n_kv, blk_sz, hd, seed=1)
        vc = _some(n_blks, n_kv, blk_sz, hd, seed=2)
        scale = np.float32(1.0 / np.sqrt(max(hd, 1)))

        want = np.zeros((bs, n_kv, g, hd), dtype=float)
        for bi in range(bs):
            seq_len = int(sl[bi])
            if seq_len <= 0 or max_blks == 0 or blk_sz == 0:
                continue
            k_seq = np.concatenate(
                [kc[bt[bi, lb]] for lb in range(max_blks)], axis=1
            )[:, :seq_len, :].astype(float)
            v_seq = np.concatenate(
                [vc[bt[bi, lb]] for lb in range(max_blks)], axis=1
            )[:, :seq_len, :].astype(float)
            for kh in range(n_kv):
                for gi in range(g):
                    sc = (q[bi, kh, gi].astype(float) @ k_seq[kh].T) * float(scale)
                    sc = sc - sc.max()
                    ex = np.exp(sc)
                    want[bi, kh, gi] = (ex / ex.sum()) @ v_seq[kh]

        got = run(
            llm.paged_gqa_decode,
            q=q,
            k_cache=kc,
            v_cache=vc,
            block_tables=bt,
            seq_lens=sl,
            inv_sqrt_d=scale,
            out=_none(bs, n_kv, g, hd),
        )
        _near(got["out"], want)


@defines("llm.moe_grouped_gemm", "llm.splitk_gemv")
def llm_projections() -> None:
    for nt, k in SHAPES:
        for m in (0, 1, 4):
            n_exp = 3
            x = _some(nt, k)
            w_moe = _some(n_exp, m, k, seed=1)
            eids = (np.arange(nt, dtype=np.int32) * 2 + 1) % n_exp
            eids = eids.astype(np.int32)
            want_moe = np.zeros((nt, m), dtype=float)
            for ti in range(nt):
                ei = int(eids[ti])
                for oi in range(m):
                    want_moe[ti, oi] = float(
                        np.dot(x[ti].astype(float), w_moe[ei, oi].astype(float))
                    )
            got_moe = run(
                llm.moe_grouped_gemm,
                x=x,
                w=w_moe,
                expert_ids=eids,
                out=_none(nt, m),
            )
            _near(got_moe["out"], want_moe)

            w_mv = _some(m, k, seed=2)
            want_mv = np.array(
                [[np.dot(r.astype(float), c.astype(float)) for c in w_mv] for r in x]
            ).reshape(nt, m)
            got_mv = run(llm.splitk_gemv, x=x, w=w_mv, out=_none(nt, m))
            _near(got_mv["out"], want_mv)

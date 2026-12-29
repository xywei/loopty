"""Warp-specialized async TMA and mbarrier circular ring protocol verifier."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, NamedTuple

from lanky.ledger import Fact

from .common import (
    _make_fact,
    _validate_nonneg_int,
    _validate_pos_int,
)


@dataclass(frozen=True)
class WarpGroupRingSpec:
    """Spec of an ``S``-stage Hopper TMA + ``mbarrier`` + WGMMA ring pipeline."""

    stages: int
    producer_warps: int = 4
    consumer_warps: int = 8
    pending: int = 0
    n_tiles: int | None = None
    softmax_overlap: bool = False
    producer_init_phase: int = 1
    consumer_init_phase: int = 0
    release_policy: str = "retired"
    flip_phase_on_wrap: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        _validate_pos_int(self.stages, name="stages")
        _validate_pos_int(self.producer_warps, name="producer_warps")
        _validate_pos_int(self.consumer_warps, name="consumer_warps")
        _validate_nonneg_int(self.pending, name="pending")
        if self.n_tiles is not None:
            _validate_pos_int(self.n_tiles, name="n_tiles")
        if self.producer_init_phase not in (0, 1):
            raise ValueError(
                f"producer_init_phase must be 0 or 1, got {self.producer_init_phase}"
            )
        if self.consumer_init_phase not in (0, 1):
            raise ValueError(
                f"consumer_init_phase must be 0 or 1, got {self.consumer_init_phase}"
            )
        if self.release_policy not in ("retired", "current"):
            raise ValueError(
                "release_policy must be 'retired' or 'current', "
                f"got {self.release_policy!r}"
            )


@dataclass(frozen=True)
class RingProtocolProof:
    """Result of :func:`verify_tma_ring_protocol`."""

    spec: WarpGroupRingSpec
    n_tiles: int
    safe: bool
    race_free: bool
    deadlock_free: bool
    phase_parity_valid: bool
    states_explored: int
    transitions_explored: int
    violation_kind: str | None
    counterexample: tuple[str, ...] | None
    violation_detail: dict[str, Any] | None
    fact: Fact


class _RingState(NamedTuple):
    prod_step: int
    prod_phase: int
    prod_ready: bool
    cons_step: int
    cons_phase: int
    cons_pc: int  # 0=wait_full, 1=issue_wgmma, 2=wait_group, 3=release
    released_count: int
    softmax_done: int
    full_phase: tuple[int, ...]
    empty_phase: tuple[int, ...]
    tma_tile: tuple[int, ...]
    stage_tile: tuple[int, ...]
    inflight: tuple[tuple[int, int], ...]


def _set_idx(seq: tuple[int, ...], idx: int, val: int) -> tuple[int, ...]:
    lst = list(seq)
    lst[idx] = val
    return tuple(lst)


def _reconstruct_trace(
    parent: dict[_RingState, tuple[_RingState | None, str | None]],
    state: _RingState,
    final_action: str | None = None,
) -> tuple[str, ...]:
    steps: list[str] = [final_action] if final_action is not None else []
    cur: _RingState | None = state
    while cur is not None:
        prev, action = parent[cur]
        if action is not None:
            steps.append(action)
        cur = prev
    steps.reverse()
    return tuple(steps)


def verify_tma_ring_protocol(
    spec: WarpGroupRingSpec, *, max_states: int = 200_000
) -> RingProtocolProof:
    """Verify an async Hopper TMA / ``mbarrier`` / WGMMA circular ring via exact BFS."""
    if not isinstance(spec, WarpGroupRingSpec):
        raise TypeError(f"spec must be a WarpGroupRingSpec, got {type(spec).__name__}")
    _validate_pos_int(max_states, name="max_states")

    s_count = spec.stages
    n_tiles = spec.n_tiles if spec.n_tiles is not None else max(2 * s_count + 2, 4)

    init_state = _RingState(
        prod_step=0,
        prod_phase=spec.producer_init_phase,
        prod_ready=False,
        cons_step=0,
        cons_phase=spec.consumer_init_phase,
        cons_pc=0,
        released_count=0,
        softmax_done=0,
        full_phase=(0,) * s_count,
        empty_phase=(0,) * s_count,
        tma_tile=(-1,) * s_count,
        stage_tile=(-1,) * s_count,
        inflight=(),
    )

    def _is_terminal(st: _RingState) -> bool:
        return (
            st.prod_step == n_tiles
            and st.cons_step == n_tiles
            and st.cons_pc == 0
            and st.released_count == n_tiles
            and ((not spec.softmax_overlap) or st.softmax_done == n_tiles)
            and all(t == -1 for t in st.tma_tile)
            and not st.inflight
        )

    def _check_phase_parity(st: _RingState) -> dict[str, Any] | None:
        exp_p = spec.producer_init_phase ^ ((st.prod_step // s_count) & 1)
        if st.prod_phase != exp_p:
            return {
                "role": "producer",
                "step": st.prod_step,
                "actual_phase": st.prod_phase,
                "expected_phase": exp_p,
            }
        exp_c = spec.consumer_init_phase ^ ((st.cons_step // s_count) & 1)
        if st.cons_phase != exp_c:
            return {
                "role": "consumer",
                "step": st.cons_step,
                "actual_phase": st.cons_phase,
                "expected_phase": exp_c,
            }
        if _is_terminal(st):
            for idx in range(s_count):
                tiles_on_stage = (
                    (n_tiles - 1 - idx) // s_count + 1 if idx < n_tiles else 0
                )
                expected_bar = tiles_on_stage & 1
                if (
                    st.full_phase[idx] != expected_bar
                    or st.empty_phase[idx] != expected_bar
                ):
                    return {
                        "role": "terminal_barrier",
                        "stage": idx,
                        "full_phase": st.full_phase[idx],
                        "empty_phase": st.empty_phase[idx],
                        "expected_phase": expected_bar,
                    }
        return None

    parent: dict[_RingState, tuple[_RingState | None, str | None]] = {
        init_state: (None, None)
    }
    adj: dict[_RingState, list[_RingState]] = {init_state: []}
    queue: deque[_RingState] = deque([init_state])
    terminal_states: list[_RingState] = []

    transitions_explored = 0
    violation_kind: str | None = None
    violation_detail: dict[str, Any] | None = None
    counterexample: tuple[str, ...] | None = None

    def _fail(
        kind: str, detail: dict[str, Any], st: _RingState, action: str | None = None
    ) -> None:
        nonlocal violation_kind, violation_detail, counterexample
        violation_kind = kind
        violation_detail = detail
        counterexample = _reconstruct_trace(parent, st, action)

    while queue:
        st = queue.popleft()
        if len(parent) > max_states:
            raise RuntimeError(
                f"state-space limit max_states={max_states} exceeded for "
                f"stages={s_count}, n_tiles={n_tiles}, pending={spec.pending}"
            )
        parity_err = _check_phase_parity(st)
        if parity_err is not None:
            _fail("PHASE_PARITY", parity_err, st)
            break
        if _is_terminal(st):
            terminal_states.append(st)
            continue

        next_edges: list[tuple[str, _RingState]] = []

        # 1. Producer: mbarrier_wait(empty[p_stage], prod_phase)
        if st.prod_step < n_tiles and not st.prod_ready:
            p_stg = st.prod_step % s_count
            if st.empty_phase[p_stg] != st.prod_phase:
                next_edges.append(
                    (
                        f"prod:mbarrier_wait(empty[{p_stg}], phase={st.prod_phase}) "
                        f"[tile={st.prod_step}]",
                        st._replace(prod_ready=True),
                    )
                )

        # 2. Producer: tma_load(p_stage) + mbarrier_arrive_tx(full[p_stage])
        if st.prod_step < n_tiles and st.prod_ready:
            p_stg = st.prod_step % s_count
            act = f"prod:tma_load(stage={p_stg}, tile={st.prod_step})"
            if st.tma_tile[p_stg] != -1:
                _fail(
                    "WAW",
                    {
                        "stage": p_stg,
                        "new_tile": st.prod_step,
                        "active_tma_tile": st.tma_tile[p_stg],
                        "reason": (
                            f"WAW race on stage {p_stg}: producer issued TMA for tile "
                            f"{st.prod_step} while TMA for tile {st.tma_tile[p_stg]} "
                            "is still active"
                        ),
                    },
                    st,
                    act,
                )
                break
            reading_tiles = [t for (t, stg) in st.inflight if stg == p_stg]
            if reading_tiles:
                _fail(
                    "WAR",
                    {
                        "stage": p_stg,
                        "producer_tile": st.prod_step,
                        "inflight_reader_tiles": reading_tiles,
                        "reason": (
                            f"WAR race on stage {p_stg}: producer issued tma_load for "
                            f"tile {st.prod_step} while in-flight WGMMA still reads "
                            f"tile(s) {reading_tiles}"
                        ),
                    },
                    st,
                    act,
                )
                break
            if st.stage_tile[p_stg] != -1 and st.stage_tile[p_stg] >= st.cons_step:
                _fail(
                    "WAR",
                    {
                        "stage": p_stg,
                        "producer_tile": st.prod_step,
                        "unconsumed_tile": st.stage_tile[p_stg],
                        "cons_step": st.cons_step,
                        "reason": (
                            f"WAR race on stage {p_stg}: producer overwrote unconsumed "
                            f"tile {st.stage_tile[p_stg]} with tile {st.prod_step}"
                        ),
                    },
                    st,
                    act,
                )
                break
            nxt_p = st.prod_step + 1
            nxt_phase = (
                st.prod_phase ^ 1
                if (spec.flip_phase_on_wrap and nxt_p % s_count == 0)
                else st.prod_phase
            )
            next_edges.append(
                (
                    act,
                    st._replace(
                        prod_step=nxt_p,
                        prod_phase=nxt_phase,
                        prod_ready=False,
                        tma_tile=_set_idx(st.tma_tile, p_stg, st.prod_step),
                    ),
                )
            )

        # 3. Async TMA transaction completion -> flips full[stage]
        for stg in range(s_count):
            if st.tma_tile[stg] != -1:
                loaded = st.tma_tile[stg]
                flipped = st.full_phase[stg] ^ 1
                next_edges.append(
                    (
                        f"tma:arrive_tx_complete(stage={stg}, tile={loaded}) "
                        f"-> full[{stg}]={flipped}",
                        st._replace(
                            full_phase=_set_idx(st.full_phase, stg, flipped),
                            tma_tile=_set_idx(st.tma_tile, stg, -1),
                            stage_tile=_set_idx(st.stage_tile, stg, loaded),
                        ),
                    )
                )

        # 4. Consumer: mbarrier_wait(full[c_stage], cons_phase)
        if st.cons_step < n_tiles and st.cons_pc == 0:
            c_stg = st.cons_step % s_count
            if st.full_phase[c_stg] != st.cons_phase:
                next_edges.append(
                    (
                        f"cons:mbarrier_wait(full[{c_stg}], phase={st.cons_phase}) "
                        f"[tile={st.cons_step}]",
                        st._replace(cons_pc=1),
                    )
                )

        # 5. Consumer: wgmma_async(c_stage)
        if st.cons_step < n_tiles and st.cons_pc == 1:
            c_stg = st.cons_step % s_count
            act = f"cons:wgmma_async(stage={c_stg}, tile={st.cons_step})"
            if st.tma_tile[c_stg] != -1:
                _fail(
                    "RAW",
                    {
                        "stage": c_stg,
                        "consumer_tile": st.cons_step,
                        "active_tma_tile": st.tma_tile[c_stg],
                        "reason": (
                            f"RAW race on stage {c_stg}: consumer issued wgmma_async "
                            f"for tile {st.cons_step} while TMA write for tile "
                            f"{st.tma_tile[c_stg]} is in flight"
                        ),
                    },
                    st,
                    act,
                )
                break
            if st.stage_tile[c_stg] != st.cons_step:
                _fail(
                    "RAW",
                    {
                        "stage": c_stg,
                        "consumer_tile": st.cons_step,
                        "observed_stage_tile": st.stage_tile[c_stg],
                        "reason": (
                            f"RAW race on stage {c_stg}: consumer read tile "
                            f"{st.cons_step} but stage holds tile "
                            f"{st.stage_tile[c_stg]}"
                        ),
                    },
                    st,
                    act,
                )
                break
            next_edges.append(
                (
                    act,
                    st._replace(
                        cons_pc=2, inflight=(*st.inflight, (st.cons_step, c_stg))
                    ),
                )
            )

        # 6. Consumer: wgmma_wait_group(pending) (+ optional softmax overlap)
        if st.cons_step < n_tiles and st.cons_pc == 2:
            n_retire = max(0, len(st.inflight) - spec.pending)
            retired, remaining = st.inflight[:n_retire], st.inflight[n_retire:]
            new_sm = st.softmax_done + (len(retired) if spec.softmax_overlap else 0)
            sm_note = (
                f"+softmax_overlap(tiles={[t for (t, _) in retired]})"
                if (spec.softmax_overlap and retired)
                else ""
            )
            next_edges.append(
                (
                    f"cons:wgmma_wait_group({spec.pending}){sm_note} "
                    f"[inflight={len(remaining)}]",
                    st._replace(cons_pc=3, softmax_done=new_sm, inflight=remaining),
                )
            )

        # 7. Consumer: mbarrier_arrive(empty[...]) and advance
        if st.cons_step < n_tiles and st.cons_pc == 3:
            new_empty = list(st.empty_phase)
            if spec.release_policy == "current":
                rel_stg = st.cons_step % s_count
                new_empty[rel_stg] ^= 1
                new_released = st.released_count + 1
                act = (
                    f"cons:mbarrier_arrive(empty[{rel_stg}]) "
                    f"[policy=current, tile={st.cons_step}]"
                )
            else:
                new_released = (st.cons_step + 1) - len(st.inflight)
                rel_stages = []
                for tile_id in range(st.released_count, new_released):
                    rel_stg = tile_id % s_count
                    new_empty[rel_stg] ^= 1
                    rel_stages.append(rel_stg)
                act = (
                    f"cons:mbarrier_arrive(empty{rel_stages}) [policy=retired]"
                    if rel_stages
                    else (
                        f"cons:advance_no_release "
                        f"[tile={st.cons_step}, inflight={len(st.inflight)}]"
                    )
                )
            nxt_c = st.cons_step + 1
            nxt_c_phase = (
                st.cons_phase ^ 1
                if (spec.flip_phase_on_wrap and nxt_c % s_count == 0)
                else st.cons_phase
            )
            next_edges.append(
                (
                    act,
                    st._replace(
                        cons_step=nxt_c,
                        cons_phase=nxt_c_phase,
                        cons_pc=0,
                        released_count=new_released,
                        empty_phase=tuple(new_empty),
                    ),
                )
            )

        # 8. Consumer epilogue: drain remaining in-flight WGMMA groups and softmax
        if (
            st.cons_step == n_tiles
            and st.cons_pc == 0
            and (
                st.inflight
                or st.released_count < n_tiles
                or (spec.softmax_overlap and st.softmax_done < n_tiles)
            )
        ):
            new_empty = list(st.empty_phase)
            for tile_id in range(st.released_count, n_tiles):
                new_empty[tile_id % s_count] ^= 1
            next_edges.append(
                (
                    f"cons:epilogue_wait_group(0) [drained={len(st.inflight)}]",
                    st._replace(
                        released_count=n_tiles,
                        softmax_done=n_tiles
                        if spec.softmax_overlap
                        else st.softmax_done,
                        empty_phase=tuple(new_empty),
                        inflight=(),
                    ),
                )
            )

        if not next_edges:
            p_stg_opt = st.prod_step % s_count if st.prod_step < n_tiles else None
            c_stg_opt = st.cons_step % s_count if st.cons_step < n_tiles else None
            _fail(
                "DEADLOCK",
                {
                    "prod_step": st.prod_step,
                    "prod_phase": st.prod_phase,
                    "prod_waiting_stage": p_stg_opt,
                    "cons_step": st.cons_step,
                    "cons_phase": st.cons_phase,
                    "cons_waiting_stage": c_stg_opt,
                    "inflight_wgmma": list(st.inflight),
                    "full_phase": list(st.full_phase),
                    "empty_phase": list(st.empty_phase),
                    "reason": (
                        f"deadlock at prod_step={st.prod_step}/{n_tiles} "
                        f"(phase={st.prod_phase}, stage={p_stg_opt}), "
                        f"cons_step={st.cons_step}/{n_tiles} "
                        f"(phase={st.cons_phase}, stage={c_stg_opt}), "
                        f"inflight={len(st.inflight)}"
                    ),
                },
                st,
            )
            break

        for act, nxt in next_edges:
            transitions_explored += 1
            adj[st].append(nxt)
            if nxt not in parent:
                parent[nxt] = (st, act)
                adj[nxt] = []
                queue.append(nxt)

    # Backwards reachability check for livelock.
    if violation_kind is None:
        rev_adj: dict[_RingState, list[_RingState]] = {s: [] for s in adj}
        for src, dsts in adj.items():
            for dst in dsts:
                rev_adj[dst].append(src)
        can_terminate: set[_RingState] = set(terminal_states)
        rqueue: deque[_RingState] = deque(terminal_states)
        while rqueue:
            for pred in rev_adj[rqueue.popleft()]:
                if pred not in can_terminate:
                    can_terminate.add(pred)
                    rqueue.append(pred)
        if len(can_terminate) != len(adj):
            for st in parent:
                if st not in can_terminate:
                    _fail(
                        "LIVELOCK",
                        {
                            "prod_step": st.prod_step,
                            "cons_step": st.cons_step,
                            "reason": (
                                f"reachable state at prod_step={st.prod_step}, "
                                f"cons_step={st.cons_step} cannot reach "
                                "clean termination"
                            ),
                        },
                        st,
                    )
                    break

    race_free = violation_kind not in ("WAR", "RAW", "WAW")
    deadlock_free = violation_kind not in ("DEADLOCK", "LIVELOCK")
    phase_parity_valid = violation_kind != "PHASE_PARITY"
    safe = violation_kind is None

    fact = _make_fact(
        "tma-ring-safety",
        spec.name
        or (
            f"tma_ring_S{s_count}_P{spec.pending}"
            f"_pw{spec.producer_warps}_cw{spec.consumer_warps}"
        ),
        (
            f"S={s_count}:P={spec.pending}:N={n_tiles}:pin={spec.producer_init_phase}:"
            f"cin={spec.consumer_init_phase}:rel={spec.release_policy}:"
            f"sm={int(spec.softmax_overlap)}:flip={int(spec.flip_phase_on_wrap)}"
        ),
        (
            f"{s_count}-stage TMA/mbarrier/WGMMA ring (pending={spec.pending}, "
            f"producer_warps={spec.producer_warps}, "
            f"consumer_warps={spec.consumer_warps}, "
            f"softmax_overlap={spec.softmax_overlap}) is race-free, deadlock-free, "
            f"and phase-parity-exact over {n_tiles} tiles"
        ),
        safe,
        {
            "stages": s_count,
            "n_tiles": n_tiles,
            "producer_warps": spec.producer_warps,
            "consumer_warps": spec.consumer_warps,
            "pending": spec.pending,
            "softmax_overlap": spec.softmax_overlap,
            "producer_init_phase": spec.producer_init_phase,
            "consumer_init_phase": spec.consumer_init_phase,
            "release_policy": spec.release_policy,
            "flip_phase_on_wrap": spec.flip_phase_on_wrap,
            "states_explored": len(parent),
            "transitions_explored": transitions_explored,
            "race_free": race_free,
            "deadlock_free": deadlock_free,
            "phase_parity_valid": phase_parity_valid,
        },
        label=spec.name,
        refuted_extra=(
            {
                "violation_kind": violation_kind,
                "counterexample": list(counterexample) if counterexample else [],
                "witness": violation_detail,
                "reason": (
                    violation_detail.get("reason", str(violation_kind))
                    if violation_detail
                    else str(violation_kind)
                ),
            }
            if not safe
            else None
        ),
    )
    return RingProtocolProof(
        spec=spec,
        n_tiles=n_tiles,
        safe=safe,
        race_free=race_free,
        deadlock_free=deadlock_free,
        phase_parity_valid=phase_parity_valid,
        states_explored=len(parent),
        transitions_explored=transitions_explored,
        violation_kind=violation_kind,
        counterexample=counterexample,
        violation_detail=violation_detail,
        fact=fact,
    )



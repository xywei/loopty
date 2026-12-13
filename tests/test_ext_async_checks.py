"""Static CUDA copy checks run without a CUDA installation or a GPU."""

from dataclasses import replace

import pytest
from benchmarks.kernels.async_checks import check
from benchmarks.kernels.async_program import AsyncProgram


def program(depth=8, stages=3, steps=1):
    return AsyncProgram(
        256, 128, steps * depth, depth, stages, depth + 2, 66, stages - 1
    )


@pytest.mark.parametrize("depth", [8, 16])
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_all_slots_and_drains(depth, stages):
    for steps in {1, max(stages - 1, 1), stages, stages + 1, 2 * stages + 1}:
        p = program(depth, stages, steps)
        assert check(p)
        # Trace the smallest completions guaranteed by the per-thread wait.
        # A drain iteration commits an empty group, consuming no extra slot.
        groups = []
        ready = set()
        slots = [None] * stages
        consumed = []
        for q in range(steps + stages - 1):
            if q < steps:
                assert slots[q % stages] is None
                slots[q % stages] = q
            groups.append(q if q < steps else None)
            if q < stages - 1:
                continue
            while len(groups) > p.wait_groups:
                ready.add(groups.pop(0))
            slot = (q + p.slot_offset) % stages
            assert slots[slot] in ready
            consumed.append(slots[slot])
            slots[slot] = None
        assert consumed == list(range(steps))
        assert all(group is None for group in groups)
        assert slots == [None] * stages


def test_waiting_for_extra_groups_is_safe():
    p = program(steps=11)
    check(replace(p, wait_groups=0, slot_offset=p.stages + 1))


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"stages": True}, "integers"),
        ({"stages": 4}, "stages"),
        ({"depth": 4}, "depth"),
        ({"m": 0}, "positive"),
        ({"n": 63}, "full tiles"),
        ({"k": 17}, "full tiles"),
        ({"k": 2**23}, "32-bit"),
        ({"pitch_a": 7}, "A pitch"),
        ({"pitch_b": 65}, "B pitch"),
        ({"pitch_a": 64}, "96 KiB"),
        ({"slot_offset": 0}, "read slot"),
        ({"slot_offset": -2}, "signed indexing"),
        ({"slot_offset": 2**31}, "signed indexing"),
        ({"wait_groups": 3}, "wait_groups"),
        ({"wait_groups": -1}, "wait_groups"),
    ],
)
def test_unsafe_geometry_or_slots(changes, reason):
    with pytest.raises(ValueError, match=reason):
        check(replace(program(), **changes))


@pytest.mark.parametrize(
    "missing", ["copy_a", "copy_b", "commit", "wait", "ready", "compute", "release"]
)
def test_missing_action(missing):
    p = program()
    with pytest.raises(ValueError, match="commit|barriers"):
        check(replace(p, actions=tuple(x for x in p.actions if x != missing)))


@pytest.mark.parametrize(
    "first,second", [("ready", "wait"), ("copy_b", "commit"), ("compute", "release")]
)
def test_reordered_action(first, second):
    p = program(steps=4)
    actions = list(p.actions)
    i, j = actions.index(first), actions.index(second)
    actions[i], actions[j] = actions[j], actions[i]
    with pytest.raises(ValueError, match="commit|barriers"):
        check(replace(p, actions=tuple(actions)))


@pytest.mark.parametrize(
    "wrong,reason",
    [
        ((0, 0), "duplicate"),
        ((0, 1), "aligned"),
        ((8, 0), "in-bounds"),
    ],
)
def test_wrong_writer(monkeypatch, wrong, reason):
    original = AsyncProgram.copy_coords

    def altered(self, operand, t, r):
        if operand == "B" and t == 37 and r == 1:
            return wrong
        return original(self, operand, t, r)

    monkeypatch.setattr(AsyncProgram, "copy_coords", altered)
    with pytest.raises(ValueError, match=reason):
        check(program())


def test_short_copy_count(monkeypatch):
    monkeypatch.setattr(AsyncProgram, "rounds", lambda self, operand: 1)
    with pytest.raises(ValueError, match="copy count"):
        check(program())


def test_missing_slot_allocation(monkeypatch):
    monkeypatch.setattr(AsyncProgram, "shared_bytes", property(lambda self: 0))
    with pytest.raises(ValueError, match="allocation"):
        check(program())

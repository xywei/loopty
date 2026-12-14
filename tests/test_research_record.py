"""Skill-only lineage and replay, without running a benchmark."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
from benchmarks.kernels import Simd
from benchmarks.kernels.plan import Refusal
from benchmarks.kernels.tuning import Selection, Trial, schedules_from_report

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".agents/skills/loopty-evolution/scripts/research_record.py"
)
skill = runpy.run_path(str(SCRIPT))
context = dict(
    method="manual",
    hypothesis="packing improves reuse",
    revision="a9a297",
    device="CPU",
    environment="local fixture",
    contract="exact",
    reproduce="python -m driver",
    budget=2,
    submitted=2,
    seed=12,
    workload="matmul 4x4x4 FP64",
)


def test_selection_records_include_failures_and_only_replay_recipes():
    trial = Trial(Simd(), 2, (1,), 0, ("coverage",))
    vendor = Trial("numpy.matmul", 3, (1,), 0, ())
    refused = Refusal(Simd(contract=True), "no FMA")
    report = Selection((vendor, trial), (refused,), None).to_json()
    parent = skill["pack"](report, context)
    assert parent["experiment"]["report"]["refused"][0]["reason"] == "no FMA"
    other = skill["pack"](report, dict(context, method="egraph"))
    next_run = skill["pack"](report, context, parents=[parent, other])
    assert next_run["experiment"]["parents"] == [parent["sha256"], other["sha256"]]
    replay = skill["replay"](json.loads(json.dumps(next_run)), 1)
    assert schedules_from_report(replay) == (trial.schedule,)
    assert set(replay["trials"][0]) == {"kind", "schedule"}
    with pytest.raises(ValueError, match="budget"):
        skill["pack"](report, dict(context, submitted=1))
    with pytest.raises(ValueError, match="budget"):
        skill["pack"](report, dict(context, budget=1))
    with pytest.raises(ValueError, match="budget"):
        skill["replay"](parent, 0)
    parent["experiment"]["context"] = dict(context, seed=999)
    with pytest.raises(ValueError, match="changed"):
        skill["pack"](report, context, parents=[parent])


def test_host_rows_and_artifacts_round_trip(tmp_path):
    metadata, rows, archive = (
        tmp_path / name for name in ("context.json", "run.jsonl", "saved.json")
    )
    metadata.write_text(json.dumps(context))
    samples = dict(ordinary=[1.0, 2.0], prepared=[0.5, 0.8])
    rows.write_text(
        "".join(
            json.dumps(
                dict(
                    case=case,
                    n=16,
                    seed=13,
                    native=True,
                    batch_size=8,
                    samples_s=samples,
                )
            )
            + "\n"
            for case in ("transpose", "gemm")
        )
    )
    archive.write_bytes(
        subprocess.check_output(
            [
                sys.executable,
                SCRIPT,
                "pack",
                metadata,
                "--host",
                rows,
                "--artifact",
                metadata,
            ]
        )
    )
    saved = json.loads(archive.read_bytes())
    assert saved["experiment"]["artifacts"] == {
        "context.json": hashlib.sha256(metadata.read_bytes()).hexdigest()
    }
    replay = subprocess.check_output(
        [
            sys.executable,
            SCRIPT,
            "replay",
            archive,
            "--budget",
            "1",
        ]
    )
    assert json.loads(replay) == [
        dict(name="transpose", n=16, seed=13, rounds=2, batch_size=8, native=True)
    ]

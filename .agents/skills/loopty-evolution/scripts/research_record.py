"""Keep one bounded experiment and its parents. Replay exports data only."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def verify(record):
    data = record["experiment"]
    if data["version"] != 1 or digest(data) != record["sha256"]:
        raise ValueError("unsupported or changed research record")
    return data


def host_inputs(row):
    """Recover measure(**kwargs) parameters, independent of any timings."""
    samples = row["samples_s"]
    rounds = len(samples["ordinary"])
    if not rounds or len(samples["prepared"]) != rounds:
        raise ValueError("expected paired ordinary and prepared samples")
    if type(row["native"]) is not bool:
        raise ValueError("record the native flag explicitly")
    return dict(
        name=row["case"],
        n=row["n"],
        seed=row["seed"],
        rounds=rounds,
        batch_size=row["batch_size"],
        native=row["native"],
    )


def pack(report, context, *, parents=(), artifacts=()):
    """Accept host_suite rows or a Selection.to_json() dictionary."""
    for key in (
        "method",
        "hypothesis",
        "revision",
        "device",
        "environment",
        "contract",
        "reproduce",
    ):
        if not isinstance(context.get(key), str) or not context[key].strip():
            raise ValueError(f"describe {key} in the experiment context")
    if isinstance(report, list):
        for row in report:
            host_inputs(row)
        minimum = len(report)
        kind = "host_suite"
    else:
        if report["version"] != 1:
            raise ValueError("unsupported selection version")
        if type(context.get("seed")) is not int or not context.get("workload"):
            raise ValueError("include seed and workload for tuning selections")
        minimum = sum(
            row["kind"] != "vendor"
            for key in ("trials", "refused")
            for row in report[key]
        )
        kind = "selection"
    budget, submitted = context["budget"], context["submitted"]
    if (
        type(budget) is not int
        or type(submitted) is not int
        or not (0 < budget and minimum <= submitted <= budget)
    ):
        raise ValueError("check submitted count including refusals and budget")

    files = {}
    for path in artifacts:
        if path.name in files:
            raise ValueError("artifact basenames must be unique")
        with path.open("rb") as stream:
            files[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()

    data = dict(
        version=1,
        kind=kind,
        context=context,
        artifacts=files,
        report=report,
        parents=[digest(verify(parent)) for parent in parents],
    )
    return dict(sha256=digest(data), experiment=data)


def replay(record, budget):
    """Prepare a new bounded batch. Drop all timing, evidence and vendor rows."""
    if type(budget) is not int or budget < 1:
        raise ValueError("supply a positive replay budget")
    data = verify(record)
    report = data["report"]
    if data["kind"] == "host_suite":
        return [host_inputs(row) for row in report[:budget]]
    if data["kind"] != "selection":
        raise ValueError("unknown report type")
    trials = [
        dict(kind=row["kind"], schedule=row["schedule"])
        for row in report["trials"]
        if row["kind"] != "vendor"
    ]
    return dict(version=1, trials=trials[:budget])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True, dest="action")
    save = actions.add_parser("pack")
    save.add_argument("context", type=Path)
    source = save.add_mutually_exclusive_group(required=True)
    source.add_argument("--host", type=Path, help="benchmarks.host_suite JSONL file")
    source.add_argument("--selection", type=Path, help="Selection.to_json() file")
    save.add_argument("--parent", type=Path, action="append", default=[])
    save.add_argument("--artifact", type=Path, action="append", default=[])
    resume = actions.add_parser("replay")
    resume.add_argument("record", type=Path)
    resume.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        if args.host:
            report = [
                json.loads(line)
                for line in args.host.read_text().splitlines()
                if line.strip()
            ]
        else:
            report = json.loads(args.selection.read_text())
        result = pack(
            report,
            json.loads(args.context.read_text()),
            parents=[json.loads(path.read_text()) for path in args.parent],
            artifacts=args.artifact,
        )
    else:
        result = replay(json.loads(args.record.read_text()), args.budget)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

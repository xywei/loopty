"""Select schedules on one run and report their performance on a second run."""

import argparse
import csv
import json
import sys
from statistics import median, quantiles


def family(name):
    for prefix in ("cublas-graph", "cublas", "openblas", "mkl"):
        if name.startswith(prefix + "-"):
            return prefix
    if name.startswith(("micro-", "fused-", "blocked-", "panel-")):
        return "manual"
    return "loopty"


def rows(tune, hold):
    if (tune["device"], tune["n"]) != (hold["device"], hold["n"]):
        raise ValueError("mismatched device or shape")
    if abs(tune["seed"] - hold["seed"]) < 2:
        raise ValueError("overlapping input seeds")
    train, test = tune["results"], hold["results"]
    if train.keys() != test.keys():
        raise ValueError("different candidate sets")
    baselines = [name for name in test if family(name) not in ("manual", "loopty")]
    baseline = min(baselines, key=lambda k: median(test[k]["wall"]))
    best = median(test[baseline]["wall"])
    chosen = {}
    for name in sorted(train, key=lambda k: median(train[k]["wall"])):
        chosen.setdefault(family(name), name)
    for name, record in test.items():
        q1, mid, q3 = quantiles(record["wall"], n=4, method="inclusive")
        yield dict(
            device=hold["device"],
            n=hold["n"],
            family=family(name),
            candidate=name,
            selected=int(chosen[family(name)] == name),
            tune_ns=round(median(train[name]["wall"]), 2),
            q1_ns=round(q1, 2),
            median_ns=round(mid, 2),
            q3_ns=round(q3, 2),
            event_ns=round(median(record["samples"]), 2)
            if hold["device"] == "gpu"
            else "",
            baseline=baseline,
            speedup=round(best / mid, 4),
            error=f"{record['error']:.4g}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tune", "hold"):
        parser.add_argument(key, type=argparse.FileType("r"))
    args = parser.parse_args()
    writer = None
    for a, b in zip(args.tune, args.hold, strict=True):
        for row in rows(json.loads(a), json.loads(b)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()

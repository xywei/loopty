"""Inspect named schedule recipes from a trusted Python file. No search or ranking."""

import argparse
import json

from lanky.check import import_path
from lanky.ledger import Ledger

from loopty import IllegalCast
from loopty.implementation import IllegalImplementation
from loopty.proof_gate import proof_gate
from loopty.rewriting import IllegalRewrite
from loopty.schedule import UnbuildableSchedule
from loopty.stdlib.transforms import variants
from loopty.storage import UnsupportedStoragePlan


def evidence(facts):
    ledger = Ledger(facts)
    rows = []
    for fact in facts:
        support = ledger.support(fact)
        rows.append(
            dict(
                id=fact.id,
                kind=fact.kind,
                statement=fact.statement,
                status=fact.status.value,
                effective=support.effective.value,
                heuristic=support.heuristic,
                under=support.under,
                rests_on=fact.rests_on,
            )
        )
    return rows


def inspect_recipes(base, recipes):
    results = []
    baseline = base.facts()
    for name, recipe in recipes.items():
        try:
            _, plan = next(variants(base, [(name, recipe)]))
            reason, _, facts = proof_gate(plan, baseline, minimum="tested")
            buildable, detail = plan.buildable
        except (
            IllegalCast,
            IllegalRewrite,
            IllegalImplementation,
            UnbuildableSchedule,
            UnsupportedStoragePlan,
        ) as exc:
            fact = getattr(exc, "fact", None)
            results.append(
                dict(
                    name=name,
                    state="refused",
                    reason=str(exc),
                    witness=getattr(exc, "instances", None)
                    or getattr(exc, "witness", None),
                    facts=evidence([fact]) if fact is not None else [],
                )
            )
            continue
        results.append(
            dict(
                name=name,
                state="blocked" if reason else "checked",
                reason=reason,
                key=plan.key,
                history=plan.history,
                nest=plan.nest,
                buildable=buildable,
                detail=detail,
                facts=evidence(facts),
            )
        )
    return dict(source=base.key, variants=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="executes Python defining base and recipes")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    module = import_path(args.file)
    report = inspect_recipes(module.base, module.recipes)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return
    print(report["source"])
    for item in report["variants"]:
        print(item["name"], item["state"], item["reason"] or "")
        if "nest" in item:
            print(
                "  ",
                " → ".join(item["nest"]),
                "buildable",
                item["buildable"],
                item["detail"],
            )
        for row in item["facts"]:
            print("  ", row["kind"], row["effective"], row["statement"])


if __name__ == "__main__":
    main()

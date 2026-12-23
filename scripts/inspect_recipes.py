"""Inspect named schedule recipes from a trusted Python file. No search or ranking."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict

from lanky.check import import_path
from lanky.ledger import Ledger
from loopy.diagnostic import LoopyError

from loopty import IllegalCast
from loopty.pipeline.launches import launch_plan
from loopty.schedule import UnbuildableSchedule
from loopty.schedule.implementation import IllegalImplementation
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.stdlib.transforms import variants
from loopty.verify.proof_gate import proof_gate
from loopty.verify.rewriting import IllegalRewrite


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


def launch_report(plan):
    """Export host order and static device events without embedding generated code."""
    return dict(
        launches=[
            dict(name=call.name, events=[asdict(event) for event in call.events])
            for call in plan.launches
        ]
    )


def execution_report(plan):
    """Show the declared event graph and the result of checking this exact plan."""
    result = plan.check()
    return dict(
        reference=[event.name for event in plan.reference],
        events=[asdict(event) for event in plan.events],
        syncs=[asdict(sync) for sync in plan.syncs],
        ok=result.ok,
        witness=asdict(result.witness) if result.witness is not None else None,
    )


def _snapshot(plan, label, previous):
    before = {f.id for f in previous.facts()} if previous is not None else set()
    facts = plan.facts()
    after = {f.id for f in facts}
    return dict(
        label=label,
        nest=plan.nest,
        buildable=plan.buildable[0],
        added=[f.kind for f in facts if f.id not in before],
        removed=[f.kind for f in previous.facts() if f.id not in after]
        if previous is not None
        else [],
    )


def inspect_recipes(base, recipes, *, timeline=False):
    results = []
    baseline = base.facts()
    for name, recipe in recipes.items():
        frames = []
        try:
            if isinstance(recipe, tuple):
                plan = base
                frames.append(_snapshot(plan, "Start", None))
                for step in recipe:
                    label = getattr(step, "__name__", f"Step {len(frames)}")
                    _, result = next(variants(plan, [(label, step)]))
                    frames.append(_snapshot(result, label, plan))
                    plan = result
            else:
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
            if frames:
                frames.append(dict(label=label, refusal=str(exc)))
                results[-1]["steps"] = frames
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
        if frames:
            results[-1]["steps"] = frames
        if timeline and buildable:
            # Keep code generation diagnostics separate from recipe evidence.
            try:
                with redirect_stdout(sys.stderr):
                    results[-1].update(launch_report(launch_plan(plan)))
            except (
                ValueError,
                LoopyError,
                NotImplementedError,
                UnbuildableSchedule,
            ) as exc:
                results[-1]["launch_error"] = str(exc)
    return dict(source=base.key, variants=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="executes Python defining base and recipes")
    parser.add_argument("--only", help="run one named recipe")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="generate target code to inspect static launch and barrier order",
    )
    args = parser.parse_args()
    module = import_path(args.file)
    recipes = module.recipes
    if args.only is not None:
        if args.only not in recipes:
            parser.error(f"unknown recipe {args.only!r}")
        recipes = {args.only: recipes[args.only]}
    report = inspect_recipes(module.base, recipes, timeline=args.timeline)
    if args.timeline and args.json and hasattr(module, "executions"):
        report["executions"] = {
            name: execution_report(plan) for name, plan in module.executions().items()
        }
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
        if "launch_error" in item:
            print("  Timeline unavailable", item["launch_error"])
        for launch in item.get("launches", ()):
            print("  Launch", launch["name"])
            for event in launch["events"]:
                print("    ", event["kind"], event["name"], event["memory"] or "")
        for row in item["facts"]:
            print("  ", row["kind"], row["effective"], row["statement"])


if __name__ == "__main__":
    main()

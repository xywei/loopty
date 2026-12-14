"""Example input for python -m scripts.inspect_recipes scripts/stencil_recipes.py."""

from examples.stencil_skew import jacobi

from loopty import Schedule

base = Schedule(jacobi)


def tile(s):
    return s.tile(jacobi.t, jacobi.i, 8, 8)


def skew(s):
    return s.skew(jacobi.i, by=jacobi.t)


recipes = {
    "Original": (),
    "Tile": (tile,),
    "Skew": (skew,),
    "Skew then tile": (skew, tile),
}


def executions():
    """Additional, independent examples for the inspector's timeline view."""
    from examples.execution.mixed import broken, plan

    return {"Mixed execution": plan, "Missing synchronization": broken}

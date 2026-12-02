"""The three passes of the hexahedron weak gradient as array expressions.

The metric has axes (physical component, reference direction, element, t, s,
r). Each reference direction has its own one-dimensional factor on each axis.
The handwritten Loopty programs and the dense Kronecker reference are in
``examples/hexahedra.py``.
"""


def weak_gradient(xp, G, u, Fr, Fs, Ft):
    weighted = xp.einsum("xdekji,ekji->xdekji", G, u)
    r_pass = xp.einsum("dia,xdekja->xdekji", Fr, weighted)
    s_pass = xp.einsum("djb,xdekbi->xdekji", Fs, r_pass)
    return xp.einsum("dkc,xdecji->xekji", Ft, s_pass)

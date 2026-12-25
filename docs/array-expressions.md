# Tracing an array expression

Write the function once with an array namespace as its first argument. NumPy
runs it eagerly. Pytato traces the same calls into an expression graph, and
`loopty.ir.xp.program_source` turns that graph into an ordinary Loopty program.

```python
from pathlib import Path
import numpy as np
from loopty.ir.xp import program_source

def heat(xp, u):
    return u[1:-1] + 0.1 * (u[2:] - 2 * u[1:-1] + u[:-2])

u = np.arange(6, dtype=np.float64)**2
expected = heat(np, u)
Path("heat_program.py").write_text(program_source(heat, u=u))
```

Generate the file in an environment containing pytato with the public
`pytato.transform.lower_to_index_lambda` interface. The revision used in the
tests can be installed with:

```sh
uv pip install 'pytato @ git+https://github.com/inducer/pytato@d8aae9a2a0c30c61ba6fbc86f640cd740013d2e3'
```

The resulting file needs only Loopty and NumPy. The program accepts the named
inputs and a separate writable `result` buffer. It has one kernel per shared
array expression and one temporary per intermediate, with the node's dtype
and shape. Run `lanky check heat_program.py` to inspect the resulting
obligations, or import its program and pass it to `Schedule`.

The translator accepts concrete NumPy examples or Pytato placeholders. It
supports booleans, native-endian signed and unsigned integers of 8–64 bits,
and `float32` and `float64`. Generated conversions retain NumPy's scalar width
at each intermediate. A sum of `int8` or booleans uses NumPy's platform signed
integer accumulator, and a sum of narrow unsigned values uses its unsigned
counterpart. An explicit `dtype` chooses the accumulator.

Operations include elementwise arithmetic, basic slices, broadcasting,
reshape, transpose, comparisons, where, elementary functions, and maximum, sum and
einsum over axes whose length is a number or a name. A scalar occupies one array cell.
Sum reductions follow the generated Loopty iteration order. Pytato is needed
only at generation time. Tests compare a heat stencil, a batched derivative
matrix contraction, a broadcast conditional and a scalar sum against NumPy
through both native Loopty and compiled C execution.

A shared Pytato size parameter keeps a dimension symbolic in the generated
annotations. To allocate a temporary with that dimension, the translator
reads it from an axis of an input, as in `u.shape[1]`. For example, this
program accepts different row counts across invocations:

```python
import pytato as pt

def blend(xp, u, weights):
    scaled = u * weights
    return scaled + u

n = pt.make_size_param("n")
u = pt.make_placeholder("u", shape=(n, 2), dtype=np.float64)
weights = pt.make_placeholder("weights", shape=(2,), dtype=np.float64)
Path("blend_program.py").write_text(program_source(blend, u=u, weights=weights))
```

The generated program exposes `scaled` as a temporary and `scaled_kernel`
as its producer. Source comments record the array function and line when
Python profiling hooks are available. The maximum propagates NaNs and selects
the later value for equal signed zeros in traversal order.

### Reductions over a named size

A sum, a maximum or an einsum may run over an axis whose length is a name. The
length is read at each call:

```python
def matvec(xp, matrix, vector):
    return xp.einsum("ij,j->i", matrix, vector)

rows, cols = pt.make_size_param("rows"), pt.make_size_param("cols")
matrix = pt.make_placeholder("matrix", (rows, cols), np.float64)
vector = pt.make_placeholder("vector", (cols,), np.float64)
print(program_source(matvec, matrix=matrix, vector=vector))
```

The sum in the generated kernel runs over `Fin[arg_0.shape[1]]`. A call whose arrays
disagree on `cols` raises `ValueError` before anything is written. As in NumPy, a sum
over an empty axis is 0 and a maximum over one raises `ValueError`. The type of the
maximum's kernel says that the axis is not empty: its length is `cols_less_one + 1`.
Pytato takes `initial` only where the length is a number.

An integer array can gather from a concrete axis. For example, `u[indices]`
accepts negative indices down to `-len(u)`. The generated kernel interprets
the index array as NumPy's platform-sized signed indices and adds the axis
length to a negative value once. Values outside the resulting extent raise
`IndexError` on native and compiled calls.

## The hexahedron weak gradient

The entire three-dimensional weak gradient takes four array expressions.
The first multiplies every metric entry by the field. The next two contract
its r and s axes, and the last contracts the t axis and sums the three
reference directions into each physical component. The generated program
exposes the three intermediates as `weighted`, `r_pass`, and `s_pass`.
[Array source](../examples/array_weak_gradient.py) · [Handwritten passes and dense reference](../examples/hexahedra.py)

From the repository root, this writes the specialized program for one
order-three element. It uses the same factor tables as the handwritten example.

```python
from pathlib import Path
from examples import array_weak_gradient, hexahedra
from loopty.ir.xp import program_source

data = hexahedra.inputs(elements=1)["weak_grad"]
arrays = {name: data[name].numpy() for name in ("G", "u", "Fr", "Fs", "Ft")}
source = program_source(array_weak_gradient.weak_gradient, **arrays)
Path("weak_gradient.py").write_text(source)
```

The regression compares all three gradient components with the independent
dense Kronecker operator on the same input, first with NumPy and then with
the generated program running natively, in C, and on OpenCL.

The scalar math functions of `loopty.math` that have NumPy counterparts
are available through the array namespace, including inverse trigonometric
functions, logarithms, rounding, and binary `arctan2`, `fmin`, and `fmax`.
A function of a target's library (`bessel_j`, or one declared with
`@library`) is not yet: an array function that calls one is refused, and a
kernel's body calls it, cell by cell.
Operands use NumPy broadcasting. The generated code contains the original
source line beside each named intermediate when Python has the source file.

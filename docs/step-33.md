# Step 33 · Prepare a worker

[All walkthroughs](showcases.md) · [Previous · Optimize a camera response](step-32.md) · [Next · Process color images](step-34.md)

Start small. Give a second Python process nine timestamps in milliseconds.
It builds the conversion on its own CPU and sends back seconds. Every
answer is a multiple of one eighth, exactly representable in binary.

```python
from examples.steps import step_33
from loopty.stdlib.workers import Worker

step_33.check(Worker(step_33.__file__))
```

The schedule groups four readings together. At index 8 only one remains.
The last group must perform one division and stop.

<div id="trace"></div>

## From a child process to a spare machine

Use a [development checkout](setup.md) with a sibling `../lanky` checkout.
Both ends need a C compiler. The coordinator needs `uv` and the worker
needs Python 3, `uv` and access to download dependencies. Use a trusted SSH
alias with a verified host key and noninteractive login. Review the scripts
first. They run with your account’s permissions.

From the Loopty root, preview the destination and script digests offline.
Replace `lab` with your alias. In Bash, prepare the files for Steps 34–40
together so you only have to install once.

```bash
args=(--host lab)
for i in {34..40}; do
  args+=(--include "examples/steps/step_$i.py")
done
python examples/steps/step_33.py "${args[@]}"
```

For [GPU execution](step-43.md), add `--opencl` to the arguments and
include `examples/steps/step_43.py`. This installs the Python bindings.
The worker needs its own OpenCL driver.

When ready to create `~/loopty-worker`, run the first line below.
The second line repeats just the connection and calculation check.

```bash
python examples/steps/step_33.py "${args[@]}" --apply
python examples/steps/step_33.py --host lab --check
```

The coordinator builds portable Loopty and Lanky wheels. The worker
checks file hashes, creates a Python 3.13 environment, installs locked
third-party packages and the two wheels, checks dependencies and records
`manifest.json`. Hashes catch mismatched files. You still need to trust
the source and the worker. Native code is built at the destination.

Setup refuses an existing directory. Keep both ends on the same version
and use identical scripts. For a separate installation pass a fresh
relative `--directory` to setup and verification and use the same
`directory=` in `Worker`. The following examples use the default directory.

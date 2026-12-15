"""Prepare a trusted worker for the lab. Run python worker_install.py first.

python worker_install.py --host lab                  # preview, no SSH
python worker_install.py --host lab --apply          # install and check
python worker_install.py --host lab --check          # check without installing

For installation use a Loopty checkout with a sibling Lanky checkout.
The coordinator needs uv. The worker needs python3, uv and a C compiler.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.workers import Worker, serve


# 1. Check more than an import. Convert recorded times from milliseconds
# to seconds. Nine readings exercise a short final group on the worker.
@kernel
def seconds(raw: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in raw.dom:
        out[i] = raw[i] / 1000.0


def plan():
    return Schedule(seconds).split(seconds.i, 4)


def convert():
    run = plan().compiled()

    def call(x):
        out = np.empty_like(x)
        run(raw=x, out=out)
        return out

    return call


def walkthrough():
    for i in (0, 4, 8):
        yield plan().explain(point={"i": i}, sizes={"n": 9})


def check(worker):
    x = np.arange(9, dtype=float) * 125
    with worker.connect() as w:
        # Each expected value is an exact multiple of one eighth.
        np.testing.assert_array_equal(w.call("seconds", x), np.arange(9) / 8)
        print("Native worker check passed", w.machine)


# 2. Send only explicit scripts, two portable project wheels and the
# pinned third-party requirements. Local compilers and native libraries
# belong to the destination machine.
def bundle(root, scripts, *, opencl=False):
    files = {p.name: p.read_bytes() for p in scripts}
    files["requirements.txt"] = subprocess.check_output(
        [
            "uv",
            "export",
            "--frozen",
            *(["--extra", "opencl"] if opencl else []),
            "--no-dev",
            "--no-emit-project",
            "--no-emit-package",
            "lanky",
            "--no-header",
        ],
        cwd=root,
    )
    with tempfile.TemporaryDirectory() as tmp:
        for project in [root.parent / "lanky", root]:
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--wheel",
                    "--no-sources",
                    "--out-dir",
                    tmp,
                    str(project),
                ],
                check=True,
            )
        wheels = list(Path(tmp).glob("*-py3-none-any.whl"))
        if {p.name.split("-")[0] for p in wheels} != {"loopty", "lanky"}:
            raise ValueError("expected portable Loopty and Lanky wheels")
        files.update((p.name, p.read_bytes()) for p in wheels)
    return json.dumps(
        {
            name: [hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode()]
            for name, data in files.items()
        },
        sort_keys=True,
    ).encode()


# 3. A venv records absolute paths, so build it in its final location.
# Never overwrite an existing installation. Clean up only the directory
# created by this invocation if installation fails.
INSTALL = """
import base64, hashlib, json, os, pathlib, re, shutil, subprocess, sys
dest = pathlib.Path(sys.argv[1])
files = json.load(sys.stdin)
os.umask(0o077)
dest.mkdir()
try:
    manifest = {}
    for name, (digest, encoded) in files.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*", name):
            raise ValueError("invalid bundle file")
        payload = base64.b64decode(encoded, validate=True)
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("digest mismatch")
        (dest / name).write_bytes(payload)
        manifest[name] = digest
    executable = shutil.which("uv") or str(pathlib.Path.home()/".local/bin/uv")
    def uv(*args):
        subprocess.run([executable, *args], cwd=dest, check=True)
    py = ".venv/bin/python"
    uv("venv", "--python", "3.13", ".venv")
    uv("pip", "install", "--python", py, "--require-hashes", "-r", "requirements.txt")
    uv("pip", "install", "--python", py, "--no-deps",
       *sorted(name for name in files if name.endswith(".whl")))
    uv("pip", "check", "--python", py)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
except BaseException:
    shutil.rmtree(dest)
    raise
"""


def prepare(worker, root, extra, apply=False, *, opencl=False):
    from loopty.stdlib.workers import ssh

    if worker.host is None:
        raise ValueError("choose a trusted host")
    scripts = [Path(worker.script), *extra]
    if len({p.name for p in scripts}) != len(scripts):
        raise ValueError("duplicate script names")
    for path in scripts:
        if path.suffix != ".py" or not path.is_file():
            raise ValueError("expected Python scripts")
    print("Destination", worker.host, worker.directory)
    if opencl:
        print("Including OpenCL dependencies")
    print("Projects", root, root.parent / "lanky")
    print("Python 3.13, dependencies from uv.lock, scripts:")
    for p in scripts:
        print(p, hashlib.sha256(p.read_bytes()).hexdigest())
    if apply:
        command = shlex.join(["python3", "-c", INSTALL, worker.directory])
        subprocess.run(
            [*ssh(worker.host), command],
            input=bundle(root, scripts, opencl=opencl),
            check=True,
            timeout=600,
        )
        check(worker)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host")
    cli.add_argument(
        "--opencl", action="store_true", help="include locked OpenCL dependencies"
    )
    cli.add_argument("--directory", default="loopty-worker")
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--include", type=Path, action="append", default=[])
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        serve(__file__, {"seconds": convert()})
    elif args.apply and not args.host:
        cli.error("--apply requires --host")
    else:
        destination = Worker(__file__, host=args.host, directory=args.directory)
        if args.check or not args.host:
            check(destination)
        else:
            prepare(
                destination,
                args.root.resolve(),
                args.include,
                args.apply,
                opencl=args.opencl,
            )

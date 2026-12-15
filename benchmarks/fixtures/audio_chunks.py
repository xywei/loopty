"""Stream a microphone recording through a local or remote kernel.

python audio_chunks.py              # tiny recording on disk
python audio_chunks.py --ssh lab    # trusted worker configured as in ssh call

Use Loopty, Lanky, NumPy and a C compiler on each machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.resources import ByteBudget, chunks


# 1. Remove a microphone's fixed offset of two counts. Squaring the
# remaining signal gives each sample's contribution to signal energy.
@kernel
def energy(raw: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = (raw[i] - 2.0) * (raw[i] - 2.0)


def plan():
    # A write only depends on the reading with the same index. This
    # permits both independent file slices and adjacent vector lanes.
    i = energy.i
    return Schedule(energy).split(i, 2).simd(i.inner)


def native():
    call = plan().compiled()

    def run(raw):
        out = np.empty_like(raw)
        call(raw=raw, out=out)
        return out

    return run


# 2. Use tiny payload limits so even 17 samples need several reads.
# The disk reader holds seven doubles. A packet permits four inputs.
# The worker can store six doubles, enough for three inputs and outputs.
# These limits cover the named arrays. Transport and runtime allocations
# need additional headroom on a real machine.
READ = ByteBudget("disk read buffer", capacity=56, per_record=8)
PACKET = ByteBudget("packet payload", capacity=32, per_record=8)
WORK = ByteBudget("worker arrays", capacity=48, per_record=16)


def stream(source, dest, run):
    # The file stores little-endian doubles. Read a single window into
    # memory, convert byte order if necessary and emit results in order.
    n, extra = divmod(source.stat().st_size, 8)
    if extra:
        raise ValueError("incomplete sample")
    with source.open("rb") as incoming, dest.open("xb") as outgoing:
        for window in chunks(n, READ):
            count = window.stop - window.start
            raw = np.fromfile(incoming, dtype="<f8", count=count)
            if len(raw) != count:
                raise EOFError("short recording")
            # 3. chunks keeps global coordinates. Subtract the first
            # index of the read buffer to get the corresponding local view.
            for part in chunks(window, PACKET, WORK):
                start = part.start - window.start
                stop = part.stop - window.start
                result = run(raw[start:stop].astype(np.float64, copy=False))
                if result.shape != (stop - start,) or result.dtype != np.float64:
                    raise ValueError("expected one double per sample")
                result.astype("<f8", copy=False).tofile(outgoing)
                del result
            del raw


def walkthrough():
    # Follow local indices in the first three-sample chunk.
    for i in (2, 0, 1):
        yield plan().explain(point={"i": i}, sizes={"n": 3})


def check(run):
    with TemporaryDirectory() as tmp:
        source, dest = Path(tmp) / "recording", Path(tmp) / "energy"
        # Only this small test fixture ever holds an entire recording.
        samples = np.arange(17, dtype="<f8")
        samples.tofile(source)
        stream(source, dest, run)
        answer = np.fromfile(dest, dtype="<f8")
        # Each interval ends where the next begins. Each sample is
        # processed exactly once, including the short final window.
        np.testing.assert_array_equal(answer, np.square(samples - 2))
        print("Energy contributions", answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": native()})
    elif args.ssh:
        from loopty.stdlib.workers import Worker

        with Worker(__file__, host=args.ssh).connect() as peer:
            check(lambda x: peer.call("run", x))
    else:
        check(native())

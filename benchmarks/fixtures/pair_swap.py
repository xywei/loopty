"""pair swap · Exchange adjacent pairs of double-precision values.

Install Loopty and run python pair_swap.py for the proof and a CPU simulation.
Add --cuda to print a complete translation unit, then compile it with nvcc.

    python pair_swap.py --cuda > swap.cu
    nvcc -O3 -arch=sm_70 -std=c++14 swap.cu -lcublas -o swap
    ./swap

Use the architecture of your GPU. Times are microseconds per exchange,
printed as length, method, first call, warm median, minimum and maximum.
"""

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.pipeline.effects import Event, Sync, barrier
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group, Instruction


# 1. What to compute. A pair has two slots, so the shape rules out odd
# lengths. Read both slots from x, write to a separate y. No arithmetic.
@kernel
def swap(x: Arr[Fin[2], Fin[2], Real], y: Arr[Fin[2], Fin[2], Real]):
    for p, j in y.dom:
        y[p, j] = x[p, 1 - j]


# 2. Flatten pair p and slot j into lane i = 2*p+j. The partner is i XOR 1.
# Proof for every even length: XOR changes only the last bit, so the pair
# number is unchanged and j becomes 1-j. Applying it twice gives i back.
# Thus this is a permutation. Each lane has one writer and one consumer.
# Event names below identify operations. Resource names identify storage.
def _copies(group: Group):
    if len(group.members) % 2:
        raise ValueError("neighbor exchange needs pairs of agents")
    sends, receives = [], []
    for i, agent in enumerate(group.members):
        peer = group.members[i ^ 1]
        sends.append(
            Event(
                f"send/{agent}", agent, reads=(f"x/{agent}",), writes=(f"slot/{agent}",)
            )
        )
        receives.append(
            Event(
                f"receive/{agent}",
                agent,
                reads=(f"slot/{peer}",),
                writes=(f"y/{agent}",),
            )
        )
    return tuple(sends), tuple(receives)


# 3. A block shares a small scratchpad. Each lane fills its own slot.
# A barrier orders every arrival before every departure. Group size g
# gives g*g edges, all enforced by a single device instruction.
def _scratchpad(group: Group):
    sends, receives = _copies(group)
    slots = tuple(send.writes[0] for send in sends)
    edges = barrier(sends, receives, participants=group.members, resources=slots)
    return ExecutionPlan(sends + receives, edges)


# 4. Narrow the handoff. Only the peer needs this slot. Since each slot
# has a different address, removing unrelated edges preserves every
# write-before-read dependency. ExecutionPlan.check verifies that claim.
def _direct(group: Group):
    sends, receives = _copies(group)
    edges = []
    for i, send in enumerate(sends):
        receive = receives[i ^ 1]
        pair = group.subgroup("link", (send.agent, receive.agent))
        edges.append(
            Sync(
                send.name,
                receive.name,
                participants=pair.members,
                endpoints=(send.agent, receive.agent),
                resources=send.writes,
            )
        )
    return ExecutionPlan(sends + receives, tuple(edges))


scratchpad = Instruction("scratchpad", _scratchpad, collective=True)
direct = Instruction("direct", _direct, collective=True)


def simulate(plan: ExecutionPlan, inputs: dict[str, int]) -> dict[str, int]:
    """Interpret the example's single-value copies in submission order."""
    plan.check().require()
    memory = {f"x/{agent}": value for agent, value in inputs.items()}
    for event in plan.events:
        (source,), (destination,) = event.reads, event.writes
        memory[destination] = memory[source]
    return {agent: memory[f"y/{agent}"] for agent in inputs}


def check():
    x = np.array([[8.0, 3.0], [9.0, 6.0]])
    y = np.empty_like(x)
    swap(x=Arr.from_numpy(x), y=Arr.from_numpy(y))
    np.testing.assert_array_equal(y, x[:, ::-1])
    group = Group("row", ("a", "b", "c", "d"))
    inputs = dict(zip(group.members, x.ravel(), strict=True))
    for operation in (scratchpad, direct):
        plan = operation(group)
        answer = simulate(plan, inputs)
        np.testing.assert_array_equal(list(answer.values()), y.ravel())
        print(operation.name, len(plan.syncs), "ordering edges", y.ravel())


# 5. Map one group of 128 to a GPU block. A warp is a hardware group
# of 32 lanes. Every pair stays in one warp because 32 is even. We can
# replace a block barrier by four independent warp barriers, then replace
# scratchpad traffic by a register shuffle. All problem sizes below are
# divisible by 128, so all lanes in each full mask actually participate.
BLOCK = Group("block", tuple(map(str, range(128))))
WARPS = tuple(
    BLOCK.subgroup(f"warp{i // 32}", BLOCK.members[i : i + 32])
    for i in range(0, 128, 32)
)


def plan(method):
    if method == "block":
        return scratchpad(BLOCK)
    if method not in ("warp", "shuffle"):
        raise ValueError("unknown exchange method")
    operation = scratchpad if method == "warp" else direct
    result = ExecutionPlan(())
    for warp in WARPS:
        result = result.then(operation(warp))
    return result


# Only lower these exact plans. The plan checks the abstract handoff.
# CUDA instruction semantics and the mapping to memory remain assumptions
# of this tiny backend. The harness checks every output after each batch.
def emit(method, candidate):
    """Recognize the complete template, including masks and lane ownership."""

    def render(checked):
        expected = plan(method)
        if checked.events != expected.events or checked.syncs != expected.syncs:
            raise ValueError("unsupported exchange plan")
        if method == "shuffle":
            body = "y[i] = __shfl_xor_sync(0xffffffffu, x[i], 1);"
        else:
            fence = "__syncthreads()" if method == "block" else "__syncwarp()"
            body = f"""__shared__ double tile[128];
    tile[t] = x[i];
    {fence};
    y[i] = tile[t ^ 1];"""
        return f"""extern "C" __global__ void {method}_swap(
    const double *x, double *y) {{
    const int t = threadIdx.x, i = 128 * blockIdx.x + t;
    {body}
}}"""

    return candidate.lower(render)


# 6. Two controls. Indexed reads are possible because the input is already
# in memory. cuBLAS copies every second item, once for each parity. Both
# methods solve exactly the same permutation. Rotate the launch order,
# preallocate the buffers, and time only device operations with CUDA events.
HARNESS = r"""#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define OK(expr) do { auto e = (expr); if(e != cudaSuccess) { \
  fprintf(stderr, "%s\n", cudaGetErrorString(e)); exit(1); } } while(0)

extern "C" __global__ void indexed_swap(const double *x, double *y) {
    int i = 128 * blockIdx.x + threadIdx.x;
    y[i] = x[i ^ 1];
}

int main() {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 3;
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    const char *names[] = {"block", "warp", "shuffle", "indexed", "cublas"};
    for (int n : {65536, 1048576, 8388608}) {
        const int bytes = n * sizeof(double);
        std::vector<double> in(n), out(n);
        for(int i=0; i<n; ++i) in[i] = i - 31.5;
        double *x, *y;
        OK(cudaMalloc(&x, bytes));
        OK(cudaMalloc(&y, bytes));
        OK(cudaMemcpy(x, in.data(), bytes, cudaMemcpyHostToDevice));
        std::vector<float> samples[5];
        float first[5];
        for (int round=0; round<=20; ++round) {
            for (int j=0; j<5; ++j) {
                int id=(round+j)%5, repeats=round ? 32 : 1;
                OK(cudaMemset(y, 0xff, bytes));
                OK(cudaEventRecord(a));
                for (int r=0; r<repeats; ++r) {
                    switch(id) {
                    case 0: block_swap<<<n/128,128>>>(x,y); break;
                    case 1: warp_swap<<<n/128,128>>>(x,y); break;
                    case 2: shuffle_swap<<<n/128,128>>>(x,y); break;
                    case 4:
                        if (
                        cublasDcopy(handle,n/2,x,2,y+1,2) != CUBLAS_STATUS_SUCCESS ||
                        cublasDcopy(handle,n/2,x+1,2,y,2) != CUBLAS_STATUS_SUCCESS)
                            return 4;
                        break;
                    case 3: indexed_swap<<<n/128,128>>>(x,y); break;
                    }
                }
                OK(cudaGetLastError());
                OK(cudaEventRecord(b));
                OK(cudaEventSynchronize(b));
                float ms;
                OK(cudaEventElapsedTime(&ms,a,b));
                OK(cudaMemcpy(out.data(),y,bytes,cudaMemcpyDeviceToHost));
                for(int i=0; i<n; ++i) if(out[i]!=in[i^1]) return 2;
                if(round) samples[id].push_back(ms*1000/repeats);
                else first[id]=ms*1000;
            }
        }
        for (int id=0; id<5; ++id) {
            auto &v=samples[id];
            std::sort(v.begin(),v.end());
            printf("%d %s %.4f %.4f %.4f %.4f\n", n,names[id],first[id],
                   (v[9]+v[10])/2,v[0],v[19]);
        }
        OK(cudaFree(x));
        OK(cudaFree(y));
    }
    if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) return 5;
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
}
"""


def walkthrough():
    from loopty import Schedule

    for j in (0, 1):
        yield Schedule(swap).explain(point={"p": 0, "j": j}, sizes={})


def timelines():
    # Keep all four participants so the difference between a barrier
    # and a single peer dependency is visible in the prerequisites.
    from loopty.stdlib.progress import Protocol

    group = Group("row", ("a", "b", "c", "d"))
    for operation in (scratchpad, direct):
        yield operation.name, Protocol(operation(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    if parser.parse_args().cuda:
        for method in ("block", "warp", "shuffle"):
            print(emit(method, plan(method)))
        print(HARNESS)
    else:
        check()

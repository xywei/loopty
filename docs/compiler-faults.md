# When a compiler is wrong

A compiler or a driver can give wrong numbers for right C. You do not have to do anything
about it. Before the first build with a compiler, loopty compiles and runs a small program
for each fault it knows, once. A compiler with a fault gets the flag that avoids it. If no flag
does, loopty refuses to build and names a compiler on your machine that is right.

| Fault | Seen in | What loopty does |
| --- | --- | --- |
| [Loops whose first two rounds are special](https://github.com/xywei/loopty/issues/777) | GCC 14, 15, 16 | `-fno-split-loops` |
| [`acc + x * w` in relaxed WebAssembly](https://github.com/xywei/loopty/pull/821) | clang 21, `ziglang` 0.16.0 | `-ffp-contract=off` |
| [A store under a condition runs twice](https://github.com/xywei/loopty/issues/764) | PoCL 7.0, 7.2 on a CPU | `-cl-opt-disable` for such kernels |
| [An update beside a condition runs twice](https://github.com/xywei/loopty/issues/764) | PoCL 7.0 on a CPU | refuses the kernel |

## Look at your machine

```console
$ loopty doctor
gcc 16.2.0, /usr/bin/gcc        good, with a workaround that loopty uses (loop splitting, #777)
zig 0.17.1 for WebAssembly      good
PoCL 7.2, CPU                   good, with a workaround that loopty uses (stores that run twice, #764)
```

`loopty doctor --minutes 5` also compares random kernels on all of them for five minutes.
It exits with 1 if a tool is wrong and loopty cannot avoid it.

## Check your own kernel

`sched.cross_check()` runs a kernel on small inputs in plain Python, in the interpreter and
with every compiler and OpenCL device here, and says who is at fault:

```python
print(Schedule(dot, target="c").cross_check())
```

```text
  gcc 16.2.0                   right
  zig 0.16.0 for WebAssembly   wrong: y[0] = -5, and it has to be 4

zig 0.16.0 for WebAssembly computes dot wrongly at -O3 -ffast-math -mrelaxed-simd. Loopty's C is right: the same C gives y[0] = 4 at -O0 and -5 at -O3.
What to do: compile_wasm(sched, relaxed_simd=False) avoids it. So does the flag -ffp-contract=off.
Example without loopty: ./fault_zig_0.16.0_dot.c
```

The answer is true if nothing is wrong, so `assert sched.cross_check()` is a test. Pass
arrays to check your own inputs. `LOOPTY_CROSS_CHECK=1` checks every kernel before its first
run: a wrong compiler stops the call, and one you do not use gives a warning.

**Agreement is evidence, not a proof.** Only small inputs are tried. Tools built on one
compiler library can share a fault, and the report names them. CUDA is not run, nor are
complex numbers on WebAssembly.

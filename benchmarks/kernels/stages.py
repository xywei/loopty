"""CUDA launch descriptions for a dense product and optional in-place suffix."""

from dataclasses import dataclass

from .async_cuda import output_steps


@dataclass(frozen=True)
class CudaStage:
    entrypoint: str
    code: str
    launch: tuple[int, int]
    shared_bytes: int
    arguments: tuple[str, ...]

    def source(self):
        return self.code


def stages(kernel):
    if kernel.launch is None:
        raise ValueError("cuda_stages requires a CUDA kernel")
    post = kernel.post
    prefix_bias = kernel.problem.epilogue.bias and not post.bias
    args = ("A", "B", "bias", "C") if prefix_bias else ("A", "B", "C")
    first = CudaStage(
        kernel.entrypoint,
        kernel._primary_source(),
        kernel.launch,
        kernel.shared_bytes,
        args,
    )
    if post.identity:
        return (first,)
    m, n, _ = kernel.problem.shape
    size = m * n
    # Full block tiles contain a multiple of 256 elements. Each thread
    # owns exactly one output and reads no other thread's write.
    if size % 256:
        raise ValueError("in-place epilogue requires complete 256-element blocks")
    params = "const double *bias, " if post.bias else ""
    index = f"int col = i % {n};" if post.bias else ""
    body = "\n    ".join(output_steps(post))
    source = f"""extern "C" __global__ void finish_gemm({params}double *C) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    {index}
    double value = C[i];
    {body}
    C[i] = value;
}}
"""
    args = ("bias", "C") if post.bias else ("C",)
    return first, CudaStage("finish_gemm", source, (size // 256, 256), 0, args)

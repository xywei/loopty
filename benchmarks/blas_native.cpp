// Native repeat loops for resident FP64 contractions. All matrices are row
// major.
#include <chrono>
#include <cstdint>
using clock_type = std::chrono::steady_clock;
using Input = const double *;
using Output = double *;
using Run = void (*)(Input, Input, Input, Output, Output);
using Gemm = void (*)(int, int, int, int, int, int, double, Input, int, Input,
                      int, double, Output, int);
extern "C" double cpu(Run run, Gemm gemm, int left, int n, int repeats, Input a,
                      Input u, Input b, Output v, Output y) {
  auto start = clock_type::now();
  for (int i = 0; i < repeats; ++i) {
    if (run)
      run(a, u, b, v, y);
    else {
      // CblasRowMajor, CblasNoTrans, CblasTrans.
      if (left) {
        gemm(101, 111, 111, n, n, n, 1, a, n, u, n, 0, v, n);
        gemm(101, 111, 112, n, n, n, 1, v, n, b, n, 0, y, n);
      } else {
        gemm(101, 111, 112, n, n, n, 1, u, n, b, n, 0, v, n);
        gemm(101, 111, 111, n, n, n, 1, a, n, v, n, 0, y, n);
      }
    }
  }
  return std::chrono::duration<double, std::nano>(clock_type::now() - start)
             .count() /
         repeats;
}

#ifdef USE_GPU
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <stdexcept>
#define CHECK(x)                                                               \
  do {                                                                         \
    int status = (x);                                                          \
    if (status) {                                                              \
      fprintf(stderr, "%s returned %d\n", #x, status);                         \
      throw std::runtime_error(#x);                                            \
    }                                                                          \
  } while (0)
struct Blas {
  cublasHandle_t handle{};
  cudaEvent_t start{}, stop{};
  cudaStream_t stream{};
  cudaGraphExec_t replay[2]{};
  int size{};
  double *p[5]{};
  ~Blas() {
    if (stream)
      cudaStreamSynchronize(stream);
    for (auto exec : replay)
      if (exec)
        cudaGraphExecDestroy(exec);
    for (auto buf : p)
      if (buf)
        cudaFree(buf);
    if (start)
      cudaEventDestroy(start);
    if (stop)
      cudaEventDestroy(stop);
    if (handle)
      cublasDestroy(handle);
    if (stream)
      cudaStreamDestroy(stream);
  }
};
extern "C" Blas *create(int device, int n, int *version) {
  auto *ctx = new Blas;
  try {
    CHECK(cudaSetDevice(device));
    ctx->size = n;
    CHECK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    CHECK(cublasCreate(&ctx->handle));
    CHECK(cublasSetStream(ctx->handle, ctx->stream));
    CHECK(cublasGetVersion(ctx->handle, version));
    CHECK(cudaEventCreate(&ctx->start));
    CHECK(cudaEventCreate(&ctx->stop));
    for (auto &buf : ctx->p)
      CHECK(cudaMalloc(reinterpret_cast<void **>(&buf),
                       sizeof(double) * size_t(n) * n));
    return ctx;
  } catch (...) {
    delete ctx;
    return nullptr;
  }
}
extern "C" void destroy(Blas *ctx) { delete ctx; }
extern "C" double gpu(Blas *ctx, int left, int n, int repeats, double **host,
                      double *wall) {
  try {
    // 0/1 issue the right/left pair eagerly. 2/3 replay the same pair.
    if (left < 0 || left > 3 || n != ctx->size || repeats <= 0)
      return -1;
    const int order = left & 1;
    const bool graph = left >= 2;
    auto stream = ctx->stream;
    const double one = 1, zero = 0;
    auto p = ctx->p;
    auto bytes = sizeof(double) * size_t(n) * n;
    if (host) {
      for (int i = 0; i < 5; i++)
        CHECK(cudaMemcpy(p[i], host[i], bytes, cudaMemcpyHostToDevice));
      CHECK(cudaDeviceSynchronize());
    }
    auto pair = [&]() {
      // cuBLAS reads the transposes. Reverse operands of both products.
      if (order) {
        CHECK(cublasDgemm(ctx->handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                          p[1], n, p[0], n, &zero, p[3], n));
        CHECK(cublasDgemm(ctx->handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one,
                          p[2], n, p[3], n, &zero, p[4], n));
      } else {
        CHECK(cublasDgemm(ctx->handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one,
                          p[2], n, p[1], n, &zero, p[3], n));
        CHECK(cublasDgemm(ctx->handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                          p[3], n, p[0], n, &zero, p[4], n));
      }
    };
    auto &exec = ctx->replay[order];
    if (graph && !exec) {
      // Capture a single pair on the first correctness check. Initialize
      // cuBLAS eagerly and restore both outputs so a no-op cannot pass.
      if (!host)
        return -1;
      pair();
      CHECK(cudaStreamSynchronize(stream));
      for (int i = 3; i < 5; i++)
        CHECK(cudaMemcpy(p[i], host[i], bytes, cudaMemcpyHostToDevice));
      CHECK(cudaDeviceSynchronize());
      cudaGraph_t captured{};
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        pair();
      } catch (...) {
        cudaStreamEndCapture(stream, &captured);
        if (captured)
          cudaGraphDestroy(captured);
        throw;
      }
      CHECK(cudaStreamEndCapture(stream, &captured));
      cudaGraphExec_t instance{};
#if CUDART_VERSION >= 12000
      auto status_code = cudaGraphInstantiate(&instance, captured, 0);
#else
      auto status_code =
          cudaGraphInstantiate(&instance, captured, nullptr, nullptr, 0);
#endif
      cudaGraphDestroy(captured);
      CHECK(status_code);
      exec = instance;
    }
    auto t = clock_type::now();
    CHECK(cudaEventRecord(ctx->start, stream));
    for (int i = 0; i < repeats; i++) {
      if (graph)
        CHECK(cudaGraphLaunch(exec, stream));
      else
        pair();
    }
    CHECK(cudaEventRecord(ctx->stop, stream));
    CHECK(cudaEventSynchronize(ctx->stop));
    *wall = std::chrono::duration<double, std::nano>(clock_type::now() - t)
                .count() /
            repeats;
    float ms;
    CHECK(cudaEventElapsedTime(&ms, ctx->start, ctx->stop));
    if (host)
      CHECK(cudaMemcpy(host[4], p[4], bytes, cudaMemcpyDeviceToHost));
    return ms * 1e6 / repeats;
  } catch (...) {
    return -1;
  }
}
extern "C" double opencl(cl_command_queue q, int repeats, int stages,
                         cl_kernel *kernels, size_t *g, size_t *l,
                         double *wall) {
  cl_event first = nullptr, last = nullptr;
  double result = -1;
  try {
    CHECK(clFinish(q));
    auto t = clock_type::now();
    for (int i = 0; i < repeats; i++) {
      for (int j = 0; j < stages; ++j) {
        auto event =
            (i == 0 && j == 0)
                ? &first
                : ((i == repeats - 1 && j == stages - 1) ? &last : nullptr);
        CHECK(clEnqueueNDRangeKernel(q, kernels[j], 2, nullptr, g + 2 * j,
                                     l + 2 * j, 0, nullptr, event));
      }
    }
    CHECK(clFinish(q));
    *wall = std::chrono::duration<double, std::nano>(clock_type::now() - t)
                .count() /
            repeats;
    cl_ulong a, b;
    CHECK(clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof(a),
                                  &a, nullptr));
    CHECK(clGetEventProfilingInfo(last ? last : first, CL_PROFILING_COMMAND_END,
                                  sizeof(b), &b, nullptr));
    result = double(b - a) / repeats;
  } catch (...) {
  }
  if (first)
    clReleaseEvent(first);
  if (last)
    clReleaseEvent(last);
  return result;
}
#endif

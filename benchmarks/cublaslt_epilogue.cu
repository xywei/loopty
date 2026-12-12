// Host-only cuBLASLt binding. Python owns the stream and all device buffers.
#include <cublasLt.h>
#include <cstdint>
#include <memory>
#include <new>

struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t x{}, y{}, c{}, d{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choices[8]{};
    int count = 0;
    const double *a, *b, *input;
    double *out, alpha, beta;
    void *scratch;
    size_t bytes;
    cudaStream_t stream;

    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};

extern "C" void lt_destroy(Plan *p) { delete p; }

extern "C" int lt_run(Plan *p, int index) {
    if (index < 0 || index >= p->count ||
        p->choices[index].state != CUBLAS_STATUS_SUCCESS)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasLtMatmul(p->handle, p->op, &p->alpha, p->b, p->x, p->a, p->y,
                          &p->beta, p->input, p->c ? p->c : p->d, p->out, p->d,
                          &p->choices[index].algo, p->scratch, p->bytes, p->stream);
}

#define CHECK(call) do { auto status = (call); if (status) return status; } while (0)

extern "C" int lt_prepare(Plan **result, int m, int n, int k, const double *a,
                          const double *b, const double *bias, double *out,
                          double scale, bool relu, bool broadcast, void *scratch,
                          size_t bytes, cudaStream_t stream) {
    std::unique_ptr<Plan> p(new (std::nothrow) Plan{});
    if (!p) return CUBLAS_STATUS_ALLOC_FAILED;
    p->a = a;
    p->b = b;
    p->input = broadcast ? bias : out;
    p->out = out;
    p->alpha = scale;
    p->beta = broadcast ? 1.0 : 0.0;
    p->scratch = scratch;
    p->bytes = bytes;
    p->stream = stream;
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_64F, CUDA_R_64F));
    // Interpret row-major D = A B as column-major D^T = B^T A^T. Each
    // column of D^T gets the same length-N vector, including when ldc = 0.
    CHECK(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_64F, n, k, n));
    CHECK(cublasLtMatrixLayoutCreate(&p->y, CUDA_R_64F, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&p->d, CUDA_R_64F, n, m, n));
    if (broadcast) {
        CHECK(cublasLtMatrixLayoutCreate(&p->c, CUDA_R_64F, n, m, 0));
    } else {
        CHECK(cublasLtMatmulDescSetAttribute(
            p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    auto epilogue = broadcast
        ? (relu ? CUBLASLT_EPILOGUE_RELU : CUBLASLT_EPILOGUE_DEFAULT)
        : (relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS);
    CHECK(cublasLtMatmulDescSetAttribute(
        p->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(
        p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
    // CuPy slices can be contiguous without the default 256-byte alignment.
    auto align = [&](cublasLtMatmulPreferenceAttributes_t key, const double *ptr) {
        uint32_t bytes = 256;
        while (reinterpret_cast<uintptr_t>(ptr) % bytes) bytes /= 2;
        return cublasLtMatmulPreferenceSetAttribute(p->pref, key, &bytes, sizeof(bytes));
    };
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, b));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, a));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, p->input));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, out));
    CHECK(cublasLtMatmulAlgoGetHeuristic(
        p->handle, p->op, p->x, p->y, p->c ? p->c : p->d, p->d,
        p->pref, 8, p->choices, &p->count));
    if (!p->count) return CUBLAS_STATUS_NOT_SUPPORTED;
    *result = p.release();
    return CUBLAS_STATUS_SUCCESS;
}

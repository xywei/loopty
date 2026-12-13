// Harness for python -m benchmarks.exchange. All inputs reside on the GPU.
#include <cublas_v2.h>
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
                        if (cublasDcopy(handle,n/2,x,2,y+1,2) != CUBLAS_STATUS_SUCCESS ||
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

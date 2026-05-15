#include "common.cuh"
#include <iostream>

constexpr int N = 1 << 24;   // 16M elements
constexpr int BLOCK = 256;

float *d_x = nullptr;

__global__ void no_divergence_kernel(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        // 所有线程走同一路径
        v = v * 2.0f + 1.0f;
        x[idx] = v;
    }
}

__global__ void divergence_kernel(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        // 相邻线程交错分支：warp 内容易 divergence
        if (idx & 1) {
            v = v * 2.0f;
        } else {
            v = v + 1.0f;
        }
        x[idx] = v;
    }
}

void launch_no_div(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    no_divergence_kernel<<<grid, BLOCK>>>(d_x, n);
}

void launch_div(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    divergence_kernel<<<grid, BLOCK>>>(d_x, n);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    size_t bytes = N * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_x, bytes));

    std::vector<float> h_x(N, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    float t1 = benchmark_kernel(launch_no_div, 100, 10, N);
    CHECK_CUDA(cudaGetLastError());

    float t2 = benchmark_kernel(launch_div, 100, 10, N);
    CHECK_CUDA(cudaGetLastError());

    std::cout << "=== Warp Divergence Experiment ===\n";
    std::cout << "No divergence kernel time: " << t1 << " ms\n";
    std::cout << "Divergence kernel time   : " << t2 << " ms\n";

    CHECK_CUDA(cudaFree(d_x));
    return 0;
}

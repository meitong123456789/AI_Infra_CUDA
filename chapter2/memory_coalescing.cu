#include "common.cuh"
#include <iostream>

constexpr int N = 1 << 24;
constexpr int BLOCK = 256;

float *d_in = nullptr;
float *d_out = nullptr;

__global__ void coalesced_kernel(const float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx];
    }
}

__global__ void strided_kernel(const float* in, float* out, int n, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int access_idx = (idx * stride) % n;
        out[idx] = in[access_idx];
    }
}

void launch_coalesced(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    coalesced_kernel<<<grid, BLOCK>>>(d_in, d_out, n);
}

void launch_strided_2(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    strided_kernel<<<grid, BLOCK>>>(d_in, d_out, n, 2);
}

void launch_strided_32(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    strided_kernel<<<grid, BLOCK>>>(d_in, d_out, n, 32);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    size_t bytes = N * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_in, bytes));
    CHECK_CUDA(cudaMalloc(&d_out, bytes));

    std::vector<float> h_in(N, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    float t1 = benchmark_kernel(launch_coalesced, 100, 10, N);
    float t2 = benchmark_kernel(launch_strided_2, 100, 10, N);
    float t3 = benchmark_kernel(launch_strided_32, 100, 10, N);

    std::cout << "=== Memory Coalescing Experiment ===\n";
    std::cout << "Coalesced access : " << t1 << " ms\n";
    std::cout << "Stride = 2       : " << t2 << " ms\n";
    std::cout << "Stride = 32      : " << t3 << " ms\n";

    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    return 0;
}

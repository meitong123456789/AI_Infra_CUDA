#include "common.cuh"
#include <iostream>

constexpr int N = 1 << 24;

float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

template<int BLOCK>
__global__ void vec_add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * BLOCK + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

template<int BLOCK>
void launch_vec_add(int n) {
    int grid = (n + BLOCK - 1) / BLOCK;
    vec_add_kernel<BLOCK><<<grid, BLOCK>>>(d_a, d_b, d_c, n);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    size_t bytes = N * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_a, bytes));
    CHECK_CUDA(cudaMalloc(&d_b, bytes));
    CHECK_CUDA(cudaMalloc(&d_c, bytes));

    std::vector<float> h_a(N, 1.0f), h_b(N, 2.0f);
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    float t128 = benchmark_kernel(launch_vec_add<128>, 100, 10, N);
    float t256 = benchmark_kernel(launch_vec_add<256>, 100, 10, N);
    float t512 = benchmark_kernel(launch_vec_add<512>, 100, 10, N);

    std::cout << "=== Block Size Benchmark ===\n";
    std::cout << "Block 128 : " << t128 << " ms\n";
    std::cout << "Block 256 : " << t256 << " ms\n";
    std::cout << "Block 512 : " << t512 << " ms\n";

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));
    return 0;
}

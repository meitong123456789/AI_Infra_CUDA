#include "common.cuh"
#include <iostream>

constexpr int N = 1 << 24;
constexpr int BLOCK = 256;

float *d_x = nullptr;
float *d_sum = nullptr;

__global__ void atomic_sum_kernel(const float* x, float* sum, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(sum, x[idx]);
    }
}

__global__ void block_reduce_atomic_kernel(const float* x, float* sum, int n) {
    __shared__ float sdata[BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float val = 0.0f;
    if (idx < n) val = x[idx];
    sdata[tid] = val;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sum, sdata[0]);
    }
}

void launch_atomic(int n) {
    CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(float)));
    int grid = (n + BLOCK - 1) / BLOCK;
    atomic_sum_kernel<<<grid, BLOCK>>>(d_x, d_sum, n);
}

void launch_block_reduce_atomic(int n) {
    CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(float)));
    int grid = (n + BLOCK - 1) / BLOCK;
    block_reduce_atomic_kernel<<<grid, BLOCK>>>(d_x, d_sum, n);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    size_t bytes = N * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_x, bytes));
    CHECK_CUDA(cudaMalloc(&d_sum, sizeof(float)));

    std::vector<float> h_x(N, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    float t1 = benchmark_kernel(launch_atomic, 50, 10, N);
    float t2 = benchmark_kernel(launch_block_reduce_atomic, 50, 10, N);

    float h_sum = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "=== Atomic vs Block Reduce Experiment ===\n";
    std::cout << "Atomic per thread       : " << t1 << " ms\n";
    std::cout << "Block reduce + atomic   : " << t2 << " ms\n";
    std::cout << "Final sum               : " << h_sum << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_sum));
    return 0;
}

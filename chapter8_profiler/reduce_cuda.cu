#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <chrono>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__global__ void reduce_naive(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(output, input[idx]);
    }
}

__global__ void reduce_shared(const float* input, float* partial, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? input[i] : 0.0f;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

float run_cpu(const std::vector<float>& h_in) {
    return std::accumulate(h_in.begin(), h_in.end(), 0.0f);
}

float run_naive(float* d_in, int n, int block_size) {
    float* d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
    CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));

    int grid = (n + block_size - 1) / block_size;
    reduce_naive<<<grid, block_size>>>(d_in, d_out, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_out;
    CHECK_CUDA(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_out));
    return h_out;
}

float run_shared(float* d_in, int n, int block_size) {
    int grid = (n + block_size - 1) / block_size;
    float* d_partial;
    CHECK_CUDA(cudaMalloc(&d_partial, grid * sizeof(float)));

    reduce_shared<<<grid, block_size, block_size * sizeof(float)>>>(d_in, d_partial, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_partial(grid);
    CHECK_CUDA(cudaMemcpy(h_partial.data(), d_partial, grid * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_partial));

    float sum = std::accumulate(h_partial.begin(), h_partial.end(), 0.0f);
    return sum;
}

int main() {
    int n = 1 << 24;
    int block_size = 256;

    std::vector<float> h_in(n, 1.0f);

    float* d_in;
    CHECK_CUDA(cudaMalloc(&d_in, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    auto t1 = std::chrono::high_resolution_clock::now();
    float cpu_sum = run_cpu(h_in);
    auto t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_ms = t2 - t1;

    t1 = std::chrono::high_resolution_clock::now();
    float naive_sum = run_naive(d_in, n, block_size);
    t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> naive_ms = t2 - t1;

    t1 = std::chrono::high_resolution_clock::now();
    float shared_sum = run_shared(d_in, n, block_size);
    t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> shared_ms = t2 - t1;

    std::cout << "CPU sum: " << cpu_sum << ", time: " << cpu_ms.count() << " ms\n";
    std::cout << "Naive GPU sum: " << naive_sum << ", time: " << naive_ms.count() << " ms\n";
    std::cout << "Shared GPU sum: " << shared_sum << ", time: " << shared_ms.count() << " ms\n";

    CHECK_CUDA(cudaFree(d_in));
    return 0;
}

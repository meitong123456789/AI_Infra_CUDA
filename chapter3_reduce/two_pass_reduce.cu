#include "common.cuh"
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>

constexpr int BLOCK = 256;
constexpr int N = 1 << 24;

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_pass1(const float* x, float* partial, int n) {
    __shared__ float warp_sums[BLOCK / 32];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        local_sum += x[i];
    }

    local_sum = warp_reduce_sum(local_sum);

    int lane = tid & 31;
    int warp_id = tid >> 5;

    if (lane == 0) {
        warp_sums[warp_id] = local_sum;
    }
    __syncthreads();

    float block_sum = 0.0f;
    if (warp_id == 0) {
        block_sum = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);

        if (lane == 0) {
            partial[blockIdx.x] = block_sum;
        }
    }
}

__global__ void reduce_pass2(const float* partial, float* out, int n) {
    __shared__ float sdata[BLOCK];

    int tid = threadIdx.x;
    float val = (tid < n) ? partial[tid] : 0.0f;
    sdata[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out = sdata[0];
    }
}

float cpu_reduce_sum(const std::vector<float>& x) {
    double sum = 0.0;
    for (float v : x) sum += v;
    return static_cast<float>(sum);
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::vector<float> h_x(N);
    for (int i = 0; i < N; ++i) h_x[i] = 1.0f;

    float cpu = cpu_reduce_sum(h_x);

    float *d_x, *d_partial, *d_out;
    size_t bytes = N * sizeof(float);
    int grid = 1024;

    CHECK_CUDA(cudaMalloc(&d_x, bytes));
    CHECK_CUDA(cudaMalloc(&d_partial, grid * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    reduce_pass1<<<grid, BLOCK>>>(d_x, d_partial, N);
    reduce_pass2<<<1, BLOCK>>>(d_partial, d_out, grid);
    CHECK_CUDA(cudaDeviceSynchronize());

    float gpu = 0.0f;
    CHECK_CUDA(cudaMemcpy(&gpu, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "CPU sum: " << cpu << "\n";
    std::cout << "GPU sum: " << gpu << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_partial));
    CHECK_CUDA(cudaFree(d_out));
    return 0;
}

#include "common.cuh"
#include <iostream>
#include <vector>
#include <numeric>
#include <chrono>

constexpr int BLOCK = 256;
constexpr int N = 1 << 24;   // 16M elements

float* d_x = nullptr;
float* d_out = nullptr;

//
// ---------------- CPU Reference ----------------
//
float cpu_reduce_sum(const std::vector<float>& x) {
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        sum += x[i];
    }
    return static_cast<float>(sum);
}

//
// ---------------- V1: Naive Atomic ----------------
// 每个线程处理多个元素（grid-stride loop）
// 然后 atomicAdd 到一个全局标量
//
__global__ void reduce_atomic_kernel(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        local_sum += x[i];
    }

    atomicAdd(out, local_sum);
}

//
// ---------------- V2: Shared Memory Tree Reduce ----------------
// 每个 block 先在 shared memory 中做树形归约
// 最后 block 0 thread 0 atomicAdd 到全局结果
//
__global__ void reduce_shared_kernel(const float* x, float* out, int n) {
    __shared__ float sdata[BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        local_sum += x[i];
    }

    sdata[tid] = local_sum;
    __syncthreads();

    // 树形归约
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out, sdata[0]);
    }
}

//
// ---------------- Warp Reduce Helper ----------------
// warp 内使用 shuffle 做归约
//
__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

//
// ---------------- V3: Warp Shuffle + Block Reduce ----------------
// 先 warp 内 reduce，再把每个 warp 的结果写到 shared memory
// 最后第一个 warp 再做一次 reduce
//
__global__ void reduce_shuffle_kernel(const float* x, float* out, int n) {
    __shared__ float warp_sums[BLOCK / 32];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (int i = idx; i < n; i += stride) {
        local_sum += x[i];
    }

    // 1) warp 内归约
    local_sum = warp_reduce_sum(local_sum);

    // 2) 每个 warp 的 lane0 写入 shared memory
    int lane = tid % 32;
    int warp_id = tid / 32;

    if (lane == 0) {
        warp_sums[warp_id] = local_sum;
    }
    __syncthreads();

    // 3) 仅第一个 warp 处理所有 warp 的部分和
    float block_sum = 0.0f;
    if (warp_id == 0) {
        block_sum = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);

        if (lane == 0) {
            atomicAdd(out, block_sum);
        }
    }
}

//
// ---------------- Launch Wrappers ----------------
//
void launch_reduce_atomic(int n) {
    CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
    int grid = 1024;  // 固定一个较大的 grid，便于 grid-stride loop
    reduce_atomic_kernel<<<grid, BLOCK>>>(d_x, d_out, n);
    CHECK_CUDA(cudaGetLastError());
}

void launch_reduce_shared(int n) {
    CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
    int grid = 1024;
    reduce_shared_kernel<<<grid, BLOCK>>>(d_x, d_out, n);
    CHECK_CUDA(cudaGetLastError());
}

void launch_reduce_shuffle(int n) {
    CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
    int grid = 1024;
    reduce_shuffle_kernel<<<grid, BLOCK>>>(d_x, d_out, n);
    CHECK_CUDA(cudaGetLastError());
}

//
// ---------------- Correctness Check ----------------
//
void check_result(const char* name, float gpu, float cpu) {
    float diff = std::fabs(gpu - cpu);
    float rel = diff / (std::fabs(cpu) + 1e-6f);

    std::cout << name << " => GPU: " << gpu
              << ", CPU: " << cpu
              << ", abs diff: " << diff
              << ", rel diff: " << rel
              << ((rel < 1e-5f) ? " [PASS]" : " [WARN]")
              << "\n";
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::vector<float> h_x(N);
    for (int i = 0; i < N; ++i) {
        h_x[i] = 1.0f + (i % 3) * 0.1f;
    }

    size_t bytes = N * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_x, bytes));
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    // CPU reference
    auto cpu_begin = std::chrono::high_resolution_clock::now();
    float cpu_sum = cpu_reduce_sum(h_x);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count();

    std::cout << "===== Reduce Sum Benchmark =====\n";
    std::cout << "N = " << N << ", BLOCK = " << BLOCK << "\n";
    std::cout << "CPU reference time: " << cpu_ms << " ms\n";

    // V1
    launch_reduce_atomic(N);
    CHECK_CUDA(cudaDeviceSynchronize());
    float gpu_sum_atomic = 0.0f;
    CHECK_CUDA(cudaMemcpy(&gpu_sum_atomic, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    check_result("Naive Atomic", gpu_sum_atomic, cpu_sum);
    float t_atomic = time_kernel_ms(launch_reduce_atomic, N, 10, 100);

    // V2
    launch_reduce_shared(N);
    CHECK_CUDA(cudaDeviceSynchronize());
    float gpu_sum_shared = 0.0f;
    CHECK_CUDA(cudaMemcpy(&gpu_sum_shared, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    check_result("Shared Tree Reduce", gpu_sum_shared, cpu_sum);
    float t_shared = time_kernel_ms(launch_reduce_shared, N, 10, 100);

    // V3
    launch_reduce_shuffle(N);
    CHECK_CUDA(cudaDeviceSynchronize());
    float gpu_sum_shuffle = 0.0f;
    CHECK_CUDA(cudaMemcpy(&gpu_sum_shuffle, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    check_result("Warp Shuffle Reduce", gpu_sum_shuffle, cpu_sum);
    float t_shuffle = time_kernel_ms(launch_reduce_shuffle, N, 10, 100);

    std::cout << "\n===== Timing (average over 100 runs) =====\n";
    std::cout << "Naive Atomic         : " << t_atomic << " ms\n";
    std::cout << "Shared Tree Reduce   : " << t_shared << " ms\n";
    std::cout << "Warp Shuffle Reduce  : " << t_shuffle << " ms\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out));
    return 0;
}

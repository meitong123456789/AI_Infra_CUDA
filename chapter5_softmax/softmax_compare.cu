#include "common.cuh"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

constexpr int ROWS = 4096;
constexpr int COLS = 1024;
constexpr int THREADS = 256;

float* d_x = nullptr;
float* d_y = nullptr;
float* d_tmp = nullptr;   // 用于中间结果，比如 scale 后的输出

//
// ---------------- CPU Reference ----------------
//
void cpu_naive_softmax(const std::vector<float>& x,
                       std::vector<float>& y,
                       int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float e = std::exp(x[r * cols + c]);
            y[r * cols + c] = e;
            sum += e;
        }
        for (int c = 0; c < cols; ++c) {
            y[r * cols + c] /= sum;
        }
    }
}

void cpu_safe_softmax(const std::vector<float>& x,
                      std::vector<float>& y,
                      int rows, int cols,
                      float scale = 1.0f) {
    for (int r = 0; r < rows; ++r) {
        float max_val = -1e20f;
        for (int c = 0; c < cols; ++c) {
            float v = x[r * cols + c] * scale;
            max_val = std::max(max_val, v);
        }

        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float v = x[r * cols + c] * scale;
            float e = std::exp(v - max_val);
            y[r * cols + c] = e;
            sum += e;
        }

        for (int c = 0; c < cols; ++c) {
            y[r * cols + c] /= sum;
        }
    }
}

//
// ---------------- Device Helpers ----------------
//
__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__inline__ __device__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

template<int NUM_WARPS>
__inline__ __device__ float block_reduce_sum(float val) {
    __shared__ float shared[NUM_WARPS];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) shared[warp_id] = val;
    __syncthreads();

    val = (threadIdx.x < NUM_WARPS) ? shared[lane] : 0.0f;
    if (warp_id == 0) val = warp_reduce_sum(val);
    return val;
}

template<int NUM_WARPS>
__inline__ __device__ float block_reduce_max(float val) {
    __shared__ float shared[NUM_WARPS];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) shared[warp_id] = val;
    __syncthreads();

    val = (threadIdx.x < NUM_WARPS) ? shared[lane] : -1e20f;
    if (warp_id == 0) val = warp_reduce_max(val);
    return val;
}

//
// ---------------- V1: Safe Softmax 3-pass ----------------
// 一个 block 处理一行
//
__global__ void softmax_safe_kernel(const float* x, float* y, int rows, int cols) {
    constexpr int NUM_WARPS = THREADS / 32;
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;

    // pass1: max
    float local_max = -1e20f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, row_x[c]);
    }
    float row_max = block_reduce_max<NUM_WARPS>(local_max);

    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();

    // pass2: exp + sum
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(row_x[c] - s_max);
        row_y[c] = e; // 暂存 exp
        local_sum += e;
    }
    float row_sum = block_reduce_sum<NUM_WARPS>(local_sum);

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = row_sum;
    __syncthreads();

    // pass3: normalize
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        row_y[c] /= s_sum;
    }
}

//
// ---------------- V2: Online Softmax ----------------
// 在线维护 (m, d)
// 合并 max 和 sum 的逻辑
//
// 递推公式：
// new_m = max(old_m, x)
// new_d = old_d * exp(old_m - new_m) + exp(x - new_m)
//
__global__ void softmax_online_kernel(const float* x, float* y, int rows, int cols) {
    constexpr int NUM_WARPS = THREADS / 32;
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;

    float local_m = -1e20f;
    float local_d = 0.0f;

    // 每个线程处理若干列，在线更新局部 (m, d)
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = row_x[c];
        float new_m = fmaxf(local_m, v);
        local_d = local_d * expf(local_m - new_m) + expf(v - new_m);
        local_m = new_m;
    }

    // 先做 block 级 max
    float row_m = block_reduce_max<NUM_WARPS>(local_m);

    __shared__ float s_m;
    if (threadIdx.x == 0) s_m = row_m;
    __syncthreads();

    // 把每个线程的 local_d 重新对齐到全局 row_m 上
    float adjusted_d = local_d * expf(local_m - s_m);
    float row_d = block_reduce_sum<NUM_WARPS>(adjusted_d);

    __shared__ float s_d;
    if (threadIdx.x == 0) s_d = row_d;
    __syncthreads();

    // 输出 softmax
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        row_y[c] = expf(row_x[c] - s_m) / s_d;
    }
}

//
// ---------------- Scale Kernel ----------------
// 单独做 x * scale
//
__global__ void scale_kernel(const float* x, float* y, float scale, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        y[idx] = x[idx] * scale;
    }
}

//
// ---------------- V3: Fused Scale + Softmax ----------------
// 把 scale 融入 softmax 内部
//
__global__ void softmax_scale_fused_kernel(const float* x, float* y,
                                           int rows, int cols, float scale) {
    constexpr int NUM_WARPS = THREADS / 32;
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* row_x = x + row * cols;
    float* row_y = y + row * cols;

    // pass1: max of scaled input
    float local_max = -1e20f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = row_x[c] * scale;
        local_max = fmaxf(local_max, v);
    }
    float row_max = block_reduce_max<NUM_WARPS>(local_max);

    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();

    // pass2: exp + sum
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = row_x[c] * scale;
        float e = expf(v - s_max);
        row_y[c] = e;
        local_sum += e;
    }
    float row_sum = block_reduce_sum<NUM_WARPS>(local_sum);

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = row_sum;
    __syncthreads();

    // pass3: normalize
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        row_y[c] /= s_sum;
    }
}

//
// ---------------- Launch Wrappers ----------------
//
constexpr float SCALE = 1.0f / 8.0f;

void launch_safe() {
    softmax_safe_kernel<<<ROWS, THREADS>>>(d_x, d_y, ROWS, COLS);
    CHECK_CUDA(cudaGetLastError());
}

void launch_online() {
    softmax_online_kernel<<<ROWS, THREADS>>>(d_x, d_y, ROWS, COLS);
    CHECK_CUDA(cudaGetLastError());
}

void launch_scale_then_softmax() {
    int total = ROWS * COLS;
    int block = 256;
    int grid = (total + block - 1) / block;
    scale_kernel<<<grid, block>>>(d_x, d_tmp, SCALE, total);
    softmax_safe_kernel<<<ROWS, THREADS>>>(d_tmp, d_y, ROWS, COLS);
    CHECK_CUDA(cudaGetLastError());
}

void launch_fused_scale_softmax() {
    softmax_scale_fused_kernel<<<ROWS, THREADS>>>(d_x, d_y, ROWS, COLS, SCALE);
    CHECK_CUDA(cudaGetLastError());
}

//
// ---------------- Correctness Check ----------------
//
bool check_close(const std::vector<float>& a,
                 const std::vector<float>& b,
                 float atol = 1e-4f,
                 float rtol = 1e-4f) {
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float tol = atol + rtol * std::fabs(a[i]);
        if (diff > tol) {
            std::cout << "Mismatch at " << i
                      << ", a=" << a[i]
                      << ", b=" << b[i]
                      << ", diff=" << diff
                      << ", tol=" << tol << "\n";
            return false;
        }
    }
    return true;
}

void print_row_sum_stats(const std::vector<float>& y, int rows, int cols, const char* name) {
    float min_sum = 1e20f, max_sum = -1e20f;
    for (int r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) s += y[r * cols + c];
        min_sum = std::min(min_sum, s);
        max_sum = std::max(max_sum, s);
    }
    std::cout << name << " row sum range: [" << min_sum << ", " << max_sum << "]\n";
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::vector<float> h_x(ROWS * COLS);
    std::vector<float> h_ref(ROWS * COLS);
    std::vector<float> h_out(ROWS * COLS);
    std::vector<float> h_bad(ROWS * COLS);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (auto& v : h_x) {
        v = dist(rng);
    }

    // 人为制造几个大值，演示 naive softmax 的不稳定
    h_x[0] = 1000.0f;
    h_x[1] = 1001.0f;
    h_x[2] = 1002.0f;

    size_t bytes = size_t(ROWS) * COLS * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_x, bytes));
    CHECK_CUDA(cudaMalloc(&d_y, bytes));
    CHECK_CUDA(cudaMalloc(&d_tmp, bytes));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    // CPU naive: 演示不稳定
    cpu_naive_softmax(h_x, h_bad, ROWS, COLS);
    std::cout << "===== Softmax Benchmark =====\n";
    std::cout << "Shape: [" << ROWS << ", " << COLS << "]\n";
    std::cout << "Naive CPU softmax first row first 3 values: "
              << h_bad[0] << ", " << h_bad[1] << ", " << h_bad[2] << "\n";

    // CPU safe reference
    auto cpu_begin = std::chrono::high_resolution_clock::now();
    cpu_safe_softmax(h_x, h_ref, ROWS, COLS);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count();
    print_row_sum_stats(h_ref, ROWS, COLS, "CPU safe softmax");
    std::cout << "CPU safe softmax time: " << cpu_ms << " ms\n";

    // V1: safe softmax
    launch_safe();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok_safe = check_close(h_ref, h_out);
    print_row_sum_stats(h_out, ROWS, COLS, "GPU safe softmax");
    float safe_ms = benchmark_ms(launch_safe, 10, 100);

    std::cout << "\n[GPU Safe Softmax 3-pass]\n";
    std::cout << "Correctness: " << (ok_safe ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << safe_ms << " ms\n";

    // V2: online softmax
    launch_online();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok_online = check_close(h_ref, h_out, 1e-4f, 1e-4f);
    print_row_sum_stats(h_out, ROWS, COLS, "GPU online softmax");
    float online_ms = benchmark_ms(launch_online, 10, 100);

    std::cout << "\n[GPU Online Softmax]\n";
    std::cout << "Correctness: " << (ok_online ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << online_ms << " ms\n";

    // scale + softmax (unfused)
    cpu_safe_softmax(h_x, h_ref, ROWS, COLS, SCALE);

    launch_scale_then_softmax();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok_sep = check_close(h_ref, h_out);
    print_row_sum_stats(h_out, ROWS, COLS, "GPU scale+softmax separate");
    float sep_ms = benchmark_ms(launch_scale_then_softmax, 10, 100);

    std::cout << "\n[Scale + Softmax Separate]\n";
    std::cout << "Correctness: " << (ok_sep ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << sep_ms << " ms\n";

    // fused
    launch_fused_scale_softmax();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok_fused = check_close(h_ref, h_out);
    print_row_sum_stats(h_out, ROWS, COLS, "GPU fused scale+softmax");
    float fused_ms = benchmark_ms(launch_fused_scale_softmax, 10, 100);

    std::cout << "\n[Fused Scale + Softmax]\n";
    std::cout << "Correctness: " << (ok_fused ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << fused_ms << " ms\n";

    std::cout << "\n===== Summary =====\n";
    std::cout << "Safe Softmax          : " << safe_ms   << " ms\n";
    std::cout << "Online Softmax        : " << online_ms << " ms\n";
    std::cout << "Scale + Softmax split : " << sep_ms    << " ms\n";
    std::cout << "Scale + Softmax fused : " << fused_ms  << " ms\n";
    std::cout << "Fusion speedup        : " << (sep_ms / fused_ms) << "x\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_tmp));
    return 0;
}

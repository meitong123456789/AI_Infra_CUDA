#include "common.cuh"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

constexpr int N = 256;   // sequence length
constexpr int D = 64;    // head dim

float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
float *d_S = nullptr, *d_P = nullptr, *d_O = nullptr;

//
// CPU reference
//
void cpu_attention(const std::vector<float>& Q,
                   const std::vector<float>& K,
                   const std::vector<float>& V,
                   std::vector<float>& O,
                   int N, int D) {
    std::vector<float> S(N * N);
    float scale = 1.0f / std::sqrt((float)D);

    // S = QK^T
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) {
                s += Q[i * D + d] * K[j * D + d];
            }
            S[i * N + j] = s * scale;
        }
    }

    // row-wise softmax
    for (int i = 0; i < N; ++i) {
        float m = -1e20f;
        for (int j = 0; j < N; ++j) m = std::max(m, S[i * N + j]);

        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            S[i * N + j] = std::exp(S[i * N + j] - m);
            sum += S[i * N + j];
        }
        for (int j = 0; j < N; ++j) {
            S[i * N + j] /= sum;
        }
    }

    // O = P V
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            float out = 0.0f;
            for (int j = 0; j < N; ++j) {
                out += S[i * N + j] * V[j * D + d];
            }
            O[i * D + d] = out;
        }
    }
}

//
// Kernel 1: compute S = QK^T / sqrt(D)
//
__global__ void qk_kernel(const float* Q, const float* K, float* S, int N, int D, float scale) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            sum += Q[row * D + d] * K[col * D + d];
        }
        S[row * N + col] = sum * scale;
    }
}

//
// Kernel 2: row-wise safe softmax
// one block per row
//
__global__ void softmax_rows_kernel(const float* S, float* P, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float smax;
    __shared__ float ssum;

    // max
    float local_max = -1e20f;
    for (int j = tid; j < N; j += blockDim.x) {
        local_max = fmaxf(local_max, S[row * N + j]);
    }

    __shared__ float buf_max[256];
    buf_max[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf_max[tid] = fmaxf(buf_max[tid], buf_max[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) smax = buf_max[0];
    __syncthreads();

    // exp + sum
    float local_sum = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        float e = expf(S[row * N + j] - smax);
        P[row * N + j] = e;
        local_sum += e;
    }

    __shared__ float buf_sum[256];
    buf_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf_sum[tid] += buf_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) ssum = buf_sum[0];
    __syncthreads();

    // normalize
    for (int j = tid; j < N; j += blockDim.x) {
        P[row * N + j] /= ssum;
    }
}

//
// Kernel 3: O = P V
//
__global__ void pv_kernel(const float* P, const float* V, float* O, int N, int D) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < D) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            sum += P[row * N + j] * V[j * D + col];
        }
        O[row * D + col] = sum;
    }
}

void launch_naive_attention() {
    float scale = 1.0f / std::sqrt((float)D);

    dim3 block1(16, 16);
    dim3 grid1((N + 15) / 16, (N + 15) / 16);
    qk_kernel<<<grid1, block1>>>(d_Q, d_K, d_S, N, D, scale);

    softmax_rows_kernel<<<N, 256>>>(d_S, d_P, N);

    dim3 block2(16, 16);
    dim3 grid2((D + 15) / 16, (N + 15) / 16);
    pv_kernel<<<grid2, block2>>>(d_P, d_V, d_O, N, D);

    CHECK_CUDA(cudaGetLastError());
}

bool check_close(const std::vector<float>& a,
                 const std::vector<float>& b,
                 float atol = 1e-3f,
                 float rtol = 1e-3f) {
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float tol = atol + rtol * std::fabs(a[i]);
        if (diff > tol) {
            std::cout << "Mismatch at " << i
                      << ", a=" << a[i]
                      << ", b=" << b[i]
                      << ", diff=" << diff << "\n";
            return false;
        }
    }
    return true;
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::vector<float> h_Q(N * D), h_K(N * D), h_V(N * D), h_O_ref(N * D), h_O(N * D);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : h_Q) x = dist(rng);
    for (auto& x : h_K) x = dist(rng);
    for (auto& x : h_V) x = dist(rng);

    auto cpu_begin = std::chrono::high_resolution_clock::now();
    cpu_attention(h_Q, h_K, h_V, h_O_ref, N, D);
    auto cpu_end = std::chrono::high_resolution_clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count();

    CHECK_CUDA(cudaMalloc(&d_Q, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_K, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S, N * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_P, N * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_O, N * D * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));

    launch_naive_attention();
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_O.data(), d_O, N * D * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = check_close(h_O_ref, h_O);
    float gpu_ms = benchmark_ms(launch_naive_attention, 5, 20);

    std::cout << "===== Naive Attention =====\n";
    std::cout << "N=" << N << ", D=" << D << "\n";
    std::cout << "CPU time: " << cpu_ms << " ms\n";
    std::cout << "GPU time: " << gpu_ms << " ms\n";
    std::cout << "Correctness: " << (ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Materialized score matrix size: "
              << (N * N * sizeof(float)) / 1024.0 / 1024.0 << " MB\n";

    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_S));
    CHECK_CUDA(cudaFree(d_P));
    CHECK_CUDA(cudaFree(d_O));
    return 0;
}

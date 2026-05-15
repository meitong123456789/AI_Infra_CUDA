#include "common.cuh"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>

constexpr int N = 256;
constexpr int D = 64;
constexpr int TILE_N = 32;   // key/value tile size

float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;

void cpu_attention(const std::vector<float>& Q,
                   const std::vector<float>& K,
                   const std::vector<float>& V,
                   std::vector<float>& O,
                   int N, int D) {
    std::vector<float> S(N * N);
    float scale = 1.0f / std::sqrt((float)D);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) {
                s += Q[i * D + d] * K[j * D + d];
            }
            S[i * N + j] = s * scale;
        }
    }

    for (int i = 0; i < N; ++i) {
        float m = -1e20f;
        for (int j = 0; j < N; ++j) m = std::max(m, S[i * N + j]);

        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            S[i * N + j] = std::exp(S[i * N + j] - m);
            sum += S[i * N + j];
        }

        for (int d = 0; d < D; ++d) {
            float out = 0.0f;
            for (int j = 0; j < N; ++j) {
                out += (S[i * N + j] / sum) * V[j * D + d];
            }
            O[i * D + d] = out;
        }
    }
}

//
// 一个 block 处理一个 query row
// 一个 thread 处理一个 d 维度输出分量（为了教学简化，D<=blockDim.x）
// 在线维护 m, l, o
//
__global__ void flash_attention_toy_kernel(const float* Q,
                                           const float* K,
                                           const float* V,
                                           float* O,
                                           int N, int D,
                                           float scale) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= N || tid >= D) return;

    // 当前 query 元素 q[tid]
    // float q_elem = Q[row * D + tid];

    // 每个线程维护输出向量的一个维度分量
    float out_acc = 0.0f;

    __shared__ float s_scores[TILE_N];
    __shared__ float s_m_old, s_m_new, s_l_old, s_l_new;

    // running stats
    float m = -1e20f;
    float l = 0.0f;

    for (int tile_start = 0; tile_start < N; tile_start += TILE_N) {
        int tile_size = min(TILE_N, N - tile_start);

        // 由前 TILE_N 个线程先计算这一 tile 的 score
        if (tid < tile_size) {
            float score = 0.0f;
            for (int d = 0; d < D; ++d) {
                score += Q[row * D + d] * K[(tile_start + tid) * D + d];
            }
            s_scores[tid] = score * scale;
        }
        __syncthreads();

        // block 内求 tile max（教学版，简化为 thread 0 串行做）
        if (tid == 0) {
            float tile_m = -1e20f;
            for (int j = 0; j < tile_size; ++j) tile_m = fmaxf(tile_m, s_scores[j]);

            s_m_old = m;
            s_l_old = l;
            s_m_new = fmaxf(m, tile_m);

            float tile_l = 0.0f;
            for (int j = 0; j < tile_size; ++j) {
                tile_l += expf(s_scores[j] - s_m_new);
            }

            s_l_new = l * expf(m - s_m_new) + tile_l;
        }
        __syncthreads();

        float m_new = s_m_new;
        float l_new = s_l_new;
        float m_old = s_m_old;
        float l_old = s_l_old;

        // 先把旧输出重标定到新归一化系下
        float old_scale = (l_new == 0.0f) ? 0.0f : (l_old * expf(m_old - m_new) / l_new);
        out_acc *= old_scale;

        // 再累加当前 tile 对 output 的贡献
        float contrib = 0.0f;
        for (int j = 0; j < tile_size; ++j) {
            float p = expf(s_scores[j] - m_new) / l_new;
            contrib += p * V[(tile_start + j) * D + tid];
        }
        out_acc += contrib;

        m = m_new;
        l = l_new;
        __syncthreads();
    }

    O[row * D + tid] = out_acc;
}

void launch_flash_toy() {
    float scale = 1.0f / std::sqrt((float)D);
    flash_attention_toy_kernel<<<N, 128>>>(d_Q, d_K, d_V, d_O, N, D, scale);
    CHECK_CUDA(cudaGetLastError());
}

bool check_close(const std::vector<float>& a,
                 const std::vector<float>& b,
                 float atol = 1e-2f,
                 float rtol = 1e-2f) {
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float tol = atol + rtol * std::fabs(a[i]);
        if (diff > tol) {
            std::cout << "Mismatch at " << i
                      << ", ref=" << a[i]
                      << ", out=" << b[i]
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
    CHECK_CUDA(cudaMalloc(&d_O, N * D * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));

    launch_flash_toy();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_O.data(), d_O, N * D * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = check_close(h_O_ref, h_O);
    float gpu_ms = benchmark_ms(launch_flash_toy, 5, 20);

    std::cout << "===== FlashAttention Toy =====\n";
    std::cout << "N=" << N << ", D=" << D << ", TILE_N=" << TILE_N << "\n";
    std::cout << "CPU ref time: " << cpu_ms << " ms\n";
    std::cout << "GPU toy flash time: " << gpu_ms << " ms\n";
    std::cout << "Correctness: " << (ok ? "PASS" : "FAIL") << "\n";
    std::cout << "No materialized N x N score matrix.\n";

    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_O));
    return 0;
}

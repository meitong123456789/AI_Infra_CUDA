#include "common.cuh"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>

constexpr int M = 1024;
constexpr int N = 1024;
constexpr int K = 1024;

constexpr int BLOCK = 16;
constexpr int TILE = 16;

float *d_A = nullptr;
float *d_B = nullptr;
float *d_C = nullptr;

cublasHandle_t g_cublas = nullptr;

//
// ---------------- CPU Reference ----------------
// row-major CPU GEMM
//
void cpu_gemm(const std::vector<float>& A,
              const std::vector<float>& B,
              std::vector<float>& C,
              int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

//
// ---------------- V1: Naive CUDA GEMM ----------------
// 一个线程计算一个 C[row, col]
//
__global__ void gemm_naive_kernel(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int kk = 0; kk < K; ++kk) {
            sum += A[row * K + kk] * B[kk * N + col];
        }
        C[row * N + col] = sum;
    }
}

//
// ---------------- V2: Shared Memory Tiled GEMM ----------------
// block 负责 C 的一个 TILE x TILE 子块
// A tile 和 B tile 载入 shared memory
//
__global__ void gemm_tiled_kernel(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    // 沿 K 维分块
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int tiled_col_A = t * TILE + threadIdx.x;
        int tiled_row_B = t * TILE + threadIdx.y;

        // 加载 A tile
        if (row < M && tiled_col_A < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + tiled_col_A];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 加载 B tile
        if (tiled_row_B < K && col < N) {
            Bs[threadIdx.y][threadIdx.x] = B[tiled_row_B * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // 用 tile 做局部乘加
        for (int kk = 0; kk < TILE; ++kk) {
            sum += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

//
// ---------------- Launch Wrappers ----------------
//
void launch_naive() {
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);
    gemm_naive_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaGetLastError());
}

void launch_tiled() {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaGetLastError());
}

void launch_cublas() {
    // cuBLAS 默认按 column-major 解释矩阵
    // 我们这里的 A/B/C 是 row-major
    // 利用恒等关系：
    //   C_row = A_row * B_row
    // 等价于：
    //   C_col^T = B_col * A_col
    //
    // 所以这里调用:
    //   C_col = B_col * A_col
    // 通过交换 A/B 实现 row-major GEMM
    const float alpha = 1.0f;
    const float beta = 0.0f;

    CHECK_CUBLAS(cublasSgemm(
        g_cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,          // 注意顺序：列主序下 C 是 N x M
        &alpha,
        d_B, N,           // B_col
        d_A, K,           // A_col
        &beta,
        d_C, N            // C_col
    ));
}

//
// ---------------- Correctness ----------------
//
bool check_close(const std::vector<float>& ref,
                 const std::vector<float>& out,
                 float atol = 1e-2f,
                 float rtol = 1e-2f) {
    for (size_t i = 0; i < ref.size(); ++i) {
        float diff = std::fabs(ref[i] - out[i]);
        float tol = atol + rtol * std::fabs(ref[i]);
        if (diff > tol) {
            std::cout << "Mismatch at " << i
                      << ", ref = " << ref[i]
                      << ", out = " << out[i]
                      << ", diff = " << diff
                      << ", tol = " << tol << "\n";
            return false;
        }
    }
    return true;
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUBLAS(cublasCreate(&g_cublas));

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C_ref(M * N);
    std::vector<float> h_C_out(M * N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : h_A) x = dist(rng);
    for (auto& x : h_B) x = dist(rng);

    size_t bytes_A = size_t(M) * K * sizeof(float);
    size_t bytes_B = size_t(K) * N * sizeof(float);
    size_t bytes_C = size_t(M) * N * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
    CHECK_CUDA(cudaMalloc(&d_B, bytes_B));
    CHECK_CUDA(cudaMalloc(&d_C, bytes_C));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    // CPU reference
    std::cout << "===== GEMM Benchmark =====\n";
    std::cout << "Shape: M=" << M << ", N=" << N << ", K=" << K << "\n";

    auto cpu_begin = std::chrono::high_resolution_clock::now();
    cpu_gemm(h_A, h_B, h_C_ref, M, N, K);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count();

    std::cout << "CPU GEMM time: " << cpu_ms << " ms\n";

    // ---------------- Naive ----------------
    launch_naive();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_out.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    bool ok_naive = check_close(h_C_ref, h_C_out);

    float naive_ms = elapsed_ms(launch_naive, 5, 20);
    double naive_gflops = gemm_gflops(M, N, K, naive_ms);

    std::cout << "\n[Naive CUDA GEMM]\n";
    std::cout << "Correctness: " << (ok_naive ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << naive_ms << " ms\n";
    std::cout << "GFLOPS: " << naive_gflops << "\n";

    // ---------------- Tiled ----------------
    launch_tiled();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_out.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    bool ok_tiled = check_close(h_C_ref, h_C_out);

    float tiled_ms = elapsed_ms(launch_tiled, 5, 20);
    double tiled_gflops = gemm_gflops(M, N, K, tiled_ms);

    std::cout << "\n[Shared Memory Tiled GEMM]\n";
    std::cout << "Correctness: " << (ok_tiled ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << tiled_ms << " ms\n";
    std::cout << "GFLOPS: " << tiled_gflops << "\n";

    // ---------------- cuBLAS ----------------
    launch_cublas();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_out.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    bool ok_cublas = check_close(h_C_ref, h_C_out);

    float cublas_ms = elapsed_ms(launch_cublas, 5, 20);
    double cublas_gflops = gemm_gflops(M, N, K, cublas_ms);

    std::cout << "\n[cuBLAS SGEMM]\n";
    std::cout << "Correctness: " << (ok_cublas ? "PASS" : "FAIL") << "\n";
    std::cout << "Time: " << cublas_ms << " ms\n";
    std::cout << "GFLOPS: " << cublas_gflops << "\n";

    std::cout << "\n===== Relative Performance =====\n";
    std::cout << "Tiled / Naive speedup     : " << (naive_ms / tiled_ms) << "x\n";
    std::cout << "Tiled vs cuBLAS ratio     : " << (cublas_ms / tiled_ms) << "x (time ratio)\n";
    std::cout << "Tiled GFLOPS / cuBLAS     : " << (tiled_gflops / cublas_gflops) * 100.0 << "%\n";

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUBLAS(cublasDestroy(g_cublas));

    return 0;
}

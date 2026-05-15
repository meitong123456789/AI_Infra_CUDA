// 包含CUDA错误检查、计时benchmark工具
#include "common.cuh"
#include <iostream>

// ===================== 宏定义 =====================
// 共享内存分块大小（32x32），对应GPU warp大小
constexpr int TILE_DIM = 32;

// 每个Block的线程行数：32x8=256线程（最优配置）
constexpr int BLOCK_ROWS = 8;

// 矩阵宽、高：4096x4096
constexpr int NX = 4096;
constexpr int NY = 4096;

// GPU全局内存指针
float *d_in = nullptr;
float *d_out = nullptr;

// =====================
// 核函数1：无填充矩阵转置
// 问题：会产生严重的 shared memory bank conflict
// =====================
__global__ void transpose_no_padding(const float* in, float* out, int nx, int ny) {
    // 共享内存：32x32，无填充
    // 读取时按行，写入时按列 → 产生bank conflict
    __shared__ float tile[TILE_DIM][TILE_DIM];

    // 计算当前线程处理的原矩阵坐标 (x, y)
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 循环加载 TILE_DIM 行（每次加载8行）
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < nx && (y + j) < ny) {
            // 按行读取全局内存 → 合并访问
            // 写入共享内存：行优先，无冲突
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * nx + x];
        }
    }

    // 等待所有线程把数据加载到共享内存
    __syncthreads();

    // 计算转置后的坐标（x/y交换，实现转置）
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // 从共享内存 按列读取 → 产生 bank conflict
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < ny && (y + j) < nx) {
            // 读取共享内存时是 列访问 → 多线程访问同一bank
            out[(y + j) * ny + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// =====================
// 核函数2：带填充矩阵转置
// 优化：共享内存多1列 → [32][32+1]
// 彻底消除 bank conflict
// =====================
__global__ void transpose_padding(const float* in, float* out, int nx, int ny) {
    // ✅ 关键优化：多1列填充
    // __shared__ float tile[32][32+1];
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 加载全局内存 -> 共享内存（行优先）
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < nx && (y + j) < ny) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * nx + x];
        }
    }

    __syncthreads();

    // 转置坐标
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // ✅ 因为共享内存多了1列填充
    // 按列读取时，地址自动错位 → 无bank conflict
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < ny && (y + j) < nx) {
            out[(y + j) * ny + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// =====================
// 包装函数：启动无填充核函数
// =====================
void launch_no_pad(int) {
    dim3 block(TILE_DIM, BLOCK_ROWS);  // 32x8=256线程
    dim3 grid((NX + TILE_DIM - 1) / TILE_DIM, (NY + TILE_DIM - 1) / TILE_DIM);
    transpose_no_padding<<<grid, block>>>(d_in, d_out, NX, NY);
}

// =====================
// 包装函数：启动带填充核函数
// =====================
void launch_pad(int) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((NX + TILE_DIM - 1) / TILE_DIM, (NY + TILE_DIM - 1) / TILE_DIM);
    transpose_padding<<<grid, block>>>(d_in, d_out, NX, NY);
}

// =====================
// 主函数：初始化、测试、输出结果
// =====================
int main() {
    CHECK_CUDA(cudaSetDevice(0));

    // 申请矩阵内存
    size_t bytes = size_t(NX) * NY * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_in, bytes));
    CHECK_CUDA(cudaMalloc(&d_out, bytes));

    // 初始化CPU数据并拷贝到GPU
    std::vector<float> h_in(size_t(NX) * NY, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    // 测试两个核函数的速度
    float t1 = benchmark_kernel(launch_no_pad, 50, 10, 0);
    float t2 = benchmark_kernel(launch_pad, 50, 10, 0);

    // 输出结果
    std::cout << "=== Shared Memory Bank Conflict Experiment ===\n";
    std::cout << "Transpose without padding : " << t1 << " ms\n";
    std::cout << "Transpose with padding    : " << t2 << " ms\n";

    // 释放显存
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));

    return 0;
}
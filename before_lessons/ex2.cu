#include <stdio.h>
#include <cuda_runtime.h>

// GPU 核函数
__global__ void hello_from_gpu()
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    // ✅ GPU 里只能用 printf！！！
    printf("[GPU] Block: %d, Thread: %d, Global ID: %d\n", bid, tid, id);
}

int main(void)
{
    // 启动 GPU 任务
    hello_from_gpu<<<2, 4>>>();

    // 必须等 GPU 执行完才能打印
    cudaDeviceSynchronize();

    printf("------------------------\n");
    printf("CPU: 程序运行结束\n");

    return 0;
}
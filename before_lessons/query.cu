#include "./tools/common.h"
#include <stdio.h>

int main(void)
{
    int device_id = 0;
    ErrorCheck(cudaSetDevice(device_id), __FILE__, __LINE__);

    cudaDeviceProp prop;
    ErrorCheck(cudaGetDeviceProperties(&prop, device_id), __FILE__, __LINE__);

    printf("=======================================================\n");
    printf("               GPU 设备详细信息查询                     \n");
    printf("=======================================================\n\n");

    printf("Device id:                                  %d\n", device_id);
    printf("Device name:                                %s\n", prop.name);
    printf("Compute capability:                         %d.%d\n", prop.major, prop.minor);
    printf("Amount of global memory:                    %.2f GB\n", prop.totalGlobalMem / (1024.0 * 1024 * 1024));
    printf("Amount of constant memory:                  %.2f KB\n", prop.totalConstMem / 1024.0);
    printf("Maximum grid size:                          %d × %d × %d\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("Maximum block size:                         %d × %d × %d\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("Number of SMs:                              %d\n", prop.multiProcessorCount);
    printf("Max threads per SM:                         %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max threads per block:                      %d\n", prop.maxThreadsPerBlock);
    printf("Warp size:                                  %d\n", prop.warpSize);
    printf("Max shared memory per block:                %.2f KB\n", prop.sharedMemPerBlock / 1024.0);
    printf("Max shared memory per SM:                   %.2f KB\n", prop.sharedMemPerMultiprocessor / 1024.0);
    printf("Registers per block:                        %d\n", prop.regsPerBlock);
    printf("Registers per SM:                           %d\n", prop.regsPerMultiprocessor);
    printf("Clock rate:                                 %.2f GHz\n", prop.clockRate * 1e-6f);
    printf("Memory clock rate:                          %.2f GHz\n", prop.memoryClockRate * 1e-6f);
    printf("Memory bus width:                           %d bit\n", prop.memoryBusWidth);
    printf("L2 cache size:                              %.2f MB\n", prop.l2CacheSize / (1024.0*1024.0));
    printf("Max texture 1D size:                        %d\n", prop.maxTexture1D);
    printf("Compute mode:                               %d\n", prop.computeMode);
    printf("Concurrent kernels:                         %s\n", prop.concurrentKernels ? "支持" : "不支持");
    printf("Unified addressing (UVA):                   %s\n", prop.unifiedAddressing ? "支持" : "不支持");
    printf("Managed memory:                             %s\n", prop.managedMemory ? "支持" : "不支持");
    printf("Multi-GPU support:                          %s\n", prop.isMultiGpuBoard ? "是" : "否");

    printf("\n=======================================================\n");
    return 0;
}
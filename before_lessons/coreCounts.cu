#include "./tools/common.h"
#include <stdio.h>

// 函数：根据显卡架构 + SM数量，计算总CUDA核心数
int get_cuda_core_count(const cudaDeviceProp *prop) {
    int major = prop->major;
    int minor = prop->minor;
    int sm_count = prop->multiProcessorCount;

    // 不同架构，每个SM里的CUDA核心数不同
    if (major == 8 && minor == 9) {
        // RTX 4090 = Ada Lovelace (sm_89)
        return sm_count * 128;
    } else if (major == 8 && minor == 6) {
        // RTX 3090 = Ampere (sm_86)
        return sm_count * 128;
    } else if (major == 7 && minor == 5) {
        // Turing (RTX 20xx)
        return sm_count * 64;
    } else if (major == 7 && minor == 0) {
        // Volta
        return sm_count * 64;
    } else if (major == 6) {
        // Pascal
        return sm_count * 128;
    } else {
        return -1;
    }
}

int main() {
    int device_id = 0;
    ErrorCheck(cudaSetDevice(device_id), __FILE__, __LINE__);

    cudaDeviceProp prop;
    ErrorCheck(cudaGetDeviceProperties(&prop, device_id), __FILE__, __LINE__);

    int total_cores = get_cuda_core_count(&prop);

    printf("===========================================\n");
    printf("          GPU CUDA 核心数计算工具           \n");
    printf("===========================================\n\n");

    printf("GPU 名称:           %s\n", prop.name);
    printf("计算架构:           %d.%d\n", prop.major, prop.minor);
    printf("SM 数量:            %d\n", prop.multiProcessorCount);
    printf("总 CUDA 核心数:     %d\n", total_cores);

    printf("\n===========================================\n");

    return 0;
}
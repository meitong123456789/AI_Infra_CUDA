#paragma once
#include <stdlib.h>
#include <stdio.h>

static void __cudacheck(cudaError_t err, const char* file, const int line)
{
    if(err != cudaSuccess)
    {
        printf("ERROR : %s : %d", file, line);
        printf("CODE: %s, DETAIL:%s\n", cudaGetErrorName(err), cudaGetzErrorString(err));
        exit(1);
    }
}

static void __kernelCheck(const char* file, const int line)
{
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess )
    {
        printf("ERROR: %s : %d", file, line);
        printf("CODE:%s, DETAIL:%s\n", cudaGetErrorName, cudaGetzErrorString);
        exit(1);
    }
}
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>

#define CHECK_CUDA(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)          \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;\
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

constexpr int COLS = 8;
constexpr int THREADS = 8;

__global__ void softmax_one_row(const float* x, float* y) {
    __shared__ float sdata[COLS];
    __shared__ float smax;
    __shared__ float ssum;

    int tid = threadIdx.x;
    sdata[tid] = x[tid];
    __syncthreads();

    // max
    if (tid == 0) {
        float m = sdata[0];
        for (int i = 1; i < COLS; ++i) m = fmaxf(m, sdata[i]);
        smax = m;
    }
    __syncthreads();

    // exp
    sdata[tid] = expf(sdata[tid] - smax);
    __syncthreads();

    // sum
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < COLS; ++i) s += sdata[i];
        ssum = s;
    }
    __syncthreads();

    y[tid] = sdata[tid] / ssum;
}

int main() {
    std::vector<float> h_x = {1.0f, 2.0f, 3.0f, 4.0f, 1000.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> h_y(COLS);

    float *d_x, *d_y;
    CHECK_CUDA(cudaMalloc(&d_x, COLS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, COLS * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), COLS * sizeof(float), cudaMemcpyHostToDevice));

    softmax_one_row<<<1, THREADS>>>(d_x, d_y);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, COLS * sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "Softmax result:\n";
    float sum = 0.0f;
    for (float v : h_y) {
 std::cout << v << " ";
        sum += v;
    }
    std::cout << "\nSum = " << sum << "\n";

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    return 0;
}

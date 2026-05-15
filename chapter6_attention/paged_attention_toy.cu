#include "common.cuh"
#include <iostream>
#include <vector>

constexpr int SEQ_LEN = 10;
constexpr int PAGE_SIZE = 4;
constexpr int D = 8;

// 假设物理上有若干 page，每个 page 存 PAGE_SIZE 个 token 的 KV
// 逻辑序列通过 page_table 映射到物理 page id

__global__ void paged_gather_kernel(const float* k_cache,
                                    const int* page_table,
                                    float* gathered,
                                    int seq_len,
                                    int page_size,
                                    int d) {
    int token_idx = blockIdx.x;
    int dim = threadIdx.x;

    if (token_idx < seq_len && dim < d) {
        int logical_page = token_idx / page_size;
        int offset_in_page = token_idx % page_size;

        int physical_page = page_table[logical_page];

        int physical_index = (physical_page * page_size + offset_in_page) * d + dim;
        int out_index = token_idx * d + dim;

        gathered[out_index] = k_cache[physical_index];
    }
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    // 逻辑上 seq_len=10，需要 ceil(10/4)=3 个逻辑 page
    // 假设逻辑 page -> 物理 page 映射如下:
    // logical 0 -> physical 2
    // logical 1 -> physical 0
    // logical 2 -> physical 3
    std::vector<int> h_page_table = {2, 0, 3};

    // 物理 cache 假设有 4 个 page
    // 每个 page 4 个 token
    // 每个 token 8 维
    int num_physical_pages = 4;
    std::vector<float> h_k_cache(num_physical_pages * PAGE_SIZE * D);

    // 填充成可读值：page_id * 1000 + token_offset * 100 + dim
    for (int p = 0; p < num_physical_pages; ++p) {
        for (int t = 0; t < PAGE_SIZE; ++t) {
            for (int d = 0; d < D; ++d) {
                int idx = (p * PAGE_SIZE + t) * D + d;
                h_k_cache[idx] = p * 1000 + t * 100 + d;
            }
        }
    }

    float *d_k_cache, *d_gathered;
    int *d_page_table;

    CHECK_CUDA(cudaMalloc(&d_k_cache, h_k_cache.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_table, h_page_table.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_gathered, SEQ_LEN * D * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_k_cache, h_k_cache.data(),
                          h_k_cache.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_page_table, h_page_table.data(),
                          h_page_table.size() * sizeof(int), cudaMemcpyHostToDevice));

    paged_gather_kernel<<<SEQ_LEN, D>>>(d_k_cache, d_page_table, d_gathered,
                                        SEQ_LEN, PAGE_SIZE, D);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_gathered(SEQ_LEN * D);
    CHECK_CUDA(cudaMemcpy(h_gathered.data(), d_gathered,
                          SEQ_LEN * D * sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "===== PagedAttention Toy Mapping =====\n";
    std::cout << "Page table: ";
    for (auto x : h_page_table) std::cout << x << " ";
    std::cout << "\n\n";

    for (int token = 0; token < SEQ_LEN; ++token) {
        std::cout << "token " << token << ": ";
        for (int d = 0; d < D; ++d) {
            std::cout << h_gathered[token * D + d] << " ";
        }
        std::cout << "\n";
    }

    CHECK_CUDA(cudaFree(d_k_cache));
    CHECK_CUDA(cudaFree(d_page_table));
    CHECK_CUDA(cudaFree(d_gathered));
    return 0;
}

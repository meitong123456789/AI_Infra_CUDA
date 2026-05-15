import torch
import triton
import triton.language as tl
from utils import benchmark, check_close

@triton.jit
def row_sum_kernel(x_ptr, out_ptr, M, N,
                   stride_xm, stride_xn,
                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x_ptrs = x_ptr + row * stride_xm + offs_n * stride_xn
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + row, s)

def triton_row_sum(x):
    M, N = x.shape
    out = torch.empty((M,), device=x.device, dtype=x.dtype)
    grid = (M,)
    row_sum_kernel[grid](x, out, M, N, x.stride(0), x.stride(1), BLOCK_N=1024)
    return out

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 1024, device="cuda", dtype=torch.float32)

    ref = x.sum(dim=1)
    out = triton_row_sum(x)

    check_close(ref, out, name="row_sum")
    benchmark(lambda: x.sum(dim=1), label="torch row sum")
    benchmark(lambda: triton_row_sum(x), label="triton row sum")

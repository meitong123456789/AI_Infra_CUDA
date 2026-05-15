import torch
import triton
import triton.language as tl
from utils import benchmark, check_close

@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    stride_in_row, stride_in_col,
    stride_out_row, stride_out_col,
    n_cols,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    input_ptrs = input_ptr + row_idx * stride_in_row + col_offsets * stride_in_col
    mask = col_offsets < n_cols

    row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    output_ptrs = output_ptr + row_idx * stride_out_row + col_offsets * stride_out_col
    tl.store(output_ptrs, softmax_output, mask=mask)

def triton_softmax(x):
    assert x.is_cuda
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)

    # 为了简化教学，这里要求 n_cols <= BLOCK_SIZE
    BLOCK_SIZE = 1
    while BLOCK_SIZE < n_cols:
        BLOCK_SIZE *= 2

    grid = (n_rows,)
    softmax_kernel[grid](
        x, out,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE
    )
    return out

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 1024, device="cuda", dtype=torch.float32)

    ref = torch.softmax(x, dim=1)
    out = triton_softmax(x)

    check_close(ref, out, atol=1e-4, rtol=1e-4, name="fused_softmax")

    benchmark(lambda: torch.softmax(x, dim=1), label="torch softmax")
    benchmark(lambda: triton_softmax(x), label="triton fused softmax")

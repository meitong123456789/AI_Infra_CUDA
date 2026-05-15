import torch
import triton
import triton.language as tl
from utils import benchmark, check_close

@triton.jit
def scale_softmax_kernel(
    input_ptr, output_ptr,
    stride_in_row, stride_in_col,
    stride_out_row, stride_out_col,
    n_cols, scale,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    in_ptrs = input_ptr + row_idx * stride_in_row + col_offsets * stride_in_col
    row = tl.load(in_ptrs, mask=mask, other=-float("inf"))

    row = row * scale
    row = row - tl.max(row, axis=0)
    num = tl.exp(row)
    den = tl.sum(num, axis=0)
    out = num / den

    out_ptrs = output_ptr + row_idx * stride_out_row + col_offsets * stride_out_col
    tl.store(out_ptrs, out, mask=mask)

def triton_scale_softmax(x, scale):
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)

    BLOCK_SIZE = 1
    while BLOCK_SIZE < n_cols:
        BLOCK_SIZE *= 2

    grid = (n_rows,)
    scale_softmax_kernel[grid](
        x, out,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        n_cols, scale,
        BLOCK_SIZE=BLOCK_SIZE
    )
    return out

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 1024, device="cuda")
    scale = 1.0 / 8.0

    ref = torch.softmax(x * scale, dim=1)
    out = triton_scale_softmax(x, scale)

    check_close(ref, out, name="scale_softmax")
    benchmark(lambda: torch.softmax(x * scale, dim=1), label="torch scale+softmax")
    benchmark(lambda: triton_scale_softmax(x, scale), label="triton fused scale+softmax")

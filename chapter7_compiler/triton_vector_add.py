import torch
import triton
import triton.language as tl
from utils import benchmark, check_close

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)

def triton_vector_add(x, y):
    out = torch.empty_like(x)
    n = x.numel()

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out

def torch_vector_add(x, y):
    return x + y

if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    n = 1 << 24
    x = torch.randn(n, device=device, dtype=torch.float32)
    y = torch.randn(n, device=device, dtype=torch.float32)

    out_torch = torch_vector_add(x, y)
    out_triton = triton_vector_add(x, y)

    check_close(out_torch, out_triton, name="vector_add")

    benchmark(lambda: torch_vector_add(x, y), label="torch add")
    benchmark(lambda: triton_vector_add(x, y), label="triton add")

import torch
from utils import benchmark, check_close

def eager_fn(x, y):
    return torch.relu(x + y) * 2.0

compiled_fn = torch.compile(eager_fn)

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1 << 24, device="cuda")
    y = torch.randn(1 << 24, device="cuda")

    ref = eager_fn(x, y)
    out = compiled_fn(x, y)

    check_close(ref, out, name="torch.compile basic")

    benchmark(lambda: eager_fn(x, y), label="eager")
    benchmark(lambda: compiled_fn(x, y), label="compiled")

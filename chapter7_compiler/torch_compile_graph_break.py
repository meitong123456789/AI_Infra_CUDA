import torch
from utils import benchmark, check_close

def fn_with_break(x):
    y = x + 1
    # Python-side data-dependent control flow
    if y.mean().item() > 0:
        y = y * 2
    else:
        y = y - 2
    return torch.relu(y)

def fn_no_break(x):
    y = x + 1
    cond = (y.mean() > 0)
    y = torch.where(cond, y * 2, y - 2)
    return torch.relu(y)

compiled_break = torch.compile(fn_with_break)
compiled_no_break = torch.compile(fn_no_break)

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1 << 20, device="cuda")

    ref1 = fn_with_break(x)
    out1 = compiled_break(x)
    check_close(ref1, out1, name="with_break")

    ref2 = fn_no_break(x)
    out2 = compiled_no_break(x)
    check_close(ref2, out2, name="no_break")

    print("\n--- Benchmark ---")
    benchmark(lambda: fn_with_break(x), label="eager with_break")
    benchmark(lambda: compiled_break(x), label="compiled with_break")

    benchmark(lambda: fn_no_break(x), label="eager no_break")
    benchmark(lambda: compiled_no_break(x), label="compiled no_break")

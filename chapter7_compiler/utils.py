import time
import torch

def benchmark(fn, warmup=20, repeat=100, label=""):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    t1 = time.time()

    ms = (t1 - t0) * 1000 / repeat
    if label:
        print(f"{label}: {ms:.3f} ms")
    return ms


def check_close(a, b, atol=1e-4, rtol=1e-4, name=""):
    ok = torch.allclose(a, b, atol=atol, rtol=rtol)
    print(f"{name} correctness:", "PASS" if ok else "FAIL")
    if not ok:
        diff = (a - b).abs().max().item()
        print(f"max abs diff = {diff}")
    return ok

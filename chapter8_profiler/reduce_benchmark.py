import time
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

def benchmark_torch_sum(size=1 << 26, iters=20):
    x = torch.randn(size, device=device)

    # warmup
    for _ in range(5):
        y = x.sum()
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(iters):
        y = x.sum()
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()

    print(f"torch.sum: avg {(end - start) * 1000 / iters:.3f} ms, result={y.item():.6f}")

def benchmark_manual_two_stage(size=1 << 26, chunk_size=1024, iters=20):
    x = torch.randn(size, device=device)

    # warmup
    for _ in range(5):
        y = x.view(-1, chunk_size).sum(dim=1).sum()
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(iters):
        y = x.view(-1, chunk_size).sum(dim=1).sum()
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()

    print(f"manual two-stage sum: avg {(end - start) * 1000 / iters:.3f} ms, result={y.item():.6f}")

def benchmark_cpu(size=1 << 26, iters=5):
    x = torch.randn(size, device="cpu")

    start = time.time()
    for _ in range(iters):
        y = x.sum()
    end = time.time()

    print(f"cpu sum: avg {(end - start) * 1000 / iters:.3f} ms, result={y.item():.6f}")

if __name__ == "__main__":
    benchmark_cpu()
    benchmark_torch_sum()
    benchmark_manual_two_stage()

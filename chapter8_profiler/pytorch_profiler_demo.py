import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.profiler import profile, record_function, ProfilerActivity, tensorboard_trace_handler

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

class SimpleMLP(nn.Module):
    def __init__(self, in_dim=4096, hidden=4096, out_dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

def run_train_step(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    out = model(x)
    loss = ((out - y) ** 2).mean()
    loss.backward()
    optimizer.step()
    return loss

def main():
    batch_size = 64
    in_dim = 4096
    warmup_steps = 5
    active_steps = 10

    model = SimpleMLP(in_dim=in_dim).to(device)
    print(model)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    use_compile = True
    if use_compile and hasattr(torch, "compile"):
        print("Using torch.compile ...")
        model = torch.compile(model)

    x = torch.randn(batch_size, in_dim, device=device)
    y = torch.randn(batch_size, in_dim, device=device)

    logdir = "./tb_profiler_logs"

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1, warmup=2, active=active_steps, repeat=1),
        on_trace_ready=tensorboard_trace_handler(logdir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        for step in range(1 + 2 + active_steps):
            with record_function("train_iteration"):
                loss = run_train_step(model, optimizer, x, y)
            prof.step()
            if device == "cuda":
                torch.cuda.synchronize()
            print(f"step={step}, loss={loss.item():.6f}")

    print("\n=== Top operators by CUDA time ===")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))

    print(f"\nTensorBoard logs written to: {logdir}")
    print("Run: tensorboard --logdir=./tb_profiler_logs")

if __name__ == "__main__":
    main()

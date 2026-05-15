import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

class DummyDataset(Dataset):
    def __init__(self, n=1000, dim=2048):
        self.n = n
        self.dim = dim

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x = torch.randn(self.dim)
        y = torch.randn(self.dim)
        return x, y

class Model(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)

def main():
    dataset = DummyDataset()
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    model = Model().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    for step, (x, y) in enumerate(loader):
        if step >= 20:
            break

        torch.cuda.nvtx.range_push(f"iteration_{step}")

        torch.cuda.nvtx.range_push("h2d")
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("forward")
        out = model(x)
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("loss")
        loss = ((out - y) ** 2).mean()
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("backward")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_push("optimizer_step")
        optimizer.step()
        torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_pop()

        if device == "cuda":
            torch.cuda.synchronize()

        print(f"step={step}, loss={loss.item():.6f}")

if __name__ == "__main__":
    main()

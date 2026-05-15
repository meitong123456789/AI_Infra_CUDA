import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

class SlowDataset(Dataset):
    def __init__(self, n=2000, dim=2048, sleep_ms=8):
        self.n = n
        self.dim = dim
        self.sleep_ms = sleep_ms

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # 模拟数据预处理 / IO / decode 很慢
        time.sleep(self.sleep_ms / 1000.0)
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
    dataset = SlowDataset()
    loader = DataLoader(
        dataset,
        batch_size=64,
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

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = ((out - y) ** 2).mean()
        loss.backward()
        optimizer.step()

        if device == "cuda":
            torch.cuda.synchronize()

        print(f"step={step}, loss={loss.item():.6f}")

if __name__ == "__main__":
    main()

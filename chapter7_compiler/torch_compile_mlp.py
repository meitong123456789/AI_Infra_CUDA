import torch
import torch.nn as nn
from utils import benchmark

class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))

if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    model = MLP(2048).to(device).eval()
    compiled_model = torch.compile(model)

    x = torch.randn(64, 2048, device=device)

    with torch.no_grad():
        y1 = model(x)
        y2 = compiled_model(x)
        print("correct:", torch.allclose(y1, y2, atol=1e-3, rtol=1e-3))

        benchmark(lambda: model(x), label="eager MLP")
        benchmark(lambda: compiled_model(x), label="compiled MLP")

"""第 05 课。从三个亮度值到一次参数更新，CPU 即可。"""
import numpy as np
import torch
from torch import nn


def reference(row):
    values = []
    for i in range(len(row) - 1):
        delta = row[i + 1] - row[i]
        values.append(max(0.0, 0.25 * delta))
    return values


class Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("kernel", torch.tensor([[[[-1., 1.]]]]))
        self.w = nn.Parameter(torch.tensor(0.25))
        self.v = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        diff = nn.functional.conv2d(x, self.kernel)
        hidden = torch.relu(self.w * diff)
        return self.v * hidden


def main():
    row = [2, 4, 7]
    print("python", reference(row))
    a = np.array(row, dtype=np.float32)
    windows = np.stack([a[:-1], a[1:]], axis=1)
    weights = np.array([[-1, 0.5], [1, 0.5]], dtype=np.float32)
    print("numpy", windows @ weights)
    x = torch.from_numpy(a).reshape(1, 1, 1, 3)
    model = Edge()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad()
    s = model(x)
    print("shape", tuple(x.shape), "->", tuple(s.shape))
    target = torch.ones_like(s)
    assert s.shape == target.shape
    torch.testing.assert_close(s.flatten(), torch.tensor(reference(row)))
    loss = ((s - target) ** 2).mean()
    loss.backward()
    print("loss", loss.item(), "grad", model.w.grad.item(), model.v.grad.item())
    assert (loss.item(), model.w.grad.item(), model.v.grad.item()) == (0.15625, -1.75, -0.4375)
    assert (model.w.item(), model.v.item()) == (0.25, 1.0)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        new = model(x)
        print("weights", round(model.w.item(), 6), round(model.v.item(), 6))
        print("new", [round(n, 6) for n in new.flatten().tolist()])
        torch.testing.assert_close(new.flatten(), torch.tensor([0.8871875, 1.33078125]))
        assert ((new - target)**2).mean() < loss
        down = torch.tensor([[[[7., 4., 2.]]]])
        assert torch.count_nonzero(model(down)) == 0
        image = torch.arange(9.).reshape(1, 1, 3, 3)
        kernel = torch.arange(4.).reshape(1, 1, 2, 2)
        conv = nn.Conv2d(1, 1, 2, bias=False)
        conv.weight.copy_(kernel)
        out = conv(image)
        torch.testing.assert_close(out[0, 0], torch.tensor([[19., 25.], [37., 43.]]))
        print("conv", out[0, 0].tolist())

    pred = np.array([[10], [20], [30]])
    truth = np.array([9, 19, 29])
    wrong = pred - truth
    right = pred - truth[:, None]
    print("broadcast", wrong.shape, "vs", right.shape)
    assert wrong.shape == (3, 3) and (right == 1).all()
    print("checks passed")


if __name__ == "__main__":
    main()

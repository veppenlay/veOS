"""合成对照实验。Python 3.12, torch 2.8 CPU，无需下载数据。"""
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
rows, labels, groups = [], [], []
for g in range(24):
    gain = 0.6 + torch.rand(())
    for _ in range(4):
        t = torch.arange(256) / 256
        f = torch.where(t < .5, 12., 44.)
        a = gain * torch.sin(2 * torch.pi * (f*t + torch.rand(())))
        a += .45 * torch.randn(256)
        rows.extend([a, a.flip(0)])
        labels.extend([0, 1])
        groups.extend([g, g])

x, y, group = torch.stack(rows), torch.tensor(labels), torch.tensor(groups)
train, val = group < 16, group >= 16
assert not set(group[train].tolist()) & set(group[val].tolist())
# 使用双精度核对时间反转的幅值谱不变性，再将谱量化到小数点后四位。
mag = torch.fft.rfft(x.double()).abs()
print("max FFT gap", (mag[::2]-mag[1::2]).abs().max().item())
fft = mag.round(decimals=4).float()
assert torch.equal(fft[::2], fft[1::2])
z = torch.stft(x, n_fft=64, hop_length=16, window=torch.hann_window(64),
               center=False, return_complex=True)
spec = z.abs().square().log1p()
assert spec.shape == (192, 33, 13)
# 行号 3、11 对应 12 Hz、44 Hz。略过跨越中点的三帧。
bands = spec[:, [3, 11]]
early, late = bands[:, :, :5].mean(2), bands[:, :, -5:].mean(2)
four = torch.cat([early, late], 1)
print("first", four[0].tolist(), "label", y[0].item())


def evaluate(name, data, model, seed):
    # 仅训练部分估计全局均值和标准差。保留单条记录的幅度差异。
    a = data[train]
    data = (data - a.mean()) / a.std().clamp_min(1e-6)
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(40):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(data[train]), y[train])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(data[val]).argmax(1)
    cm = torch.bincount(2*y[val]+preds, minlength=4).reshape(2, 2)
    f1 = 2*cm.diag() / (cm.sum(0)+cm.sum(1)).clamp_min(1)
    print(seed, name, sum(p.numel() for p in model.parameters()),
          cm.tolist(), round(f1.mean().item(), 4))


for seed in (0, 1, 2):
    torch.manual_seed(seed)
    evaluate("FFT", fft, nn.Linear(129, 2), seed)
    evaluate("four", four, nn.Linear(4, 2), seed)
    # 在不同网格上都保留前后两个时间区域
    evaluate("wave", x[:, None], nn.Sequential(
        nn.Conv1d(1, 8, 17, padding=8), nn.ReLU(),
        nn.AdaptiveAvgPool1d(2), nn.Flatten(), nn.Linear(16, 2)), seed)
    conv = nn.Conv2d(1, 8, 3, padding=1)
    initial = {k: v.clone() for k, v in conv.state_dict().items()}
    evaluate("STFT", spec[:, None], nn.Sequential(conv, nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(32, 2)), seed)
    # 只换读出网格，保持卷积初值一致，并恢复随机数状态。
    with torch.random.fork_rng():
        finer = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                              nn.AdaptiveAvgPool2d((4, 2)), nn.Flatten(), nn.Linear(64, 2))
        finer[0].load_state_dict(initial)
        evaluate("STFT-4", spec[:, None], finer, seed)

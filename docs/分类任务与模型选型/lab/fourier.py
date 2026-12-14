"""八点傅里叶实验。运行 python fourier.py，仅依赖 NumPy。"""
import numpy as np

fs = 8


def sample(f, count=8):
    angle = 2 * np.pi * f * np.arange(count) / fs
    return 3 + 2 * np.cos(angle) + np.sin(angle)


def measure(x, length):
    # 使用实际读数的数量标定幅值。补零仅改变计算格点。
    z = np.fft.rfft(x, n=length)
    amp = np.abs(z) / len(x)
    amp[1:-1 if length % 2 == 0 else None] *= 2
    print("Hz", np.fft.rfftfreq(length, 1 / fs))
    print("V ", amp.round(3))
    return amp


x = sample(2)
np.testing.assert_allclose(x, [5, 4, 1, 2] * 2)
angles = 2 * np.pi * np.arange(5)[:, None] * np.arange(8) / 8
C = np.cos(angles) @ x
S = np.sin(angles) @ x
z = np.fft.rfft(x)
np.testing.assert_allclose(C - 1j * S, z, atol=1e-12)
np.testing.assert_allclose(z, [24, 0, 8 - 4j, 0, 0], atol=1e-12)
print("C, S", C.round(3), S.round(3))
print("phase (deg)", np.angle(z[2], deg=True))
restored = np.fft.irfft(z, n=len(x))
print("reconstructed", restored.round(3))
np.testing.assert_allclose(restored, x)
for changed in (np.roll(x, 1), x[::-1], sample(6)):
    np.testing.assert_allclose(np.abs(np.fft.rfft(changed)), np.abs(z), atol=1e-12)
for f, count, length in [(2, 8, 8), (2.5, 8, 8), (2.5, 8, 16), (2.5, 16, 16)]:
    print("f, N, FFT length", f, count, length)
    measure(sample(f, count), length)
y = (x[1:] + x[:-1]) / 2
np.testing.assert_allclose(y, [4.5, 2.5, 1.5, 3.5, 4.5, 2.5, 1.5])
print("filtered", y.round(3))

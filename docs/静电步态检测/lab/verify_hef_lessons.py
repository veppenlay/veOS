"""静电步态检测讲义复算与对称性核验脚本（纯合成信号，仅依赖 NumPy 与 SciPy）。

运行方式：
    python verify_hef_lessons.py

本脚本统一生成贯穿全部八课的合成静电波形（跌倒 F、快速坐下/下蹲 S、极性反转且带工频纹波的 F-），
逐项复算讲义中的手算表、频带能量、带限规范层、Teager-Kaiser 能量、RC-辛相空间不变量、
二维因果能量注意力偏置、LCB 共识池化、多尺度模板检索与双门槛软门控、联合损失及索引存储开销。
"""

from __future__ import annotations

import math
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import stft
from scipy.special import expit

FS = 800
LENGTH = 4000


# =============================================================================
# 0. 第 00 课：倾斜鞋底空隙电容解析式与人体并联/串联电位对照
# =============================================================================
EPS0 = 8.8541878128e-12


def plantar_capacitance_models(h: float, theta_deg: float, a: float = 0.30, b: float = 0.08):
    """返回平行板 C0、论文 2 式(19)两端均值版、论文 1.0 式(5)宽边精确积分版（单位：F）。"""
    th = math.radians(theta_deg)
    H = h + a * math.sin(th)
    c0 = EPS0 * a * b * math.cos(th) / (h + 0.5 * a * math.sin(th))

    ratio = a * math.sin(th) / h + 1.0
    c_main = (EPS0 * b / th) * math.log(ratio)
    c_len = (EPS0 * b / math.pi) * (math.log((math.pi / th) * math.log(ratio) + 1.0) + 1.0)
    c_wid_avg = 0.5 * (EPS0 * a / math.pi) * (
        (math.log(b * math.pi / h + 1.0) + 1.0) + (math.log(b * math.pi / H + 1.0) + 1.0)
    )
    pb = math.pi * b
    c_wid_int = (EPS0 / math.pi) * (
        (1.0 / math.sin(th))
        * (H * math.log(pb / H + 1.0) - h * math.log(pb / h + 1.0) + pb * math.log((H + pb) / (h + pb)))
        + a
    )
    return c0, c_main + c_len + c_wid_avg, c_main + c_len + c_wid_int


# =============================================================================
# 1. 贯穿全课的合成静电波形（纯教学合成数据，不含任何真实受试者记录）
# =============================================================================
def make_synthetic_waves(fs: int = FS, length: int = LENGTH):
    t = np.arange(length, dtype=np.float64) / fs

    # 样本 F：合成跌倒（短暂前倾低频起伏 + t=2.0 s 宽频触地冲击 + 倒地后静默）
    pre_lean = 0.22 * np.exp(-0.5 * ((t - 1.35) / 0.16) ** 2)
    impact_main = 1.00 * np.exp(-0.5 * ((t - 2.00) / 0.085) ** 2) * np.cos(
        2 * np.pi * 4.2 * (t - 2.00)
    )
    impact_high = -0.55 * np.exp(-0.5 * ((t - 2.14) / 0.055) ** 2) * np.sin(
        2 * np.pi * 9.5 * (t - 2.14)
    )
    wave_fall = pre_lean + impact_main + impact_high

    # 样本 S：合成快速坐下/下蹲（t=2.0 s 相似幅值主下移峰 + t=3.15 s 起身回落第二低频能量瓣）
    sit_down = 0.95 * np.exp(-0.5 * ((t - 2.00) / 0.11) ** 2) * np.cos(
        2 * np.pi * 3.4 * (t - 2.00)
    )
    sit_recover = -0.62 * np.exp(-0.5 * ((t - 3.15) / 0.18) ** 2) * np.cos(
        2 * np.pi * 2.1 * (t - 3.15)
    )
    wave_sit = sit_down + sit_recover

    # 样本 F-：极性反转（-1）× 换距缩放（0.4）+ 100 Hz 高频采集纹波（0.12）
    ripple_hf = 0.12 * np.sin(2 * np.pi * 100.0 * t)
    wave_fall_flip_noisy = -0.4 * wave_fall + ripple_hf

    return t, wave_fall, wave_sit, wave_fall_flip_noisy


# =============================================================================
# 2. 零参数极性等变带限物理前端（BandlimitedRMSGaugeNorm，式 7-8）
# =============================================================================
def gaussian_kernel_1d(kernel_size: int = 21, sigma: float = 3.5) -> np.ndarray:
    half = kernel_size // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (grid / sigma) ** 2)
    return k / k.sum()


def bandlimited_rms_gauge(
    x: np.ndarray,
    valid_len: int | None = None,
    kernel_size: int = 21,
    sigma: float = 3.5,
    eps: float = 1e-12,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    L = n if valid_len is None else int(valid_len)
    m = np.zeros(n, dtype=np.float64)
    m[:L] = 1.0
    g = gaussian_kernel_1d(kernel_size, sigma)

    num = np.convolve(x * m, g, mode="same")
    den = np.convolve(m, g, mode="same")
    xs = (num / (den + eps)) * m

    mu = xs.sum() / max(L, 1)
    xc = (xs - mu) * m
    rms = math.sqrt((xc * xc).sum() / max(L, 1) + eps)
    return (xc / rms) * m


# =============================================================================
# 3. 瞬态能量算子与三通道对数 STFT（Phys-Spec2D，式 9）
# =============================================================================
def teager_kaiser(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    xp = np.concatenate([[0.0], x[:-1]])
    xn = np.concatenate([x[1:], [0.0]])
    return x * x - xp * xn


def first_diff_scaled(x: np.ndarray, scale: float = 25.0) -> np.ndarray:
    dx = np.zeros_like(x, dtype=np.float64)
    dx[1:] = (x[1:] - x[:-1]) * scale
    return dx


def spec2d_3ch_log_stft(x: np.ndarray, fs: int = FS) -> np.ndarray:
    x_tilde = bandlimited_rms_gauge(x)
    dx = first_diff_scaled(x_tilde, 25.0)
    tk = teager_kaiser(x_tilde)
    chs = []
    for sig in (x_tilde, dx, tk):
        _, _, z = stft(
            sig,
            fs=fs,
            window="hann",
            nperseg=512,
            noverlap=512 - 64,
            nfft=512,
            boundary="zeros",
            padded=True,
        )
        p = np.abs(z[:22, :]) ** 2
        lp = np.log(p + 1e-6)
        lp = (lp - lp.mean()) / (lp.std() + 1e-5)
        chs.append(lp)
    return np.stack(chs, axis=0)


# =============================================================================
# 4. 因果 RC 泄露积分器与四项辛不变量（Phys-GSL，式 11-13）
# =============================================================================
def causal_rc_scan(v: np.ndarray, alpha: float) -> np.ndarray:
    q = np.zeros_like(v, dtype=np.float64)
    for t in range(len(v)):
        prev = q[t - 1] if t > 0 else 0.0
        q[t] = alpha * prev + (1.0 - alpha) * v[t]
    return q


def causal_rc_conv(v: np.ndarray, alpha: float, width: int = 160) -> np.ndarray:
    w = min(len(v), width)
    lags = np.arange(w, dtype=np.float64)
    kern = (1.0 - alpha) * (alpha ** lags)
    return np.convolve(v, kern, mode="full")[: len(v)]


def rc_symplectic_invariants(v: np.ndarray, alpha: float, eps: float = 1e-6):
    q = causal_rc_scan(v, alpha)
    q_rms = math.sqrt(float(np.mean(q * q)) + eps)
    v_rms = math.sqrt(float(np.mean(v * v)) + eps)
    qh = q / q_rms
    vh = v / v_rms

    q_prev = np.concatenate([[0.0], qh[:-1]])
    v_prev = np.concatenate([[0.0], vh[:-1]])
    dvh = vh - v_prev

    curl = q_prev * vh - v_prev * qh
    power = qh * vh
    curv = vh * dvh
    radius = np.sqrt(qh * qh + vh * vh + eps)
    return q, qh, vh, curl, power, curv, radius


# =============================================================================
# 5. 二维因果能量锚定注意力偏置（Phys-SpecGST，式 14-15）
# =============================================================================
def causal_energy_attn_weights(
    logits: np.ndarray,
    t_idx: np.ndarray,
    f_idx: np.ndarray,
    p_e: np.ndarray,
    t_tok: int,
    f_tok: int,
    gamma_fwd: float,
    gamma_bwd: float,
    gamma_freq: float,
    beta_e: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt = t_idx[:, None] - t_idx[None, :]
    dt_pos = np.maximum(0.0, dt) / t_tok
    dt_neg = np.maximum(0.0, -dt) / t_tok
    df = np.abs(f_idx[:, None] - f_idx[None, :]) / f_tok
    b_phys = (
        -gamma_fwd * dt_pos
        - gamma_bwd * dt_neg
        - gamma_freq * df
        + beta_e * np.log(p_e + 1e-12)[None, :]
    )
    scores = logits + b_phys
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w /= w.sum(axis=-1, keepdims=True)
    return b_phys, w


# =============================================================================
# 6. LCB 共识池化、多尺度模板检索与双门槛软门控（式 16-20）
# =============================================================================
SCALES = 2.0 ** (np.arange(-8, 9) / 8.0)
WIDTHS = np.array([8.0, 16.0, 32.0, 64.0])
GRID = (np.arange(192) - 95.5) * 16.0
TAPER = np.exp(-0.5 * (GRID / 760.0) ** 2)


def lcb_pool(probs: list[float], lam: float = 0.25):
    p = np.asarray(probs, dtype=np.float64)
    mu = float(p.mean())
    sigma = float(p.std(ddof=0))
    p_lcb = float(np.clip(mu - lam * sigma, 0.0, 1.0))
    return mu, sigma, p_lcb


def _unit_normalize(x: np.ndarray) -> np.ndarray:
    x = (x * TAPER).reshape(len(x), -1)
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return (x / norms).astype(np.float64)


def encode_multiscale(wave: np.ndarray, scales: np.ndarray = SCALES):
    x = bandlimited_rms_gauge(wave)
    n = len(x)
    pad = 800
    size = next_fast_len(n + 2 * pad, real=True)
    z = np.pad(x, (pad, size - pad - n), mode="edge")
    omega = 2.0 * np.pi * rfftfreq(size)
    X = rfft(z)

    sigmas, reverse = np.unique((scales[:, None] * WIDTHS).ravel(), return_inverse=True)
    grid = sigmas[:, None] * omega
    gaussian = np.exp(-0.5 * grid * grid)
    deriv = irfft(X[None, :] * (1j * grid) * gaussian, n=size)
    power = irfft(rfft(deriv * deriv, axis=1) * gaussian, n=size)
    deriv = deriv[:, pad : pad + n]
    power = np.maximum(power[:, pad : pad + n], 0.0)

    rev = reverse.reshape(-1, 4)
    band = power[rev].sum(1)
    activity = irfft(
        rfft(band, axis=1)
        * np.exp(-0.5 * (2.0 * np.pi * rfftfreq(n)[None, :] * scales[:, None] * 80.0) ** 2),
        n=n,
    )
    anchor = activity.argmax(1)
    pos = anchor[:, None] + GRID[None, :] * scales[:, None]
    valid = (pos >= 0) & (pos <= n - 1)
    ix = np.floor(pos).astype(int).clip(0, n - 2)
    u = (pos - ix)[:, None, :]

    def gather(values):
        a = values[rev[:, :, None], ix[:, None, :]]
        b = values[rev[:, :, None], ix[:, None, :] + 1]
        return (a + u * (b - a)) * valid[:, None, :]

    return _unit_normalize(gather(deriv)), _unit_normalize(np.sqrt(np.maximum(0.0, gather(power))))


def retrieval_scores(q_desc, bank_desc):
    t = np.clip(np.abs(q_desc[0] @ bank_desc[0].T), 0.0, 1.0)
    e = np.clip(q_desc[1] @ bank_desc[1].T, 0.0, 1.0)
    return np.sqrt(t * e), t, e


def dual_threshold_gate(
    p_lcb: float,
    s0: float,
    s1: float,
    theta_s: float = 0.82,
    delta_s: float = 0.12,
    delta_m: float = 0.07,
    tau_r: float = 0.035,
):
    s_max = max(s0, s1)
    ds = abs(s1 - s0)
    p_loc = float(expit((s1 - s0) / tau_r))
    alpha = float(
        np.clip((s_max - theta_s) / delta_s, 0.0, 1.0)
        * np.clip(ds / delta_m, 0.0, 1.0)
    )
    p_final = (1.0 - alpha) * p_lcb + alpha * p_loc
    return s_max, ds, p_loc, alpha, p_final


# =============================================================================
# 7. 带标签平滑与辅助头的联合损失（式 21）
# =============================================================================
def label_smoothed_ce(logits: np.ndarray, target: int, eps: float = 0.05) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    c = len(logits)
    shifted = logits - logits.max()
    log_probs = shifted - math.log(np.exp(shifted).sum())
    q = np.full(c, eps / c, dtype=np.float64)
    q[target] += 1.0 - eps
    return float(-(q * log_probs).sum())


def run_all_verifications():
    print("=== [00] 足底边缘效应电容（平行板 vs 两端均值 vs 宽边积分）与并联/串联电位对照 ===")
    for h_cm, th in [(0.5, 5), (1.0, 15), (1.0, 30), (5.0, 30), (10.0, 45)]:
        c0, c_avg, c_int = [v * 1e12 for v in plantar_capacitance_models(h_cm / 100.0, th)]
        print(
            f"  h={h_cm:4.1f}cm, th={th:2d}deg: C0={c0:5.2f}pF | "
            f"两端均值={c_avg:5.2f}pF | 宽边积分={c_int:5.2f}pF | 差={c_int-c_avg:+.2f}pF"
        )
    c_base, c_s2, q_b = 100e-12, 50e-12, 100e-9
    c_std = c_base + c_s2
    for h_cm in [0.1, 1.0, 5.0, 15.0, 25.0]:
        _, cx, _ = plantar_capacitance_models(h_cm / 100.0, 20.0)
        c_par = c_base + (c_s2 * cx) / (c_s2 + cx)
        c_ser = (c_std * cx) / (c_std + cx)
        print(
            f"  h={h_cm:4.1f}cm: Cx={cx*1e12:5.2f}pF | 并联 CB={c_par*1e12:6.2f}pF -> UB={q_b/c_par:6.1f}V | "
            f"串联 CB={c_ser*1e12:5.2f}pF -> UB={q_b/c_ser:7.1f}V"
        )

    t, wave_f, wave_s, wave_f_noisy = make_synthetic_waves()

    print("\n=== [01] 频带能量分布（合成跌倒 F vs 快速坐下 S vs 含 100Hz 纹波 F-）===")
    freqs = rfftfreq(LENGTH, d=1.0 / FS)
    for name, w in [("跌倒 F", wave_f), ("坐下 S", wave_s), ("反转带噪 F-", wave_f_noisy)]:
        p = np.abs(rfft(w)) ** 2
        tot = p.sum()
        b0_5 = p[(freqs >= 0) & (freqs < 5)].sum() / tot * 100
        b5_10 = p[(freqs >= 5) & (freqs < 10)].sum() / tot * 100
        b10_32 = p[(freqs >= 10) & (freqs < 32)].sum() / tot * 100
        b32p = p[freqs >= 32].sum() / tot * 100
        print(
            f"  {name:10s}: 0-5Hz={b0_5:6.2f}%, 5-10Hz={b5_10:5.2f}%, "
            f"10-32Hz={b10_32:5.2f}%, >=32Hz={b32p:5.2f}%"
        )

    print("\n=== [02] 带限物理前端：截止频率、6 点边界衰减对照、4 点 RMS 与 4000 点对称性 ===")
    # 理论与离散 21 点高斯核 -3 dB 截止频率
    f_c_cont = math.sqrt(math.log(2.0)) / (2.0 * math.pi * 3.5) * FS
    g21 = gaussian_kernel_1d(21, 3.5)
    nfft_dense = 65536
    H = np.abs(rfft(g21, n=nfft_dense))
    f_dense = rfftfreq(nfft_dense, d=1.0 / FS)
    idx_3db = int(np.argmin(np.abs(H - 1.0 / math.sqrt(2.0))))
    h_50hz = float(H[np.argmin(np.abs(f_dense - 50.0))])
    h_100hz = float(H[np.argmin(np.abs(f_dense - 100.0))])
    print(f"  连续高斯理论 f_-3dB = {f_c_cont:.2f} Hz | 21 点截断核实测 f_-3dB = {f_dense[idx_3db]:.2f} Hz")
    print(f"  50 Hz 幅值响应 = {h_50hz:.4f} ({20*math.log10(h_50hz):.2f} dB) | 100 Hz 幅值响应 = {h_100hz:.4f} ({20*math.log10(h_100hz):.2f} dB)")

    # 6 点掩码边界衰减手算例
    x6 = np.array([2.0, 2.0, 2.0, 2.0, 0.0, 0.0])
    m6 = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    g3 = np.array([0.25, 0.50, 0.25])
    raw_conv = np.convolve(x6, g3, mode="same")
    den_conv = np.convolve(m6, g3, mode="same")
    norm_conv = (raw_conv / np.where(den_conv > 0, den_conv, 1.0)) * m6
    print(f"  6点普通卷积   : {np.round(raw_conv, 4)}")
    print(f"  6点掩码分母   : {np.round(den_conv, 4)}")
    print(f"  6点归一化卷积 : {np.round(norm_conv, 4)}")

    # 4 点零均值 RMS 规范化
    xs4 = np.array([1.0, 3.0, -1.0, 1.0])
    xc4 = xs4 - xs4.mean()
    rms4 = math.sqrt(float(np.mean(xc4 ** 2)))
    xt4 = xc4 / rms4
    print(f"  4点去均值 xc={xc4}, rms={rms4:.4f}, x_tilde={np.round(xt4, 4)}")

    # 4000 点严格 Z2 与近似 R+ 验证（式 8）+ 补零 400 点边界一致
    gf = bandlimited_rms_gauge(wave_f)
    gf_flip = bandlimited_rms_gauge(-wave_f)
    gf_scale = bandlimited_rms_gauge(0.4 * wave_f)
    gf_pad = bandlimited_rms_gauge(np.pad(wave_f, (0, 400)), valid_len=4000)[:4000]
    gf_noisy = bandlimited_rms_gauge(wave_f_noisy)
    flip_err = float(np.max(np.abs(gf + gf_flip)))
    scale_err = float(np.max(np.abs(gf - gf_scale)))
    pad_err = float(np.max(np.abs(gf - gf_pad)))
    ripple_err = float(np.sqrt(np.mean((gf + gf_noisy) ** 2)))
    assert flip_err < 1e-14 and scale_err < 1e-8 and pad_err < 1e-14
    print(
        f"  4000点验证: Z2奇等变误差={flip_err:.2e}, 近似R+尺度误差(c=0.4)={scale_err:.2e}, "
        f"补零边界误差={pad_err:.2e}, 100Hz纹波滤除后RMS残差={ripple_err:.4f}"
    )

    print("\n=== [03] Teager-Kaiser 算子（含简谐波解析式 9）与三通道对数 STFT ===")
    x5 = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    print(f"  5点手算 x={x5} -> dx={np.diff(x5, prepend=x5[0])}, TKEO={teager_kaiser(x5)}")
    print(f"  取反 -x={-x5} -> TKEO(-x)={teager_kaiser(-x5)} (严格相等)")
    # 验证式 (9)：局部简谐波 A*cos(omega*n + phi) 的差分幅值与 TKEO
    n_sin = np.arange(200, dtype=np.float64)
    A_s, w_s, phi_s = 1.5, 0.25, 0.4
    x_sin = A_s * np.cos(w_s * n_sin + phi_s)
    dx_sin_amp = float(np.max(np.abs(np.diff(x_sin))))
    tk_sin_mid = float(np.mean(teager_kaiser(x_sin)[2:-2]))
    assert abs(dx_sin_amp - 2 * A_s * abs(math.sin(w_s / 2))) < 1e-3
    assert abs(tk_sin_mid - (A_s ** 2) * (math.sin(w_s) ** 2)) < 1e-12
    print(
        f"  式(9)简谐波验证(A={A_s}, w={w_s}): A_Delta={2*A_s*abs(math.sin(w_s/2)):.4f}, "
        f"Psi={tk_sin_mid:.6f} (理论={(A_s**2)*(math.sin(w_s)**2):.6f})"
    )
    sp_f = spec2d_3ch_log_stft(wave_f)
    sp_ff = spec2d_3ch_log_stft(-wave_f)
    sp_err = float(np.max(np.abs(sp_f - sp_ff)))
    assert sp_err < 1e-12
    # 对比 F 与 S 在冲击窗 [1.7, 2.4]s 与后段 [2.6, 4.5]s 的归一化能量比
    gs = bandlimited_rms_gauge(wave_s)
    for name, w in [("跌倒 F", gf), ("坐下 S", gs)]:
        e_imp = float(np.sum(w[(t >= 1.7) & (t < 2.4)] ** 2))
        e_post = float(np.sum(w[(t >= 2.6) & (t < 4.5)] ** 2))
        e_tot = float(np.sum(w ** 2))
        print(
            f"  {name}: 冲击窗占比={e_imp/e_tot*100:5.1f}%, 后段占比={e_post/e_tot*100:5.1f}%, "
            f"后段/冲击比={e_post/e_imp:.3f}"
        )
    print(f"  3通道对数STFT形状={sp_f.shape}, Z2偶不变最大误差={sp_err:.2e}")

    print("\n=== [04] 因果 RC 积分器与四项辛相空间不变量（Phys-GSL）===")
    v4 = np.array([0.0, 2.0, 1.0, -1.0])
    q4, qh4, vh4, curl4, pow4, curv4, rad4 = rc_symplectic_invariants(v4, alpha=0.5, eps=0.0)
    _, _, _, curl4n, pow4n, curv4n, rad4n = rc_symplectic_invariants(-v4, alpha=0.5, eps=0.0)
    assert np.allclose(curl4, curl4n) and np.allclose(pow4, pow4n)
    assert np.allclose(curv4, curv4n) and np.allclose(rad4, rad4n)
    # 验证式 (14)：相邻状态互换时有向面积严格反号 A_t^swap = -A_t
    a_swap = qh4[2] * vh4[1] - vh4[2] * qh4[1]
    assert abs(a_swap + curl4[2]) < 1e-12
    print(f"  式(14)相邻顺序互换验证(t=2): A_2={curl4[2]:.3f}, A_2^swap={a_swap:.3f} (严格反号)")
    for idx in range(4):
        print(
            f"  t={idx}: v={v4[idx]:5.2f}, q={q4[idx]:6.3f}, "
            f"q_hat={qh4[idx]:6.3f}, v_hat={vh4[idx]:6.3f}, "
            f"curl={curl4[idx]:6.3f}, pow={pow4[idx]:6.3f}, curv={curv4[idx]:6.3f}, rad={rad4[idx]:6.3f}"
        )
    # 对比并行截断深度卷积与精确递归（125 帧）
    v125 = gf[::32]
    tau_test = 20.0
    alpha_test = math.exp(-1.0 / tau_test)
    conv_err = float(
        np.max(np.abs(causal_rc_scan(v125, alpha_test) - causal_rc_conv(v125, alpha_test, 160)))
    )
    print(f"  125帧截断卷积(W=160)与递推最大误差 (tau=20): {conv_err:.2e}")

    print("\n=== [05] 二维因果能量注意力偏置（Phys-SpecGST）===")
    # 3 词元手算：0=静默前段(t=0,f=0,p=0.05), 1=触地冲击(t=1,f=1,p=0.85), 2=后段(t=2,f=0,p=0.10)
    logits3 = np.zeros((3, 3))
    b_phys3, w3 = causal_energy_attn_weights(
        logits=logits3,
        t_idx=np.array([0.0, 1.0, 2.0]),
        f_idx=np.array([0.0, 1.0, 0.0]),
        p_e=np.array([0.05, 0.85, 0.10]),
        t_tok=3,
        f_tok=2,
        gamma_fwd=1.0,
        gamma_bwd=2.0,
        gamma_freq=0.5,
        beta_e=0.5,
    )
    for i in range(3):
        print(f"  查询词元 {i}: B_phys={np.round(b_phys3[i], 3)} -> Attn={np.round(w3[i], 3)}")

    print("\n=== [06] LCB 共识池化（含式 19 边界验证）、多尺度模板检索与双因素软门控 g(x) ===")
    for desc, probs in [
        ("真跌倒高共识", [0.88, 0.91, 0.85]),
        ("坐蹲单专家误激", [0.82, 0.34, 0.37]),
        ("双专家支持跌倒", [0.65, 0.60, 0.40]),
    ]:
        mu, sig, p_lcb = lcb_pool(probs, 0.25)
        assert sig <= math.sqrt(2.0) * (mu - min(probs)) + 1e-12
        assert min(probs) <= p_lcb <= mu <= max(probs)
        print(
            f"  {desc:10s}: p={probs} -> mu={mu:.3f}, sigma_p={sig:.4f}, "
            f"p_LCB={p_lcb:.3f} in [{min(probs):.2f}, {max(probs):.2f}]"
        )

    # 3 工作区手算表
    for desc, p_lcb, s0, s1 in [
        ("工作区 I（弱匹配兜底）", 0.72, 0.64, 0.78),
        ("工作区 II（类别模糊抑制）", 0.46, 0.92, 0.93),
        ("工作区 III（强匹配校准）", 0.46, 0.76, 0.95),
    ]:
        smax, ds, ploc, g_val, pfin = dual_threshold_gate(p_lcb, s0, s1)
        print(
            f"  {desc}: s0={s0:.2f}, s1={s1:.2f} -> s_max={smax:.2f}, Δs={ds:.2f}, "
            f"p_loc={ploc:.3f}, g(x)={g_val:.3f}, p_final={pfin:.3f}"
        )

    # 真实多尺度编码器核验：用 [wave_s, wave_f] 建 2 条单位尺度记忆库
    bank_d0, bank_e0 = encode_multiscale(wave_s, np.array([1.0]))
    bank_d1, bank_e1 = encode_multiscale(wave_f, np.array([1.0]))
    bank = (np.vstack([bank_d0, bank_d1]), np.vstack([bank_e0, bank_e1]))

    # 构造 1.25 倍时间拉伸且极性反转的跌倒查询
    t_stretch = np.linspace(0, LENGTH - 1, int(round(LENGTH * 1.25)))
    q_fall_stretch_flip = -np.interp(t_stretch, np.arange(LENGTH), wave_f)
    q_desc = encode_multiscale(q_fall_stretch_flip, SCALES)
    rho, _, _ = retrieval_scores(q_desc, bank)
    best_per_tpl = rho.max(axis=0)
    best_scale_idx = int(rho[:, 1].argmax())
    s0_q, s1_q = float(best_per_tpl[0]), float(best_per_tpl[1])
    smax_q, ds_q, ploc_q, alpha_q, pfin_q = dual_threshold_gate(0.46, s0_q, s1_q)
    print(
        f"  多尺度查询(-F 拉伸1.25x): s0(坐下)={s0_q:.4f}, s1(跌倒)={s1_q:.4f}, "
        f"最佳尺度 r={SCALES[best_scale_idx]:.4f}, g(x)={alpha_q:.3f}, p_final={pfin_q:.3f}"
    )

    # 核验极性反转绝对一致性
    q_desc_pos = encode_multiscale(-q_fall_stretch_flip, SCALES)
    rho_pos, _, _ = retrieval_scores(q_desc_pos, bank)
    ret_flip_err = float(np.max(np.abs(rho - rho_pos)))
    assert ret_flip_err < 1e-12
    print(f"  多尺度检索极性反转误差: {ret_flip_err:.2e}")

    print("\n=== [07] 联合损失、边缘融合与记忆库存储 ===")
    l_bin_fall = label_smoothed_ce(np.array([-1.0, 2.0]), target=1, eps=0.05)
    l_aux_fall = label_smoothed_ce(np.array([2.0, 0.2, -0.5, -0.5, -1.0, -1.0, -1.0, -1.0, -1.0]), target=0, eps=0.05)
    l_bin_sit = label_smoothed_ce(np.array([0.4, 0.1]), target=0, eps=0.05)
    l_aux_sit = label_smoothed_ce(np.array([-0.6, -0.6, -0.6, -0.6, 1.2, 0.3, 0.2, -0.4, -0.8]), target=4, eps=0.05)
    loss_batch = 0.5 * (1.0 * l_bin_fall + 1.25 * l_bin_sit) + 0.3 * 0.5 * (l_aux_fall + l_aux_sit)
    print(
        f"  跌倒样: L_bin={l_bin_fall:.4f}, L_aux={l_aux_fall:.4f} | "
        f"坐下难负样(w=1.25): L_bin={l_bin_sit:.4f}, L_aux={l_aux_sit:.4f} | "
        f"批量总损失(gamma=0.3)={loss_batch:.4f}"
    )
    # 辅助头跌倒子集边缘概率示例
    aux_logits = np.array([1.2, 0.4, -0.3, -0.5, 0.8, -0.9, 0.1, -1.1, -1.4])
    aux_probs = np.exp(aux_logits - aux_logits.max())
    aux_probs /= aux_probs.sum()
    p_aux_fall = float(aux_probs[:4].sum())
    print(f"  9类辅助头前4类跌倒概率和 p_aux_fall = {p_aux_fall:.4f}")
    # 含两个 9 类辅助头总参数量核验
    backbone_params = 154490 + 74909 + 92419
    aux_head_params = 2 * (32 * 9 + 9)
    print(f"  三路主干={backbone_params:,} + 两路9类辅助头={aux_head_params} -> 合计={backbone_params + aux_head_params:,}")

    # 存储精确换算
    n_tr = 1512
    bytes_total = n_tr * (2 * 4 * 192 * 4 + 1)
    mib_total = bytes_total / (1024 ** 2)
    print(f"  1512条双视图 float32 索引 + uint8 标签 = {bytes_total:,} bytes = {mib_total:.4f} MiB")


if __name__ == "__main__":
    run_all_verifications()

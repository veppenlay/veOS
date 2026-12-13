"""第 00 课 · 一次训练与整数推理。直接用 Python 3 运行，无需第三方库。"""

from math import isclose


def forward(x, w, v):
    z = w * x
    h = max(0.0, z)
    score = v * h
    return z, h, score


def loss(x, y, w, v):
    return (forward(x, w, v)[2] - y) ** 2


def backward(x, y, w, v):
    z, h, score = forward(x, w, v)
    g_score = 2 * (score - y)
    g_v = g_score * h
    g_h = g_score * v
    g_z = g_h if z > 0 else 0.0  # 在 ReLU 转折点取 0
    g_w = g_z * x
    return g_w, g_v


def check_gradients(x, y, w, v):
    # 独立检查：不调用反向公式，直接扰动参数看损失。
    eps = 1e-5
    dw = (loss(x, y, w + eps, v) - loss(x, y, w - eps, v)) / (2 * eps)
    dv = (loss(x, y, w, v + eps) - loss(x, y, w, v - eps)) / (2 * eps)
    gw, gv = backward(x, y, w, v)
    assert isclose(gw, dw, abs_tol=1e-8)
    assert isclose(gv, dv, abs_tol=1e-8)


def integer_score(left, right, W, V):
    # 保留乘积的全部精度。返回值以 1/256 为单位。
    diff = right - left
    return V * max(0, W * diff)


def main():
    left, right, target = 2, 4, 1
    x = right - left
    w, v = 0.25, 1.0
    rate = 0.1
    z, h, score = forward(x, w, v)
    print(f"forward   x={x} z={z:g} h={h:g} score={score:g} loss={loss(x, target, w, v):g}")
    gw, gv = backward(x, target, w, v)
    print(f"backward  gw={gw:g} gv={gv:g} w={w:g} v={v:g}")
    check_gradients(x, target, w, v)
    w, v = w - rate * gw, v - rate * gv
    print(f"update    w={w:g} v={v:g}")
    score = forward(x, w, v)[2]
    print(f"recheck   score={score:g} loss={loss(x, target, w, v):g}")

    W, V = round(16 * w), round(16 * v)
    value = integer_score(left, right, W, V)
    print(f"integer   W={W} V={V} raw={value} score={value / 256}")
    # 0.94 = 94/100。整数比较用交叉相乘，避免先对分数舍入。
    print(f"at 0.94   float={score >= 0.94} integer={100 * value >= 94 * 256}")
    changed = []
    for l in range(8):
        for r in range(8):
            raw = integer_score(l, r, W, V)
            # 同一组量化权重分别用整数和浮点执行，应当得到相同分数。
            reference = forward(r - l, W / 16, V / 16)[2]
            assert raw / 256 == reference
            # 再与量化前的权重比较，看哪些输入改变了判定。
            original = forward(r - l, w, v)[2]
            if (original >= 0.94) != (100 * raw >= 94 * 256):
                changed.append((l, r))
    print(f"changed   {len(changed)}/64 {changed}")


if __name__ == "__main__":
    main()

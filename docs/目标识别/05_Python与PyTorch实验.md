# 05 · 用 Python、NumPy 与 PyTorch 核对一次训练

!!! abstract "本课目标"
    能把手算写成可运行的程序，从输入追踪到一次参数更新，读懂一个最小神经网络，并定位一次形状正确、结果却错误的计算。

第 04 课两个窗口的分数为 0.50 和 0.75，都比目标 1 小。程序做了一次更新，左边变成约 0.887，右边却冲到了 1.331。右边原来只差 0.25，现在差得更多。程序算错了吗？

先把有争议的这一步保存下来。我们用普通 Python 写一份最容易核对的答案，再逐步换成数组和神经网络。每换一次表示方式，都有一个已经算过的数可以对照。

## 1. 运行与定位 { #run }

[下载完整实验 edge_step.py](lab/edge_step.py)。用浏览器保存到独立的练习文件夹，确认文件名以 `.py` 结尾。在这个文件夹打开 PowerShell。下面以 Windows、Python 3.12、CPU 为例，第一次安装需要联网。已有相同环境可以直接运行最后一行。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy==1.26.4" "torch==2.8.0" "torchvision==0.23.0"
.\.venv\Scripts\python.exe edge_step.py
```

第一行检查解释器版本。第二行建立当前文件夹独用的环境。第三和第四行指向同一个解释器，这样安装包和运行脚本不会落在两个环境里。只用前两节的纯 Python 代码时不需要安装第三方库。遇到 `ModuleNotFoundError`，先在运行脚本的同一解释器下用 `-m pip show torch` 检查安装位置。

程序里 `#` 后面是给人看的注释。`import` 让程序使用另一个模块，`as` 起一个短名字。函数用 `def` 定义，缩进标出哪些行归它管，`return` 把结果交还给调用者。文件末尾的 `main()` 把下面几次实验依次连起来。阅读一个长文件时，可以先从调用处找输入，再进入函数。

## 2. 让程序照着表逐行算 { #python }

```python
def reference(row):
    values = []
    for i in range(len(row) - 1):
        delta = row[i + 1] - row[i]
        values.append(max(0.0, 0.25 * delta))
    return values

print(reference([2, 4, 7]))
```

方括号中的三个数构成列表。等号把右边的结果交给左边的名字。`len(row)` 是 3，`range(2)` 依次给出 0 和 1。每走到 `append` 就把新分数加到结果列表末尾。

| 正在执行 | 左边读到 | 右边读到 | 执行后 values |
|---|---:|---:|---|
| `i = 0` | 2 | 4 | `[0.5]` |
| `i = 1` | 4 | 7 | `[0.5, 0.75]` |

如果循环跑到 `i = 2`，程序会去读不存在的 `row[3]`。这就是为什么循环上界要减 1。把 `return` 向右多缩进一级，函数就会在第一个窗口算完后退出，只剩一个分数。这类问题可以在循环里打印 `i, delta, values`，看第一处偏离预期的地方。

## 3. 把两个窗口交给矩阵乘法 { #numpy }

NumPy 用一个数组统一保存同类型的数。先学会取其中一部分。教材图采用连续编号的三行四列，最下行是 8、9、10、11。左图的 `-1` 从末尾选最后一行，右图的 `1:3` 从第 1 行取到第 3 行之前。

<figure id="pic-05-1" class="lesson-figure" markdown="1">

[![左边单选末行，右边切片选两行，分别留下一个轴和两个轴](images/05-ndarray-index-read.svg)](images/05-ndarray-index-read.svg)

<figcaption markdown="1">[图 05-1](#figures) · 选择一行与保留一段行，结果轴数可能不同。</figcaption>
</figure>

把相同规则用到一行亮度。`a[:-1]` 省略起点，留下最后一个以前的数，即 2、4。`a[1:]` 省略终点，从第 1 项取到末尾，即 4、7。两列并排，第一列是所有左像素，第二列是所有右像素。

```python
import numpy as np

a = np.array([2, 4, 7], dtype=np.float32)
windows = np.stack([a[:-1], a[1:]], axis=1)
weights = np.array([[-1, 0.5], [1, 0.5]], dtype=np.float32)
print(windows, windows.shape, windows.dtype)
print(windows @ weights)
```

`axis=1` 把新轴放在第 1 维，也就是这里的列。`shape` 给出各轴长度，`dtype` 给出每个数的存储类型。用带符号的浮点数，能保留半个亮度和下降沿的负差。若在无符号 8 位数组里直接做减法，$2-7$ 可能回绕为 251。算差之前就应转成足够宽的有符号类型或浮点类型。

`@` 是矩阵乘法（matrix multiplication）。结果两行为 `[2,3]` 和 `[3,5.5]`，与第 01 课一致。若误写为 `windows * weights`，对应项分别相乘得到 `[[-2,2],[4,3.5]]`。两个结果形状全是 `(2,2)`。现在知道为什么核对形状以后还要核对具体值了。

??? question "这里把 axis 换成 0 为什么看不出差别？"
    当前窗口表是对称矩阵。把输入换成 `[2,4,7,1]`，正确窗口表有三行两列，最后一行是 7、1。改用 `axis=0` 会得到两行三列，矩阵乘法内侧尺寸就对不上。可在单独的代码片段里做这次改动，完整实验的其他断言仍按三个像素设计。

## 4. 看懂一个 PyTorch 模块 { #module }

原始一行数没有写明哪一维是图片编号、哪一维是通道。`torch.from_numpy(a).reshape(1,1,1,3)` 按原顺序给它加上三个长度为 1 的轴。现在是一张灰度图，高 1、宽 3。这里始终没有调换像素顺序。

```python
import torch
from torch import nn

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

model = Edge()
x = torch.tensor([2., 4., 7.]).reshape(1, 1, 1, 3)
s = model(x)
print(s.shape, s)
```

**执行 `model = Edge()` 时**，Python 按 `class` 给出的定义创建一个对象。`self` 指当前这一个对象。`super().__init__()` 先让 PyTorch 建好管理参数和子模块的结构。以后通过 `self.w` 就能取回同一个权重。

| 模块里保存的量 | 怎样登记 | 在这个实验中是否交给优化器 |
|---|---|---|
| 固定核 `kernel` | `register_buffer`，随模型一起保存的数 | 否 |
| 乘数 `w`、`v` | `nn.Parameter`，可学习参数 | 是 |

**执行 `s = model(x)` 时**，模块调用 `forward`。这里 `conv2d` 读入一个形状为 `[1,1,1,2]` 的核。四个数依次是输出通道数、每组输入通道数、核高、核宽。两个 1×2 的窗口重叠在中间的 4 上。整个模块可以沿一条路径逐行复查。

| 执行到哪里 | 形状 | 最后一行的数 |
|---|---|---|
| `x` | [1,1,1,3] | 2、4、7 |
| `diff` | [1,1,1,2] | 2、3 |
| `hidden` | [1,1,1,2] | 0.5、0.75 |
| `s` | [1,1,1,2] | 0.5、0.75 |

若想让核里的两个系数也能独立学习，可以像完整脚本末尾那样使用 `nn.Conv2d` 创建带参数的层。那里用 `copy_` 把教材的四个数写进核，输出是 `[[19,25],[37,43]]`。`torch.no_grad()` 让这次手工写入不记录求导过程。这里的二维复算与前面固定差分核的训练互相独立。

## 5. 什么时候真的改了权重？ { #step }

接着上面的 `model` 和 `s` 执行。`ones_like` 按预测的形状生成全 1 的目标。`**2` 是平方，`mean` 对全部位置取平均。`assert` 用于检查必须成立的条件，失败时程序在现场停住。

```python
opt = torch.optim.SGD(model.parameters(), lr=0.1)
target = torch.ones_like(s)
assert s.shape == target.shape
opt.zero_grad()
loss = ((s - target) ** 2).mean()
loss.backward()
print(loss.item(), model.w.grad.item(), model.v.grad.item())
print(model.w.item(), model.v.item())
opt.step()
print(model.w.item(), model.v.item())
with torch.no_grad():
    print(model(x))
```

`.item()` 从只有一个元素的张量（tensor）中取回普通数字。对照 CPU 运行结果，注意打印旧的 `s` 和重新调用 `model(x)` 的区别。

| 记录点 | 读数 |
|---|---|
| 求导后 | 损失 0.15625，两个梯度 −1.75、−0.4375 |
| 更新之前 | $w=0.25,\ v=1$ |
| 更新之后 | $w=0.425,\ v=1.04375$ |
| 再次前向 | 约 0.887188、1.330781 |

两次前向都使用亮度序列 $[2,4,7]$。学习率为 0.1，两个窗口共用的权重从 $(0.25,1)$ 变为 $(0.425,1.04375)$。下表的损失用未舍入的预测计算，再保留四位小数。

| 窗口 | 输入差值 $x$ | 标签 $y$ | 更新前预测 | 更新后预测 | 平方损失（前 → 后） |
|---|---:|---:|---:|---:|---|
| 左 | 2 | 1 | 0.50 | 约 0.887188 | 0.2500 → 0.0127 |
| 右 | 3 | 1 | 0.75 | 约 1.330781 | 0.0625 → 0.1094 |

右窗口更新后的分数为 $1.04375×0.425×3=1.33078125$。它超过标签 1 约 0.331，比更新前的绝对误差 0.25 更大。

现在回答开头的问题。两个窗口共用系数 $wv$，若想左边正好得到 1，就要 $wv=1/2$。若想右边正好得到 1，又要 $wv=1/3$。这两个要求不能同时满足。此次更新后，左边平方误差降到约 0.0127，右边升到约 0.1094，平均约 0.0611，仍小于原来的 0.15625。程序按平均损失更新，某一个位置变差完全可能。

## 6. 一次不会报错的错误 { #broadcast }

最后换成三个互不相同的样本。预测 10、20、30，正确答案 9、19、29，每一项都只差 1。看图左侧的红格，第一行中间为什么出现 −9？

<figure id="pic-05-2" class="lesson-figure" markdown="1">

[![预测列与答案向量相减得到九项，转成同形状后只有三个差值](images/05-ndarray-broadcast-bug.svg)](images/05-ndarray-broadcast-bug.svg)

<figcaption markdown="1">[图 05-2](#figures) · 左边计算九个配对，右边只比较同一行。</figcaption>
</figure>

`10−19` 正好是 −9。预测写成三行一列，答案只有一个长度为 3 的轴。广播（broadcasting）从最右轴对齐，相当于把答案排成一行，每个预测都和三份答案相减。平均之后依然只剩一个损失数，程序甚至可能继续训练。

```python
import numpy as np
pred = np.array([[10], [20], [30]])
truth = np.array([9, 19, 29])
print(pred - truth)
truth = truth[:, None]
assert pred.shape == truth.shape
print(pred - truth)
```

`:` 保留所有样本，`None` 新增一根长度为 1 的轴。先决定题目是逐样本比较还是两两比较，再决定要不要允许广播。这里的形状断言适用于逐项平方误差。分类任务用类别编号作标签时，预测与标签本来就可能有不同形状。

??? question "两套程序结果不一致，先改学习率吗？"
    固定输入和权重，不执行更新。依次比较数组值与类型、差分、激活、预测、逐项误差和平均损失。若这些都相同，再找梯度和更新后的参数。完整脚本还用下降沿 `[7,4,2]` 作对照，能抓到差分方向颠倒的问题。末行 `checks passed` 只覆盖脚本列出的样例。

## 阅读依据与插图来源 { #figures }

- [图 05-1](#pic-05-1)　Alexander J. Smola，[《动手学深度学习》数据操作，索引与切片](https://zh.d2l.ai/chapter_preliminaries/ndarray.html#fig-ndarray-index) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [图 05-2](#pic-05-2)　Alexander J. Smola，[《动手学深度学习》数据操作，广播造成的错误配对](https://zh.d2l.ai/chapter_preliminaries/ndarray.html#fig-ndarray-broadcast-bug) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 上述教材图沿用第二版原图，见[教材许可](https://github.com/smolix/d2l-neu/blob/main/LICENSE)。
- 语言和数组可查 [Python 入门](https://docs.python.org/zh-cn/3/tutorial/introduction.html)与 [NumPy 入门](https://numpy.org/doc/stable/user/absolute_beginners.html)。模型调用与梯度记录见 [PyTorch 构建网络](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)和[自动微分](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)。

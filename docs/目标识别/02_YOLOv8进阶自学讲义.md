# 02 · YOLOv8 进阶自学讲义：从 CNN 到独立修改网络

在[第一课的货架照片](01_YOLOv8学习笔记.md#boxes)里，纸盒 A 的四条边是 `(68, 140, 116, 172)`。现在面前只剩几组数组。怎样找到作出这次预测的那一列数字？如果软件算出来的框向右偏了几个像素，怎样判断该查模型、查解码，还是查图像变换？

这篇沿用第一课的八个单元。**第一次读单元 01 到 05，追踪一个位置。** 先把一次局部乘加算对，再看特征图的轴、拼接和尺度，最后从分布恢复四条边。**第二次读单元 06 到 08，追踪一次错误。** 沿损失找到梯度，用验证数据判断改变有没有用，再去源码中找真正运行的层。每个单元末都有可展开的解答。

读图约定为 PyTorch 的 `[B,C,H,W]`，依次表示批次、通道、行数和列数。一张彩色照片也保留最前面的 1。`x[0, 2, 20, 10]` 取第一张图、第三个通道、第 20 行第 10 列，索引都从零开始。写几何坐标时顺序变为先列 $x$、后行 $y$。这次换序值得在纸上标出来。

## 学习地图

| 单元 | 内容 | 建议学习时间 |
|---|---|---|
| 01 | CNN、卷积、Padding、Stride、感受野 | 3–4 小时 |
| 02 | BN、SiLU、残差、Bottleneck | 2–3 小时 |
| 03 | CSPNet、C2f、SPPF | 3–4 小时 |
| 04 | Upsample、Concat、FPN、PAN | 2–3 小时 |
| 05 | 解耦头、Anchor-Free、解码 | 3–4 小时 |
| 06 | BCE、CIoU、DFL、标签分配 | 4–5 小时 |
| 07 | Precision、Recall、AP、mAP | 2–3 小时 |
| 08 | PyTorch、YAML、源码、消融实验 | 4–6 小时 |

时间是建议，不是必须完成的定额。每个单元先理解动机，再手算形状，最后运行代码并尝试回答练习。示例使用普通图像目标检测与一般时序数据帮助理解。

---

## 单元 01 · CNN 与卷积特征图

### 1.1 为什么要使用卷积？

全连接层将每一个输入元素连接到每个输出元素。如果将 640×640×3 图像展平，再映射到 1024 维，权重数量为 640×640×3×1024，约 12.58 亿。它不仅昂贵，而且没有直接利用图像的局部空间结构。

卷积的两个关键假设是：局部区域中的像素具有相关性；同一种局部模式可能出现在不同位置。因此我们让一个小窗口在空间上滑动，在不同位置复用同一组权重。这叫局部连接与权重共享。卷积对平移通常具有等变性（输出随输入一起移动），但边界、下采样等因素会破坏严格等变性；它不等于平移不变性。

### 1.2 手算一次卷积

先把下图最右边的输出挡住。左边蓝色窗口内有四个数，按行读为 $0,1,3,4$。中间的核给这四个位置分别分配了 $0,1,2,3$ 的权重。对应相乘再相加，得到 $0+1+6+12=19$。现在只把窗口向右移动一列，权重留在原来的相对位置上。你能先于图中的答案算出第二个数吗？

<figure id="pic-02-1" class="lesson-figure" markdown="1">

[![左上方的四个输入与核的四个权重一一对应，生成输出的左上角 19](images/02-correlation.svg)](images/02-correlation.svg)

<figcaption markdown="1">[图 02-1](#figures) · 一个窗口只产生一个输出值。</figcaption>
</figure>

右移一次，每个输入都比刚才大 1，因此输出增加了四个权重之和 $0+1+2+3=6$，即 $19+6=25$。若改用总和为零的核，结果还会跟着增加吗？换一组输入与卷积核试试。

输入矩阵与卷积核：

$$
X=\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix},\quad K=\begin{bmatrix}1&0\\0&-1\end{bmatrix}
$$

步长为 1，不填充。左上角输出为 1×1+2×0+4×0+5×(-1)=-4。向右移动一格得到 2-6=-4，向下移动得到 4-8=-4，最后为 5-9=-4。

$$
Y=\begin{bmatrix}-4&-4\\-4&-4\end{bmatrix}
$$

PyTorch 的 Conv2d 实际执行的是互相关，即核不翻转；深度学习习惯称之为卷积。这里的核响应于沿对角线变化的局部模式。真实 CNN 中核通常随机初始化，训练时经梯度下降学习，不必人工规定它检测什么。

**只改一个数，找出谁依赖它。** 把输入正中心的 5 改为 8。四个窗口都盖住了中心，输出却只会变两处。左上窗口把这个数乘 $-1$，结果从 $-4$ 降到 $-7$。右下窗口把它乘 $+1$，结果升到 $-1$。另两个窗口中，5 原来所处的位置恰好乘零。

$$
\Delta X=\begin{bmatrix}0&0&0\\0&3&0\\0&0&0\end{bmatrix},
\qquad \Delta Y=\begin{bmatrix}-3&0\\0&3\end{bmatrix}
$$

这给出两个判断。几何上能覆盖某个输入，只代表有计算路径。那个输入在当前计算中能产生多大影响，还要看沿途的权重。想追踪训练时梯度的来源，也可以沿同一批路径倒着走。对照《动手学深度学习》[图像卷积一节](https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)中的滑窗图，尤其注意核上每个数如何和输入配对。

### 1.3 多通道卷积

单个输出通道并非只看一个输入通道。普通卷积的每个输出核都跨越全部输入通道。

<figure id="pic-02-2" class="lesson-figure" markdown="1">

[![两层输入各自与对应的二维核互相关，两个结果逐位置相加，得到左上角为 56 的单张输出图](images/02-channels.svg)](images/02-channels.svg)

<figcaption markdown="1">[图 02-2](#figures) · 两个输入通道怎样合成一个输出通道。</figcaption>
</figure>

看等号右边下方那条支路，刚才算过的 19 在这里又出现了。上方支路同一位置算出 $1\times1+2\times2+4\times3+5\times4=37$。两项加起来正好是右侧蓝格里的 56。要再产生一个输出通道，就需要再准备一整组覆盖两个输入通道的权重。下面公式中，$c$ 遍历参与求和的输入通道，$o$ 选择使用哪一组权重。

$$
Y_{o,i,j}=b_o+\sum_{c=1}^{C_{in}}\sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}W_{o,c,u,v}X_{c,i s_h+u,j s_w+v}
$$

上式省略 padding 与 dilation 的索引调整。假设输入 [B,3,640,640]，卷积层为 Conv2d(3,32,3)，其权重形状为 [32,3,3,3]。32 个输出通道各有一个跨越 RGB 的核。参数量为 32×3×3×3=864，加 bias 则为 896。参数量与图像面积无关，但计算量与面积有关。

| 术语 | 含义 |
|---|---|
| Batch | 一次处理的样本数量 |
| Channel | 不同特征响应的维度 |
| Height / Width | 特征图空间位置 |
| Kernel | 学习局部模式的权重 |
| Feature map | 某种特征在各空间位置上的响应 |

通道不是人工指定的语义标签。例如第 17 个通道不一定专门表示猫耳朵，网络可以采用分布式表示。

### 1.4 Padding、Stride、Dilation 与尺寸

通用输出高度公式（宽度同理）：

$$
H_{out}=\left\lfloor\frac{H_{in}+2p-d(k-1)-1}{s}+1\right\rfloor
$$

其中 p 是对称填充，d 是膨胀率，k 是核大小，s 是步长。

可以从“最后一个窗口能从哪里出发”推回公式。核的 $k$ 个采样点之间有 $k-1$ 段间隔，每段长 $d$，因此窗口占据 $d(k-1)+1$ 个像素。填充后总高 $H_{in}+2p$，减去窗口高度，就是起点能走的最远距离。除以步长后向下取整得到完整移动次数。起点为零时已经算了一次，最后还要加一。

<figure id="pic-02-3" class="lesson-figure" markdown="1">

[![在补零后的五行五列上，蓝色窗口从第 0 行第 2 列开始，橙色窗口从第 3 行第 0 列开始](images/02-stride.svg)](images/02-stride.svg)

<figcaption markdown="1">[图 02-3](#figures) · 行步长为 3、列步长为 2 时的取窗位置。</figcaption>
</figure>

把虚线补边也计入网格，从第 0 行开始数。列起点只能取 0、2，行起点只能取 0、3。蓝窗对着输出右上角，算得 $1\times2+2\times3=8$。橙窗对着左下角，只有 $6\times1$ 留下。再看输入中间的 $3,4,5$ 那一行，它没有落入任何窗口。一个特征若只出现在这一行，这个算子就看不到它。

| 输入 | k | p | s | d | 输出 |
|---|---:|---:|---:|---:|---|
| 640 | 3 | 0 | 1 | 1 | 638 |
| 640 | 3 | 1 | 1 | 1 | 640 |
| 640 | 3 | 1 | 2 | 1 | 320 |
| 80 | 3 | 2 | 1 | 2 | 80 |

Padding 保留边界附近的信息并控制尺寸，但补零会引入边界效应。Stride=2 让采样网格间距扩大，降低计算量，也可能丢失细节。Dilation=2 让核元素间隔一个位置，以相同参数量扩大覆盖范围，但不保证连续采样所有位置。

下采样不是简单无损压缩。若从信号处理角度理解，降采样前缺少适当低通可能产生混叠；学习得到的步长卷积也不保证自动满足抗混叠条件。

### 1.5 感受野（Receptive Field）

感受野表示某个输出位置理论上依赖的输入范围。区分两个概念：r 是理论感受野尺寸，j 是相邻输出位置在原输入中的间隔。

$$
r_l=r_{l-1}+(k_l-1)d_l j_{l-1}
$$

$$
j_l=j_{l-1}s_l
$$

初始 r=1，j=1。依次经过三个 3×3 卷积，步长为 2、2、1：

| 层 | r | j |
|---|---:|---:|
| 输入 | 1 | 1 |
| Conv1 | 3 | 2 |
| Conv2 | 7 | 4 |
| Conv3 | 15 | 4 |

因此最后每个位置理论上可感知 15×15 区域，相邻位置间距为原图 4 像素。实际有效感受野受参数、激活、数据影响，通常并不均匀覆盖理论范围。特征图位置间距也不等于边界框坐标精度。

### 1.6 1×1 卷积与池化

1×1 卷积不直接混合邻近空间位置，但会在每个位置对通道向量做线性变换。将 256 通道变成 64 通道时，只需要 256×64 个权重。它常用于通道压缩、融合、升维。

最大池化取窗口中最大值，平均池化取均值，通常无可训练参数。最大池化保留局部强响应，但可能忽略弱细节；平均池化更平滑。二者与步长卷积都是改变空间尺度的方法，但机制不同。

### 1.7 PyTorch 实验

```python
import torch
from torch import nn
x = torch.arange(1., 10.).reshape(1, 1, 3, 3)
conv = nn.Conv2d(1, 1, 2, bias=False)
with torch.no_grad():
    conv.weight.copy_(torch.tensor([[[[1., 0.], [0., -1.]]]]))
print(conv(x))  # 四个 -4
x = torch.randn(2, 3, 640, 640)
net = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1),
                    nn.Conv2d(32, 64, 3, 2, 1))
print(net(x).shape)  # [2,64,160,160]
```

自行改变第二层步长、填充和通道数，先手算再运行。输入输出张量中 batch 不参与空间卷积。

### 1.8 自测

1. 输入 [4,32,80,80]，Conv2d(32,64,3,2,1,bias=False) 的输出及参数量？
2. 三个 3×3、stride=1 的卷积理论感受野多大？
3. 为什么 1×1 卷积也能提取信息？

??? success "单元 01 · 参考答案"
    1. [4,64,40,40]，18432
    2. 7×7
    3. 对同一位置的通道信息进行学习得到的线性组合，配合激活可表达非线性。

---

## 单元 02 · BN、SiLU、残差连接与 Bottleneck

### 2.1 为什么仅堆叠卷积不够？

如果没有非线性，多个卷积（加 bias）仍然只是一个仿射映射。即使有许多层，也难以表达复杂的非线性分类边界。深层网络还面临梯度传播与数值尺度问题。因此 YOLO 的基本单元通常为 Conv → BN → SiLU。

### 2.2 Batch Normalization

BN 对每个输出通道分别统计一个 mini-batch 内的响应。在二维卷积中，统计范围包含 N、H、W 三个轴，不混合不同通道。

$$
\mu=\frac{1}{m}\sum_i x_i,\qquad \sigma^2=\frac{1}{m}\sum_i(x_i-\mu)^2
$$

$$
\hat{x}_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y_i=\gamma\hat{x}_i+\beta
$$

epsilon 防止除零；gamma、beta 可训练，使网络能恢复或调整响应的尺度与偏移。

例：某通道数据为 [1,3,5,7]，均值 4，方差 5，忽略 epsilon，标准化后约为 [-1.342,-0.447,0.447,1.342]。若 gamma=2、beta=1，输出就变为 [-1.684,0.106,1.894,3.684]。

训练时通常使用当前 batch 统计，并更新运行统计量；推理时使用累计的运行均值与方差。PyTorch 对运行方差的估计细节与训练归一化所用方差不同。小 batch 或分布变化可能使 BN 表现不稳定。`model.eval()` 会改变 BN 行为，但不会自动禁用梯度；`torch.no_grad()` 才控制梯度记录。

推理时可把 BN 合并到卷积中：令 a=gamma/sqrt(var+epsilon)，则每个输出通道 W'=aW，b'=a(b-mu)+beta。这里使用冻结的运行统计量。

### 2.3 SiLU 激活函数

$$
\operatorname{SiLU}(x)=x\sigma(x)=\frac{x}{1+e^{-x}}
$$

| x | ReLU(x) | SiLU(x) 约值 |
|---:|---:|---:|
| -2 | 0 | -0.238 |
| -1 | 0 | -0.269 |
| 0 | 0 | 0 |
| 1 | 1 | 0.731 |
| 2 | 2 | 1.762 |

SiLU 是平滑的非线性函数，允许部分负值通过，其导数为 sigmoid(x)+x sigmoid(x)(1-sigmoid(x))。它并不是保证优于 ReLU 的万能选择，效果依赖任务、训练和硬件。

### 2.4 残差连接（Residual Connection）

普通网络学习 y=F(x)，残差块学习 y=x+F(x)。如果最优变换接近恒等映射，只需让 F 接近零。梯度为：

$$
\frac{\partial y}{\partial x}=I+\frac{\partial F}{\partial x}
$$

恒等路径为梯度提供直接通路，但并不保证所有深层网络都不会梯度消失。

<figure id="pic-02-4" class="lesson-figure" markdown="1">

[![两种 ResNet 残差块并排，左侧捷径原样传递输入，右侧捷径包含一次一乘一卷积和批量规范化](images/02-residual.svg)](images/02-residual.svg)

<figcaption markdown="1">[图 02-4](#figures) · 恒等捷径与投影捷径。</figcaption>
</figure>

这张图要**从下往上**读。先沿两侧绕行的箭头走到圆圈加号。左图把输入直接送到加号，右图先用 $1\times1$ 卷积调整通道数，必要时还可以改变步幅。右图若把投影记作 $P$，加法节点输出为 $P(x)+F(x)$。上面的梯度公式对应左图的加法节点，若再经过图顶的 ReLU，反传还要乘上该激活的导数。下一节会看到 YOLO 的简化示例怎样决定是否保留捷径。

??? note "用文字对照恒等捷径的两条路径"

    ```text
    x ───────────────────┐
    │                     │
    └─ Conv → Conv → F(x) ├─ Add → y
                          │
    ```

逐元素相加要求形状兼容，通常残差两支形状完全一致；若通道或空间尺寸变化，需要投影或取消 shortcut。Add 与 Concat 不一样：Add 保持通道数，Concat 增加通道数。

### 2.5 Bottleneck

Bottleneck 是一类在内部控制通道数、再进行特征变换的模块。经典 ResNet 常用 1×1、3×3、1×1；YOLOv8 C2f 内部的 Bottleneck 常用两次 3×3 卷积，并按配置决定是否启用残差。不要把二者视为完全相同的结构。

```python
import torch
from torch import nn

class Conv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c1,c2,k,s,k//2,bias=False),
                                 nn.BatchNorm2d(c2), nn.SiLU())
    def forward(self,x):
        return self.net(x)

class Bottleneck(nn.Module):
    def __init__(self,c1,c2,shortcut=True,e=0.5):
        super().__init__()
        c = int(c2*e)
        self.cv1 = Conv(c1,c,3)
        self.cv2 = Conv(c,c2,3)
        self.add = shortcut and c1 == c2
    def forward(self,x):
        y = self.cv2(self.cv1(x))
        return x+y if self.add else y

x = torch.randn(2,64,40,40)
m = Bottleneck(64,64)
print(m(x).shape)
```

这是教学实现，使用常见的奇数卷积核和默认 dilation=1，不是完整的 Ultralytics 模块。残差分支是否可相加由形状决定；源码还支持分组卷积等选项。

### 2.6 自测

1. Conv 后紧接 BN 时，为什么常设 bias=False？
2. BN 的 train 与 eval 有何区别？
3. 输入 64 通道，输出 128 通道时，能否直接做残差相加？

??? success "单元 02 · 参考答案"
    1. BN 会消除训练 batch 中的常量偏移，且 beta 可学习偏移
    2. 当前 batch 统计与运行统计的区别
    3. 不能直接相加，需投影或不使用 shortcut。

---

## 单元 03 · CSPNet、C2f、SPPF：深入 Backbone

### 3.1 CSP 的动机

Cross Stage Partial Network 的思想是把特征流分成不同路径：一部分经过较深的变换，另一部分较短地传递，随后融合。目标是降低冗余计算并改善特征和梯度的流动。C2f 是 YOLOv8 中具有这种部分特征流思想的具体模块，不等同于原始 CSPNet。

### 3.2 C2f 的数据流

假设输入 [B,128,80,80]，输出 128 通道，内部扩展比例 e=0.5，Bottleneck 重复 n=3。

```text
输入 128ch
  ↓ 1×1 Conv → 128ch
  ↓ 按通道分成两份
  a:64ch     b:64ch → m1:64ch → m2:64ch → m3:64ch
     └─────────┴──────────┴───────────┴──────────┘
                        Concat 320ch
                              ↓ 1×1 Conv
                         输出 128ch
```

第一份 a 和第二份 b 都保留。每一个 Bottleneck 的输出也加入最终拼接。不同深度的变换结果都能被最后的 1×1 卷积重新组合。

一般而言内部通道 c=int(c2×e)，第一层输出 2c，拼接后通道为 (2+n)c，最后映射到 c2。空间尺寸通常保持不变。

对上例，忽略 BN 和 bias，若内部 Bottleneck 使用两个 64→64 的 3×3 卷积，参数量为：

- 第一层：128×128=16384。
- 三个 Bottleneck：3×2×64×64×9=221184。
- 最后层：320×128=40960。
- 合计：278528。

n 越大，变换深度和拼接宽度越大，通常也需要更多计算与显存。不能只根据梯度路径数量推断准确率一定提高。

### 3.3 教学实现

沿用单元 02 的 Conv、Bottleneck：

```python
class C2f(nn.Module):
    def __init__(self,c1,c2,n=1,shortcut=False,e=0.5):
        super().__init__()
        c = int(c2*e)
        self.cv1 = Conv(c1,2*c,1)
        self.m = nn.ModuleList(Bottleneck(c,c,shortcut,e=1.0)
                               for _ in range(n))
        self.cv2 = Conv((2+n)*c,c2,1)
    def forward(self,x):
        parts = list(self.cv1(x).chunk(2,dim=1))
        for m in self.m:
            parts.append(m(parts[-1]))
        return self.cv2(torch.cat(parts,dim=1))

print(C2f(128,128,3)(torch.randn(2,128,80,80)).shape)
```

ModuleList 用于注册重复模块的参数；普通 Python list 存放模块时不会自动注册它们。`chunk(2,dim=1)` 沿通道划分，`cat(...,dim=1)` 沿通道拼接。不要误用 batch 轴。

### 3.4 SPPF：快速空间金字塔池化

目标检测不仅需要局部细节，也需要较大范围的上下文。SPPF 在低分辨率特征图上串行执行三次 5×5、stride=1、padding=2 的最大池化。

```text
输入 → 1×1 Conv → z0 → MaxPool5 → z1 → MaxPool5 → z2 → MaxPool5 → z3
                    └─────────────┴────────────────┴────────────────┘
                                  Concat → 1×1 Conv
```

连续池化相对于 z0 的理论窗口尺寸分别为 5、9、13。它以较小窗口串行计算得到多种上下文范围，空间尺寸保持不变。这里不是对原图裁剪，也不是生成不同尺寸的输出图。

若输入 [B,256,20,20]，第一层压缩到 128 通道，那么四份特征拼接后为 [B,512,20,20]，最后可映射回 256 通道。

```python
class SPPF(nn.Module):
    def __init__(self,c1,c2,k=5):
        super().__init__()
        c = c1//2
        self.cv1 = Conv(c1,c,1)
        self.pool = nn.MaxPool2d(k,1,k//2)
        self.cv2 = Conv(4*c,c2,1)
    def forward(self,x):
        a = self.cv1(x)
        b = self.pool(a)
        c = self.pool(b)
        d = self.pool(c)
        return self.cv2(torch.cat([a,b,c,d],1))
```

最大池化并不产生新的可学习权重；它让局部强响应在更宽范围传播，后续卷积决定如何利用不同范围的特征。

### 3.5 Backbone 如何串联？

以不考虑宽度缩放的示意结构为例：

| 阶段 | 操作 | 空间尺寸 | 通道示意 |
|---|---|---|---:|
| 输入 | RGB | 640×640 | 3 |
| P1 | Conv s2 | 320×320 | 64 |
| P2 | Conv s2 + C2f | 160×160 | 128 |
| P3 | Conv s2 + C2f | 80×80 | 256 |
| P4 | Conv s2 + C2f | 40×40 | 512 |
| P5 | Conv s2 + C2f + SPPF | 20×20 | 1024 |

实际 n/s/m/l/x 模型使用不同深度、宽度与最大通道限制。P3、P4、P5 是之后 Neck 使用的多尺度特征，并不是三个独立模型。

### 3.6 自测

1. C2f 输出 256 通道，e=0.5，n=4，拼接后多少通道？
2. SPPF 的三次池化为什么等效覆盖 5、9、13？
3. 为什么 SPPF 不能代替 FPN？

??? success "单元 03 · 参考答案"
    1. (2+4)×128=768
    2. 每次 stride=1 的 5 核增加 4 个位置
    3. SPPF 在同一空间分辨率上汇聚上下文，FPN 在不同分辨率层之间交换信息。

---

## 单元 04 · Neck：Upsample、Concat、FPN、PAN

### 4.1 上采样到底做了什么？

最近邻上采样把每个数复制到邻近位置。输入 [[1,2],[3,4]] 放大两倍会得到：

```text
1 1 2 2
1 1 2 2
3 3 4 4
3 3 4 4
```

它不会凭空恢复下采样时丢失的细节。双线性插值则按相邻值加权计算，通常更平滑。两者通常无可学习参数。

```python
import torch.nn.functional as F
x = torch.tensor([[[[1.,2.],[3.,4.]]]])
print(F.interpolate(x,scale_factor=2,mode='nearest'))
print(F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False))
```

### 4.2 Concat 与 Add

| 操作 | 输入 | 输出 | 特点 |
|---|---|---|---|
| Concat | [B,128,40,40] 与 [B,256,40,40] | [B,384,40,40] | 保留两支特征，后续学习融合 |
| Add | 两个 [B,128,40,40] | [B,128,40,40] | 直接叠加，通道不变 |

拼接要求非拼接轴尺寸一致。简单拼接只汇集信息，不保证已经有效融合，因此 YOLO 常在 Concat 后使用 C2f。

### 4.3 FPN 自顶向下路径

深层特征具有较强语义，浅层特征保留更多空间信息。FPN 通过上采样将深层信息传播到高分辨率层。原始 FPN 常采用横向 1×1 卷积和 Add；YOLOv8 使用类似的金字塔思想，但用 Concat 与 C2f 实现融合。

以 YOLOv8n 常见通道为例：Backbone P3=64、P4=128、P5=256。P5 上采样到 40×40，与 P4 拼接为 384 通道，再用 C2f 输出 128 通道，称 T4；T4 上采样到 80×80，与 P3 拼接为 192 通道，再输出 64 通道 T3。

### 4.4 PAN 风格自底向上路径

将融合后的 T3 通过 stride=2 卷积降到 40×40，再与 T4 融合，输出 N4；然后把 N4 降到 20×20，与 Backbone P5 融合，输出 N5。最终检测层使用 T3、N4、N5。

```text
Backbone P5 ──────────┬────────────────────────────┐
          ↓ Upsample  │                            │
Backbone P4 → Concat/C2f → T4 ─────────────┐       │
                           ↓ Upsample      │       │
Backbone P3 ─────────→ Concat/C2f → T3      │       │
                                    ↓ s2   │       │
                               Concat/C2f ←┘       │
                                    N4             │
                                    ↓ s2           │
                               Concat/C2f ←────────┘
                                    N5
Detect(T3,N4,N5)
```

| 步骤 | 空间 | 拼接前通道 | 拼接后 | C2f 输出 |
|---|---|---|---:|---:|
| Top-down 1 | 40×40 | 256+128 | 384 | 128 |
| Top-down 2 | 80×80 | 128+64 | 192 | 64 |
| Bottom-up 1 | 40×40 | 64+128 | 192 | 128 |
| Bottom-up 2 | 20×20 | 128+256 | 384 | 256 |

### 追踪一个地址，索引 1610 指向哪里 { #address }

取融合后的 T3，把每个通道的 $80\times80$ 平面按行铺开。第一行占位置 0 到 79，第二行从 80 开始。因此第 20 行第 10 列的**零基索引**为 $20\times80+10=1610$。将 T3、N4、N5 按此顺序拼接后，三个尺度分别从 0、6400、8000 开始。

同样是第 20 行第 10 列，在 N4 中的全局索引为 $6400+20\times40+10=7210$。N4 的步长是 16，映射到照片上的参考点变成 $(168,328)$，和 T3 的 $(84,164)$ 相差一倍。尺度决定一格有多大，拼接顺序决定去哪里找那一格。下个单元专看索引 1610。

细节丰富的高分辨率层通常更适合小目标，低分辨率层通常更适合大目标，但这不是硬编码的目标尺寸规则，训练分配与感受野也会影响实际预测。

### 4.5 一般时序特征的类比

对一维信号张量 [B,C,T]，Conv1d 可在时间轴上提取特征，下采样构造多时间尺度特征，上采样与通道拼接可以融合局部波形和长期上下文。需要额外注意时间对齐、边界填充和采样频率；如果任务要求实时因果预测，居中卷积可能引入未来信息。此处仅为通用信号处理类比，不假定与任何具体任务直接等价。

### 4.6 自测

1. 上采样之后的通道数会自动改变吗？
2. 为什么不能直接拼接 20×20 和 40×40 特征图？
3. FPN 与 PAN 的主要信息传递方向？

??? success "单元 04 · 参考答案"
    1. 常规插值不会
    2. 空间轴尺寸不同
    3. FPN 从低分辨率向高分辨率，PAN 风格路径反向进一步聚合。

---

## 单元 05 · Detection Head 与 Anchor-Free 解码

### 5.1 解耦检测头

经典 YOLOv8 将每一尺度输入分别送入分类与边界回归分支，通常由若干卷积与最后的 1×1 输出层构成。不同尺度有自己的预测模块，空间位置共享该尺度的卷积权重。分类分支强调语义，回归分支强调几何。解耦不代表完全独立：两者仍共享 Backbone 与 Neck，损失的梯度会在共享层汇合。

设类别数 C=3，离散回归 bin 数 R=16，则每个空间位置输出 3 个分类 logits 和 4×16=64 个回归 logits，总计 67。YOLOv8 经典检测头不另设一个独立 objectness 通道。

### 5.2 参考点与 stride

Anchor-Free 并非没有参考点。以 P3 为例，网格索引 (i,j)=(10,20)（x,y 顺序），参考点通常是 (10.5,20.5)；stride=8，映射到输入图像为 (84,164)。参考点是网格位置，而不是人工预设宽高的锚框。

预测边界距离通常以特征图单位表示。假设解码得到 (l,t,r,b)=(2,3,4,1)，则特征图坐标下的边界框为：

$$
(x_1,y_1,x_2,y_2)=(10.5-2,20.5-3,10.5+4,20.5+1)
$$

乘以 stride 后得到输入图像坐标 (68,140,116,172)。中心为 (92,156)，宽高为 (48,32)。如果前处理使用 letterbox，最终还需去除 padding 并除以缩放比例，才能映射回原始图像。

把这一步单独测试很划算。直接用已知距离喂给解码函数，连输入图坐标都错了，就先核对 $x,y$、步长和距离顺序。输入图坐标正确、画回原图却偏了，再检查[补边和缩放的逆变换](14_图像预处理_坐标变换与软件接口.md#restore)。模型权重在这两个测试中都可以保持不动。

### 5.3 DFL 解码的张量计算

对于每条边，R 个 logits 沿 bin 轴进行 Softmax；再计算概率加权平均值。注意分类分支使用 sigmoid，而不是沿所有类别做 softmax。

$$
p_k=\frac{e^{z_k}}{\sum_{j=0}^{R-1}e^{z_j}},\qquad d=\sum_{k=0}^{R-1}kp_k
$$

这里 $z_k$ 是模型在第 $k$ 档输出的原始数值，取指数后全为正，再除以总和就得到总和为 1 的权重。举一个缩小的例子，三档取值为 0、1、2，原始数值分别为 $0,0,\ln 2$，指数就是 $1,1,2$。归一化后取期望，得到 $0/4+1/4+4/4=1.25$ 格。如果直接挑最大的一档，得到的是 2 格。在步长 8 的尺度上，同一条边会相差 6 个像素。

下面用 Python 标准库把索引 1610 还原为 A。为单独验证最后一步，直接给出归一化后的教学分布，每条边在相邻两侧等距放置一半权重。真实网络使用 16 档 logits 和 Softmax，下一段 PyTorch 代码再演示批量计算。

```python
index, stride = 1610, 8
row, col = divmod(index, 80)  # 仅适用于这一例的第一个尺度
x, y = col + 0.5, row + 0.5
bins = [(1, 3), (2, 4), (3, 5), (0, 2)]
left, top, right, bottom = [(a + b) / 2 for a, b in bins]
box = tuple(stride * v for v in (x-left, y-top, x+right, y+bottom))
assert box == (68, 140, 116, 172)
print(box)
```

??? question "每条边改成只在均值所在的一档放全部权重，训练时能区分两种分布吗？"
    坐标完全相同，任何只看解码框的损失都看不出差别。假设标注的左距刚好是 2 格，单元 06 中的 DFL 会考察第 2 档的概率。给第 1 和第 3 档各一半、给第 2 档零，期望虽然正确，负对数损失却趋于无穷。这就是分别监督分布和解码框的一个理由。这里用理想化的零概率来说明极限。

```python
import torch
B,A,R = 2,8400,16
logits = torch.randn(B,A,4*R)
dist = logits.reshape(B,A,4,R).softmax(dim=-1)
bins = torch.arange(R,dtype=dist.dtype,device=dist.device)
ltrb = (dist*bins).sum(dim=-1)  # [B,A,4]
points = torch.rand(A,2)
xyxy = torch.cat([points-ltrb[...,:2],points+ltrb[...,2:]],-1)
print(xyxy.shape)
```

这里用随机点演示张量运算；真实参考点来自各尺度网格，并按对应 stride 转换。DFL 解码可微，训练时 CIoU 梯度可经期望传播回所有 bins。

### 5.4 从三尺度到输出张量

| 尺度 | 原始输出（C=80） | 展平后 |
|---|---|---|
| P3 | [B,144,80,80] | [B,144,6400] |
| P4 | [B,144,40,40] | [B,144,1600] |
| P5 | [B,144,20,20] | [B,144,400] |

拼接预测位置轴后为 [B,144,8400]。解码后为 [B,84,8400] 的一种典型推理表示。具体源码可能使用字典、转置后的表示或不同返回值；要区分内部张量与外部 API。回归输出可表示 xywh 或 xyxy，取决于解码接口。

在 [v8.3.107 的 Detect](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/nn/modules/head.py) 普通检测推理路径中，原始张量先放 64 个回归值，再放 80 个分类值。读 `x_cat[0, :64, 1610]` 时才取出了 A 对应位置的四组原始距离分数。解码后前四个数默认是中心及宽高，即 `(92, 156, 48, 32)`。[NMS 前的坐标转换](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/utils/ops.py)才得到角点 `(68, 140, 116, 172)`。两组数指向同一个框。这里的数值是手算示例，源码决定的是字段顺序。

### 5.5 NMS 再理解

先剔除低分候选，再依置信度从高到低选择框；对同类别的剩余框，若其与选中框 IoU 超阈值则抑制，重复直到结束。类别无关 NMS 是另一种配置。分数阈值决定低置信度是否保留；IoU 阈值决定重叠多少才视为重复。它们不是同一个阈值。密集目标场景中过强 NMS 也可能误删真实相邻目标。

### 5.6 自测

1. C=5、R=16 时每个位置原始输出多少维？
2. stride=16 的参考点 (5.5,8.5)，距离 (1,2,3,4)，原输入坐标框？
3. 为什么不能对 64 个回归 logits 整体做一次 softmax？

??? success "单元 05 · 参考答案"
    1. 69
    2. (72,104,136,200)
    3. 四个距离各自需要一个归一化分布，必须分别沿各自 bin 轴归一化。

---

## 单元 06 · 训练机制：BCE、CIoU、DFL 与标签分配

### 6.1 从监督学习到梯度

训练的目的不是让某一个 batch 的损失变小就结束，而是学习能够泛化的参数。一次训练迭代：清除梯度 → 前向预测 → 标签分配 → 损失计算 → backward → optimizer.step。最基础的梯度下降为：

$$
\theta_{new}=\theta_{old}-\eta\nabla_\theta L
$$

学习率 eta 决定步长。梯度是局部变化方向，不是最终答案。AdamW、SGD momentum 等优化器还会利用历史梯度等信息。反向传播通过链式法则计算参数对损失的影响。

### 6.2 BCE 与 logits

概率 p= sigmoid(z)，BCE 为：

$$
L=-y\log p-(1-y)\log(1-p)
$$

对 logit z 的导数为 p-y。这使梯度具有直观含义：如果 y=1、p=0.2，则梯度=-0.8，梯度下降会增加 z；如果 y=0、p=0.9，则梯度=0.9，更新会倾向减小 z。

```python
import torch
import torch.nn.functional as F
z = torch.tensor([0.0,2.0,-2.0],requires_grad=True)
y = torch.tensor([1.,0.,0.])
loss = F.binary_cross_entropy_with_logits(z,y,reduction='sum')
loss.backward()
print(z.sigmoid(),z.grad)
```

`BCEWithLogitsLoss` 接受原始 logits，内部以数值稳定的方式计算，不要先手动 sigmoid 再传入。与普通互斥多分类 CrossEntropyLoss 不同，BCE 对各类独立计算。YOLOv8 的分配器会生成质量相关软标签，取值不局限于 0/1；此时分类分数也不应无条件当作校准后的类别概率。

### 6.3 IoU 与 CIoU

设真实框 (0,0,10,10)，预测框 (2,0,12,10)。交集面积 80，并集 120，IoU=2/3。中心距离平方为 4，最小外接矩形对角线平方为 12²+10²=244，宽高比相同。

$$
L_{CIoU}=1-IoU+\frac{\rho^2}{c^2}+\alpha v
$$

$$
v=\frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}}-\arctan\frac{w}{h}\right)^2
$$

$$
\alpha=\frac{v}{1-IoU+v}
$$

例中 v=0，损失约 0.3497。IoU 衡量重叠，中心项即使在两个框无重叠时也可提供几何优化方向，宽高比项约束形状。实际实现加 epsilon 避免除零，CIoU 不是始终限制在 [0,1] 的损失。

### 6.4 DFL 的训练目标

真实距离 d=5.3，左右邻接整数 a=5、b=6，目标权重为 0.7 与 0.3。对两个相邻 bin 的负对数概率加权：

$$
L_{DFL}=-(b-d)\log p_a-(d-a)\log p_b
$$

它可以视作对一个仅在两个相邻 bin 有非零权重的软标签做交叉熵。最优分布的期望为真实距离，但最小交叉熵未必为零。所有 bin 都参与 softmax，因此即便目标只涉及相邻两个 bin，其他 bin 的 logits 也会获得梯度。

```python
import torch
import torch.nn.functional as F
R = 16
z = torch.randn(3,R,requires_grad=True)
target = torch.tensor([5.3,1.0,9.7]).clamp(0,R-1-0.01)
a = target.floor().long()
b = a+1
wa = b-target
wb = target-a
loss = (wa*F.cross_entropy(z,a,reduction='none') +
        wb*F.cross_entropy(z,b,reduction='none')).mean()
loss.backward()
print(loss.item(), z.grad.shape)
```

真实实现还包含四条边、正样本权重、归一化等。距离超出 bin 支持范围时需按实现裁剪，因此多尺度 stride 对距离范围很重要。DFL 的分布并不自动构成可靠的不确定性估计。

### 6.5 Task-Aligned Assigner：监督信号给谁？

对 8400 个候选与少量真实框，不能让所有位置都学习同一个框。经典 YOLOv8 用 Task-Aligned Assigner 根据位置、分类分数与定位质量进行动态分配。理解下面的逻辑比记住源码的每一个细节更重要：

1. 找出真实框内部等符合规则的参考点候选。
2. 对每个 GT 计算其真实类别对应的预测分数 s 和定位质量 u。
3. 计算对齐指标 $t=s^\alpha u^\beta$。
4. 从合格候选中选择 Top-K，并处理同一位置匹配多个 GT 的冲突。
5. 生成前景掩码、目标框、类别及质量相关软分数。

常见 YOLOv8 配置 alpha=0.5、beta=6、Top-K=10，但具体版本可改变。u 是实现中的重叠质量，典型实现使用截断为非负的 CIoU。以下用正的质量数值演示，不代表完整源码：

| 候选 | s | u | t 约值 |
|---|---:|---:|---:|
| A | 0.90 | 0.40 | 0.00389 |
| B | 0.60 | 0.80 | 0.20306 |
| C | 0.80 | 0.65 | 0.06745 |

即使 A 分类分数最高，其定位质量太低，综合排序也会下降。该机制让分类与定位相互对齐。实际软目标还会按 GT 的对齐指标与重叠质量归一化，冲突处理也不是简单选择最高分类分数。

标签分配一般不参与梯度反传（使用 detach/no_grad），但根据每次当前模型的预测重新决定监督关系。网络改变 → 分配改变 → 损失改变。这与固定标签的普通分类任务不同。

### 6.6 联合损失

$$
L=\lambda_{box}L_{box}+\lambda_{cls}L_{cls}+\lambda_{dfl}L_{dfl}
$$

分类损失覆盖候选位置，未分配位置通常对应全零类别目标；框损失和 DFL 主要对前景位置计算，并受分配质量权重和归一化影响。没有真实目标的图片仍可以提供负样本分类监督。各项原始量纲和规模不同，不能仅比较 loss 数字大小判断谁更重要。经典 Ultralytics 配置常见权重 7.5、0.5、1.5，实验应核对实际版本与训练参数，而不是把它们视为定律。

### 6.7 自测

1. BCE 中预测概率 0.8，软标签 0.6，logit 梯度是多少？
2. d=7.25 的 DFL 目标分布？
3. 为什么分类最高的候选不一定被选为正样本？
4. DFL 和 CIoU 的作用为何不重复？

??? success "单元 06 · 参考答案"
    1. 0.2
    2. bin7 权重 0.75，bin8 权重 0.25
    3. 还考虑位置和定位质量
    4. DFL 监督单边距离分布，CIoU 监督整体解码框几何。

---

## 单元 07 · 如何评价检测模型：Precision、Recall、AP、mAP

### 7.1 TP、FP、FN 的定义

目标检测通常要求类别正确且预测框与未匹配的 GT 达到指定 IoU 阈值，才算 TP。错类、定位不足、重复检测可能算 FP；没有被正确匹配的 GT 算 FN。具体评估还会处理 crowd、ignore 等特殊标注。检测任务没有像普通分类那样容易枚举的 TN。

$$
Precision=\frac{TP}{TP+FP},\qquad Recall=\frac{TP}{TP+FN}
$$

例如有 10 个真实目标，模型输出 8 个框，其中 6 个正确，则 TP=6、FP=2、FN=4。Precision=0.75，Recall=0.6。

$$
F1=\frac{2PR}{P+R}
$$

F1 约 0.667。高 precision 表明预测中正确比例高，高 recall 表明真实目标被覆盖的比例高。两者不是同一个概念。

### 7.2 置信度阈值与 PR 曲线

降低置信度阈值通常保留更多框，召回率不下降，但精确率未必严格单调。将全数据集内某类别预测按分数从高到低排序，依次纳入统计：

| 排名 | 分数 | 是否 TP | 累计 TP | 累计 FP | P | R（GT=3） |
|---:|---:|---|---:|---:|---:|---:|
| 1 | .95 | 是 | 1 | 0 | 1.00 | .333 |
| 2 | .90 | 否 | 1 | 1 | .50 | .333 |
| 3 | .80 | 是 | 2 | 1 | .667 | .667 |
| 4 | .60 | 否 | 2 | 2 | .50 | .667 |
| 5 | .40 | 是 | 3 | 2 | .60 | 1.00 |

每个真实目标最多被匹配一次，重复框即使 IoU 足够也不能重复记 TP。

### 7.3 AP 的计算

AP 衡量一个类别在不同召回率下的精确率表现。常用插值精确率定义为：

$$
p_{interp}(r)=\max_{\tilde r\ge r}p(\tilde r)
$$

$$
AP=\int_0^1p_{interp}(r)\,dr
$$

在上例，用连续阶梯积分演示：三个等宽召回区间的插值精确率分别为 1、2/3、3/5，因此 AP 约为 0.756。COCO 官方采用 101 个召回采样点并处理特殊评估规则，Ultralytics 内置实现的积分细节也可能不同，数值不必与这个教学手算完全一致。

### 7.4 mAP 与 IoU 阈值

| 指标 | 含义 |
|---|---|
| AP50 | 某类别在 IoU=0.50 下的 AP |
| mAP50 | 对类别 AP50 求平均 |
| mAP50-95 | 对类别及 0.50、0.55、…、0.95 共十个 IoU 阈值的 AP 求平均 |

假设两个类别的 AP50 分别为 0.8、0.6，则 mAP50=0.7。高 IoU 阈值要求更精细的定位，所以 mAP50-95 通常低于 mAP50。如果二者差距很大，可能存在定位不精细，但还需检查标注质量、目标大小等因素。

### 7.5 如何诊断实验

| 现象 | 可检查的因素（并非唯一原因） |
|---|---|
| 训练 loss 降低，验证 mAP 不升 | 过拟合、标签噪声、数据分布差异 |
| Recall 低 | 阈值过高、漏检、小目标、数据覆盖不足 |
| Precision 低 | 背景误检、重复框、类别混淆 |
| mAP50 高而 mAP50-95 低 | 定位精度、标注边界一致性 |
| 验证很高，测试明显下降 | 数据泄漏、域偏移、测试样本差异 |

同时评估参数量、计算量、延迟与显存。FLOPs 是计算规模的近似，不等于真实延迟。测延迟时固定设备、输入尺寸、batch、精度模式，预热并同步 GPU；明确是否计入前后处理。

### 7.6 自测

1. 20 个 GT，预测 25 个框，18 个 TP，P、R？
2. 同一 GT 被三个高 IoU 同类框预测，通常有几个 TP？
3. mAP50-95 是否表示置信度阈值从 0.50 到 0.95？

??? success "单元 07 · 参考答案"
    1. P=18/25=0.72，R=18/20=0.9
    2. 一个
    3. 不是，它指匹配时使用的 IoU 阈值。

---

## 单元 08 · 源码阅读、YAML 与消融实验

### 8.1 建立学习环境

在一个新的练习目录里建立独立 Python 虚拟环境，和知识库的构建环境分开。下面的 Windows PowerShell 示例固定了讲义引用的 Ultralytics 版本。小型前向实验只需 CPU。首次安装依赖需要网络。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.8.0" "torchvision==0.23.0" "ultralytics==8.3.107" "numpy==1.26.4"
.\.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
```

不要假定安装的最新版源码与最初 YOLOv8 发布时完全相同。记录 `torch.__version__`、`ultralytics.__version__`，实验固定版本。

### 8.2 第一次观察真实模型

```python
import torch, ultralytics
from ultralytics import YOLO
print(torch.__version__, ultralytics.__version__)
yolo = YOLO('yolov8n.yaml')  # 从配置构建随机初始化模型
net = yolo.model
print(net)
net.eval()
with torch.no_grad():
    out = net(torch.zeros(1,3,640,640))
print(type(out))
```

`yolov8n.yaml` 构建网络结构，不代表已有检测能力；预训练权重常用 `yolov8n.pt`，首次使用可能联网下载。随机输入只用于检查张量形状。不同版本的 forward 返回值可能不同，不要盲目写 `out.shape`。

### 8.3 YAML 是网络的结构说明书

每行基本形式 `[from, repeats, module, args]`。from=-1 表示上一层；正索引表示前面某层；列表表示多路输入。repeats 会受 depth multiplier 影响，通道会受 width multiplier 和最大通道数影响。

下面是经典 YOLOv8 路径的教学索引表（实际 YAML 请以安装版本为准）。

| 索引 | from | 模块 | 输出空间（输入640） |
|---:|---|---|---|
| 0 | -1 | Conv s2 | 320 |
| 1 | -1 | Conv s2 | 160 |
| 2 | -1 | C2f | 160 |
| 3 | -1 | Conv s2 | 80 |
| 4 | -1 | C2f | 80 |
| 5 | -1 | Conv s2 | 40 |
| 6 | -1 | C2f | 40 |
| 7 | -1 | Conv s2 | 20 |
| 8 | -1 | C2f | 20 |
| 9 | -1 | SPPF | 20 |
| 10 | -1 | Upsample | 40 |
| 11 | [-1,6] | Concat | 40 |
| 12 | -1 | C2f | 40 |
| 13 | -1 | Upsample | 80 |
| 14 | [-1,4] | Concat | 80 |
| 15 | -1 | C2f | 80 |
| 16 | -1 | Conv s2 | 40 |
| 17 | [-1,12] | Concat | 40 |
| 18 | -1 | C2f | 40 |
| 19 | -1 | Conv s2 | 20 |
| 20 | [-1,9] | Concat | 20 |
| 21 | -1 | C2f | 20 |
| 22 | [15,18,21] | Detect | 三尺度 |

例如 `[-1, 1, Conv, [64, 3, 2]]` 中 args 表示目标通道、核大小、步长，输入通道由模型解析器推断。YOLOv8n 常见 width=0.25、depth=0.33，所以 64 的名义通道数可能变为 16，重复 3 次可能变为 1 次。不要把 YAML 的 repeats 直接当作实际展开后的模块数量。

### 8.4 使用 forward hook 观察真实数据流

```python
import torch
from ultralytics import YOLO
net = YOLO('yolov8n.yaml').model.eval()

def describe(x):
    if isinstance(x,torch.Tensor): return tuple(x.shape)
    if isinstance(x,(tuple,list)): return [describe(v) for v in x]
    if isinstance(x,dict): return {k:describe(v) for k,v in x.items()}
    return type(x).__name__

def hook(name):
    def show(module,args,out):
        print(name,module.__class__.__name__,describe(out))
    return show

handles = [m.register_forward_hook(hook(i)) for i,m in enumerate(net.model)]
try:
    with torch.no_grad(): net(torch.zeros(1,3,640,640))
finally:
    for h in handles: h.remove()
```

建议把输出逐层抄进自己的形状表，尤其关注第 4、6、9、15、18、21 层。Hook 只观察，不应在此处修改输出。也可用 `inspect.getfile(type(net))` 找到安装包中的真实源码。

### 8.5 阅读源码的顺序

| 文件（相对 ultralytics 包） | 查找对象 | 阅读问题 |
|---|---|---|
| cfg/models/v8/yolov8.yaml | backbone/head | 哪些层连接到哪些层？ |
| nn/tasks.py | parse_model、DetectionModel | YAML 如何转成实际模块？ |
| nn/modules/conv.py | Conv、Concat | 张量如何变换？ |
| nn/modules/block.py | Bottleneck、C2f、SPPF、DFL | 各模块的 forward 做什么？ |
| nn/modules/head.py | Detect | 分类与回归如何组织，训练与推理有何区别？ |
| utils/tal.py | TaskAlignedAssigner、make_anchors、dist2bbox | 如何构造参考点、分配标签与解码？ |
| utils/loss.py | v8DetectionLoss、BboxLoss | 目标怎样进入损失计算？ |
| utils/metrics.py | bbox_iou、ap_per_class 等 | 指标如何实现？ |

先读 forward，再读 init 中层的定义，然后追踪调用者与输入输出。不要从整个仓库的第一行开始阅读。当前版本路径和类名可能迁移，可在 IDE 全局搜索。

### 8.6 最小 PyTorch 训练实验

先训练一个非常小的普通图像分类模型，理解训练循环，再运行完整检测。下面用人工生成的两类图像：竖条和横条。数据是教学用合成样本，不代表真实检测能力。

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader

def make_data(n,seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n,1,16,16,generator=g)*0.2
    y = torch.randint(0,2,(n,),generator=g)
    for i in range(n):
        p = int(torch.randint(2,12,(1,),generator=g).item())
        if y[i] == 0: x[i,0,:,p:p+2] += 1
        else: x[i,0,p:p+2,:] += 1
    return TensorDataset(x,y)

torch.manual_seed(42)
train = DataLoader(make_data(256,1),batch_size=32,shuffle=True)
val = DataLoader(make_data(128,2),batch_size=32)
model = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),
                      nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(16,2))
opt = torch.optim.AdamW(model.parameters(),lr=0.003)
criterion = nn.CrossEntropyLoss()
for epoch in range(15):
    model.train()
    total = 0
    for x,y in train:
        opt.zero_grad()
        loss = criterion(model(x),y)
        loss.backward()
        opt.step()
        total += loss.item()*len(y)
    model.eval()
    correct = count = 0
    with torch.no_grad():
        for x,y in val:
            correct += (model(x).argmax(1)==y).sum().item()
            count += len(y)
    print(epoch,total/len(train.dataset),correct/count)
```

这里使用互斥分类的 CrossEntropyLoss，而非 YOLO 检测 BCE。尝试去掉 SiLU 或改变卷积核，观察现象。不要把单次随机实验直接当成普遍结论。

### 8.7 运行完整 YOLO 检测训练

数据目录可采用以下形式：

```text
dataset/
  images/train/
  images/val/
  labels/train/
  labels/val/
  data.yaml
```

每个图像的标签文件包含每行 `class_id x_center y_center width height`（归一化坐标）。类别索引从 0 开始。`data.yaml` 示例：

```yaml
path: /absolute/path/to/dataset
train: images/train
val: images/val
names:
  0: cat
  1: dog
```

```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='data.yaml', epochs=20, imgsz=640, batch=8, seed=42)
metrics = model.val(data='data.yaml')
print(metrics.box.map,metrics.box.map50)
```

这是 API 示例，数据和权重需自行准备，batch 根据显存调整。训练轮数 20 仅供练习。真实实验应保留独立测试集，避免对测试集反复调参。针对连续采集或视频帧，按原始来源/序列分组切分，避免相邻高度相似样本泄漏。

### 8.8 从修改一个模块开始

优先选可解释、形状不变的修改。例如复制原 YAML，在某一现有 C2f 层调整 repeats，检查解析后的实际深度是否变化。不要直接编辑安装包原文件；保存新配置，记录 Git diff。修改后按顺序验证：

- 构造模型能否成功，输入输出通道是否匹配。
- 随机输入能否前向传播，输出尺度是否正确。
- 小 batch 能否反向传播，loss 与梯度是否有限。
- 小数据能否过拟合，用于发现监督或实现错误。
- 正式验证集结果是否改善，额外代价如何。

新增自定义类时，不仅需要实现 nn.Module，还可能需要在模块导出、解析器和导入处注册，特别是通道推断与 repeats 的处理。具体改法依赖安装版本。不要通过随意修改 YAML 参数让代码勉强运行而忽略含义。

### 8.9 消融实验的基本科学方法

假设提出一个模块，希望改善一般图像检测中的多尺度特征表达。先提出可检验假设：改动某一部分会改善某类样本表现，并可能增加计算量。对照实验需要尽可能隔离变量。

| 实验 | 结构 | mAP50-95 | 参数量 | 延迟 | 目的 |
|---|---|---|---|---|---|
| A | 原始 baseline | 待测 | 待测 | 待测 | 建立参照 |
| B | 仅改模块一 | 待测 | 待测 | 待测 | 测模块一贡献 |
| C | 仅改模块二 | 待测 | 待测 | 待测 | 测模块二贡献 |
| D | 同时改两者 | 待测 | 待测 | 待测 | 检查联合效果 |

固定数据划分、输入大小、训练策略、随机种子集合、预训练条件与评估流程。若新旧结构的预训练加载比例不同，必须记录，因为它会形成混杂因素。建议多个种子报告均值与标准差，并保留逐次结果。消融不是只展示表现最好的那次实验。

若 B 提高 0.2 个百分点但不同种子波动为 0.5 个百分点，则尚不足以断言改进稳定有效。还应检查类别/目标尺度分组表现，明确提升来自什么，并记录失败结果。性能下降同样可以帮助理解设计假设。

### 8.10 自测

1. YAML 中 `[[ -1, 6 ], 1, Concat, [1]]` 表示什么？
2. 为什么修改模块后先跑随机输入与小 batch？
3. 为什么比较结构时需要控制预训练、数据划分和随机种子？

??? success "单元 08 · 参考答案"
    1. 拼接上一层和第 6 层，沿通道维
    2. 低成本发现形状、梯度与数值问题
    3. 隔离结构因素，避免把训练条件差异误认为结构改进。

---

## 综合复习与结业任务

### A. 不看笔记画出完整架构

```text
图像 → Backbone (Conv / C2f / SPPF)
     → Neck (top-down + bottom-up)
     → 三尺度 Detect (分类 logits + 距离分布 logits)
     → 解码
     → 训练：TAL → BCE + CIoU + DFL → 梯度更新
     → 推理：分数筛选 → NMS → 结果
```

要求独立解释每个箭头的输入、输出和设计原因，而不只是记模块名称。

### B. 综合手算题

输入 320×320、类别 5、R=16，三个检测尺度 stride 为 8、16、32。求候选总数、原始预测总形状和解码后总形状（batch=2）。

??? success "综合手算题 · 参考答案"
    40×40+20×20+10×10=2100；原始 [2,69,2100]；典型解码 [2,9,2100]。如果一张原图经过缩放与填充，预测框要反向映射才能与原图对齐。

### C. 最终实践清单

- [ ] 手算卷积尺寸、参数量与感受野。
- [ ] 运行 Conv、Bottleneck、C2f、SPPF 教学代码并记录形状。
- [ ] 不看答案解释 FPN 与 PAN 的区别。
- [ ] 手算参考点边界框解码、BCE、DFL、CIoU 示例。
- [ ] 解释 TAL 与 DETR 一对一匹配的区别。
- [ ] 用 TP/FP/FN 计算 P、R，理解 AP 的积分意义。
- [ ] 使用 hook 对真实 YOLOv8n 逐层记录张量形状。
- [ ] 阅读一次 YAML 与 Detect.forward，并记录安装版本。
- [ ] 跑通最小训练循环，独立设计一组控制变量的消融实验。

完成后可将难以理解的公式、代码报错、你的架构草图或实验观察集中记录，再进行针对性讨论。

---

## 参考资料与范围说明

以上推演按 Ultralytics v8.3.107 的普通检测路径核对。排查自己安装的版本时，可以从下面四处逐段验证。

- [YOLOv8 网络配置](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/cfg/models/v8/yolov8.yaml)给出检测头实际接入的三层。
- [模型解析函数](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/nn/tasks.py)说明深度、宽度系数如何生效。
- [参考点与标签分配](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/utils/tal.py)给出网格偏移和正样本选择逻辑。
- [检测损失源码](https://github.com/ultralytics/ultralytics/blob/v8.3.107/ultralytics/utils/loss.py)连接分配结果、分类、框回归和 DFL。

进一步可阅读的经典论文：ResNet（Deep Residual Learning for Image Recognition）、CSPNet（A New Backbone that can Enhance Learning Capability of CNN）、FPN（Feature Pyramid Networks for Object Detection）、PANet（Path Aggregation Network for Instance Segmentation）、Generalized Focal Loss（DFL）、TOOD（Task-aligned One-stage Object Detection）、DETR（End-to-End Object Detection with Transformers）。它们是扩展阅读，不要求先读完才开始实践。

本讲的简化模块按单元顺序运行，C2f 和 SPPF 沿用前面的 Conv 定义。用 Python 3.12、PyTorch 2.8.0 CPU、Ultralytics 8.3.107 运行 8.4 节的前向钩子，层 15、18、21 的通道数依次为 64、128、256，三层空间尺寸依次为 $80^2$、$40^2$、$20^2$。解码后的第一项张量形状为 `[1,84,8400]`。这项检查验证了张量路径。8.6 节的合成条纹训练也可单独运行。8.7 节需要真实数据和权重，本讲没有重训检测器。

## 插图来源与许可 { #figures }

- [图 02-1](#pic-02-1)　Alexander J. Smola，[《动手学深度学习》图 6.2.1](https://zh.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html#fig-correlation) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [图 02-2](#pic-02-2)　Alexander J. Smola，[《动手学深度学习》图 6.4.1](https://zh.d2l.ai/chapter_convolutional-neural-networks/channels.html#fig-conv-multi-in) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [图 02-3](#pic-02-3)　Alexander J. Smola，[《动手学深度学习》图 6.3.3](https://zh.d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html#fig-conv-stride) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [图 02-4](#pic-02-4)　Alexander J. Smola，[《动手学深度学习》图 7.4.3](https://zh.d2l.ai/chapter_convolutional-modern/resnet.html#fig-resnet-block) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

《动手学深度学习》的插图沿用教材原图。[中文版第二版许可](https://github.com/smolix/d2l-neu/blob/main/LICENSE)。

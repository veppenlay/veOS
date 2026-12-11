# YOLO11 进阶学习：从 YOLOv8 到 YOLO11

> 配套讲义：《YOLOv8 学习笔记》《YOLOv8 进阶自学讲义》。本文以 Ultralytics 标准目标检测模型为例，重点讲解架构差异，而不是重复基础知识。官方名称为 YOLO11，工程中也常称 YOLOv11。

## 一、总体架构对比

| 模块 | YOLOv8 | YOLO11 | 变化 |
|---|---|---|---|
| 基础卷积 | Conv | Conv | 基本不变 |
| Backbone 核心模块 | C2f | C3k2 | 改进 |
| 空间金字塔池化 | SPPF | SPPF | 基本不变 |
| 自注意力 | 无独立模块 | C2PSA | 新增 |
| Neck 核心模块 | C2f | C3k2 | 改进 |
| 多尺度融合 | FPN + PAN | FPN + PAN | 基本不变 |
| 分类检测头 | 普通卷积 | 深度可分离卷积 | 改进 |
| 回归检测头 | 分布式回归 | 分布式回归 | 基本不变 |
| Anchor-Free | 支持 | 支持 | 不变 |
| 标签分配 | Task-Aligned Assigner | Task-Aligned Assigner | 基本不变 |
| 分类损失 | BCE | BCE | 基本不变 |
| 定位损失 | CIoU + DFL | CIoU + DFL | 基本不变 |
| 后处理 | NMS | NMS | 不变 |
| 检测尺度 | P3、P4、P5 | P3、P4、P5 | 不变 |

```text
        YOLOv8                 YOLO11
         Input                  Input
           ↓                      ↓
          Conv                   Conv
           ↓                      ↓
          C2f                    C3k2  ← 改进①
           ↓                      ↓
     Conv / C2f             Conv / C3k2
           ↓                      ↓
          SPPF                   SPPF
           │                      ↓
           │                     C2PSA ← 改进②
           ↓                      ↓
     Neck: FPN+PAN          Neck: FPN+PAN
          C2f                    C3k2
           ↓                      ↓
       解耦检测头            轻量化解耦检测头 ← 改进③
           ↓                      ↓
          NMS                    NMS
           ↓                      ↓
        检测结果               检测结果
```

三项改进分别回答三个问题：C3k2 如何更加灵活地提取局部特征？C2PSA 如何引入全局上下文？DWConv 如何减少检测头中的计算冗余？

## 二、改进一：C2f → C3k2

### 2.1 回顾 C2f

C2f 来源于 CSP（Cross Stage Partial，跨阶段部分连接）的设计思想。部分特征直接传递，另一部分进行深层特征提取，最后融合。

假设输入张量为：

$$
X\in\mathbb{R}^{B\times C\times H\times W}
$$

```text
                 Input
                   ↓
                Conv 1×1
                   ↓
                 Split
              ┌────┴────┐
              A         B
              │         ↓
              │     Bottleneck 1 → C
              │         ↓
              │     Bottleneck 2 → D
              │         ↓
              │     Bottleneck 3 → E
              └─────────┬──────────
                        ↓
              Concat(A,B,C,D,E)
                        ↓
                     Conv 1×1
                        ↓
                      Output
```

Bottleneck 进一步提取特征，而 Concat 保留不同深度的中间特征。主要价值是特征复用、改善梯度传播、保留不同深度的信息并控制计算开销。

### 2.2 C3k2 是什么？

C3k2 保留 C2f 的特征拆分、串联处理和拼接融合机制，但内部处理模块可以在 Bottleneck 与 C3k 之间选择。

```text
C2f : Input → Split → Bottleneck → Bottleneck → Concat
C3k2: Input → Split → C3k/Bottleneck → C3k/Bottleneck → Concat
```

简化源码：

```python
class C3k2(C2f):
    def __init__(self, c1, c2, n=1, c3k=False,
                 e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g)
            if c3k else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )
```

| 参数 | 含义 |
|---|---|
| c1 | 输入通道数 |
| c2 | 输出通道数 |
| n | 内部模块重复次数 |
| c3k | 是否采用 C3k |
| e | 隐藏通道扩展比例 |
| g | 分组卷积参数 |
| shortcut | 是否启用残差连接 |

`c3k=False` 使用 Bottleneck；`c3k=True` 使用 C3k。并不是所有 C3k2 都采用完全相同的内部结构。

### 2.3 C3k：更灵活的局部特征提取

```text
                  Input
             ┌──────┴──────┐
          Conv 1×1      Conv 1×1
             ↓             │
        Bottleneck         │
             ↓             │
        Bottleneck         │
             └──────┬──────┘
                  Concat
                     ↓
                  Conv 1×1
                     ↓
                   Output
```

C3k 内部可以配置 Bottleneck 卷积核尺寸，形成嵌套结构：

```text
C3k2
 ├── 特征拆分
 ├── C3k
 │    ├── Bottleneck
 │    └── Bottleneck
 ├── C3k
 │    ├── Bottleneck
 │    └── Bottleneck
 └── 特征融合
```

不能凭名称中的数字 2 就认为 C3k2 使用 2×2 卷积核。

### 2.4 为什么使用多个小卷积核？

一个 5×5 卷积与两个连续 3×3 卷积，在步长均为 1、无空洞卷积时，理论感受野都是 5×5。假设输入、输出和中间通道均为 64，忽略偏置和归一化参数：

$$
P_1=5^2\times64\times64=102400
$$

$$
P_2=2\times3^2\times64\times64=73728
$$

$$
\frac{102400-73728}{102400}=28\%
$$

| 对比 | 一个 5×5 | 两个 3×3 |
|---|---:|---:|
| 理论感受野 | 5×5 | 5×5 |
| 参数量 | 102400 | 73728 |
| 激活函数次数 | 1 | 2 |
| 非线性变换 | 较少 | 较多 |

这是一般卷积设计原理，并不意味着 C3k2 的全部改进都来自小卷积核。实际效率还取决于隐藏通道数、重复次数和特征图尺寸。

### 2.5 小结

| 特性 | C2f | C3k2 |
|---|---|---|
| CSP、拆分、拼接 | 有 | 有 |
| 残差连接 | 可配置 | 可配置 |
| Bottleneck | 有 | 有 |
| C3k | 无 | 可选 |
| 嵌套式特征提取 | 相对简单 | 更灵活 |
| 使用位置 | Backbone、Neck | Backbone、Neck |

**C3k2 的本质是 CNN 特征提取模块内部组织方式的改进。**

## 三、改进二：C2PSA 注意力模块

### 3.1 为什么 CNN 还需要 Attention？

普通 3×3 卷积直接处理局部区域；多层堆叠扩大感受野，但远距离信息主要依靠逐层传播。Self-Attention 允许不同空间位置直接交互。

| 特性 | CNN | Self-Attention |
|---|---|---|
| 信息交互 | 局部卷积 | 空间位置关联计算 |
| 权重来源 | 训练得到的卷积核 | 根据当前输入动态计算 |
| 空间关系 | 逐层传播 | 可直接建立远距离联系 |
| 空间计算复杂度 | 通常线性增长 | 标准全局注意力平方增长 |
| 优势 | 高效局部特征提取 | 全局上下文建模 |

YOLO11 并没有放弃 CNN，而是采用 CNN + Attention 混合架构。

### 3.2 C2PSA 放在什么位置？

```text
深层 C3k2 → SPPF → C2PSA → Neck
```

对于 640×640 输入，P5 特征图为 20×20。

$$
X\in\mathbb{R}^{B\times C\times20\times20},\qquad N=20\times20=400
$$

| 特征层 | 特征图尺寸 | Token 数 N | 注意力矩阵元素 N² |
|---|---:|---:|---:|
| P2 | 160×160 | 25600 | 655360000 |
| P3 | 80×80 | 6400 | 40960000 |
| P4 | 40×40 | 1600 | 2560000 |
| P5 | 20×20 | 400 | 160000 |

$$
\frac{6400^2}{400^2}=256
$$

P3 的全局注意力矩阵规模是 P5 的 256 倍，尚未考虑注意力头数和通道维度。深层特征语义较强、空间分辨率较低，适合全局注意力。

### 3.3 C2PSA 整体结构

```text
                 Input
                   ↓
                Conv 1×1
                   ↓
                 Split
              ┌────┴────┐
           分支 A     分支 B
              │         ↓
              │      PSA Block
              │         ↓
              │      PSA Block
              └────┬────┘
                   ↓
                 Concat
                   ↓
                Conv 1×1
                   ↓
                 Output
```

部分通道直接传递，部分通道经过注意力处理，最后融合。这与 CSP 思想相通。

| 模块 | 核心处理单元 |
|---|---|
| C2f | Bottleneck |
| C3k2 | Bottleneck 或 C3k |
| C2PSA | PSABlock |

### 3.4 张量维度变化

以 YOLO11n 的深层特征为例：

$$
X\in\mathbb{R}^{B\times256\times20\times20},\qquad e=0.5
$$

$$
C_{hidden}=256\times0.5=128
$$

经过 1×1 卷积，拆分为两个 128 通道张量（此处用 A、D 表示分支，避免与批量大小 B 混淆）：

$$
A,D\in\mathbb{R}^{B\times128\times20\times20}
$$

$$
D'=PSABlock(D)
$$

$$
Y=Conv_{1\times1}(Concat(A,D'))
$$

| 操作 | 张量尺寸 |
|---|---|
| Input | B×256×20×20 |
| Conv 1×1 | B×256×20×20 |
| Split A | B×128×20×20 |
| Split D | B×128×20×20 |
| PSA Block | B×128×20×20 |
| Concat | B×256×20×20 |
| Output Conv | B×256×20×20 |

C2PSA 不改变空间分辨率，即可增强信息交互。

### 3.5 PSABlock 内部结构

```text
           Input
        ┌────┴────┐
        │   Self-Attention
        └────加法─┘
        ┌────┴────┐
        │        FFN
        └────加法─┘
           Output
```

$$
X'=X+Attention(X)
$$

$$
Y=X'+FFN(X')
$$

```python
def forward(self, x):
    x = x + self.attn(x)
    x = x + self.ffn(x)
    return x
```

这与 Transformer Encoder 的注意力、前馈网络和残差连接思想相似，但 QKV 构造、FFN 和空间位置处理采用适合 CNN 特征图的实现，并非直接复制标准 Transformer。

### 3.6 Q、K、V 与多头注意力

回顾标准 Self-Attention：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$$
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

```text
CNN Feature Map [B,C,H,W]
           ↓
        Conv 1×1
           ↓
          QKV
      ┌────┼────┐
      Q    K    V
      └────┴────┘
           ↓
    Multi-Head Attention
           ↓
     空间特征恢复
           ↓
    Output [B,C,H,W]
```

假设注意力分支为 128 通道、20×20，采用两个注意力头，`attn_ratio=0.5`。

| 参数 | 数值 |
|---|---:|
| 空间位置数量 | 400 |
| 注意力头数量 | 2 |
| 每头 Value 维度 | 64 |
| 每头 Key 维度 | 32 |
| 每头 Query 维度 | 32 |

采用源码中通道在前的张量组织方式，每个头可表示为：

$$
Q,K\in\mathbb{R}^{32\times400},\qquad V\in\mathbb{R}^{64\times400}
$$

$$
Q^TK\in\mathbb{R}^{400\times400}
$$

这个矩阵描述不同空间位置之间的注意力关联。C2PSA 还包含基于深度卷积的空间位置信息增强及输出投影。

### 3.7 C2PSA 与 DETR Attention 的区别

| 对比 | YOLO11 C2PSA | 原始 DETR |
|---|---|---|
| 位置 | Backbone 深层 | Encoder、Decoder |
| 对象 | CNN 特征图 | 图像 Token、Object Query |
| Self-Attention | 有 | 有 |
| Cross-Attention | 无 | 有 |
| Object Query | 无 | 有 |
| 全部通道参与 | 否，部分通道 | 通常处理完整 Token 表征 |
| 输出 | 增强后的特征图 | 特征序列或查询表征 |
| 目的 | 特征增强 | 特征建模与集合预测 |

**YOLO11 使用 Attention 增强 CNN 特征，而 DETR 将 Attention 作为集合预测的重要组成部分。** YOLO11 仍然是基于空间位置的密集预测。

## 四、改进三：轻量化解耦检测头

### 4.1 回顾 YOLOv8 Detection Head

```text
             Input Feature
           ┌───────┴───────┐
       分类分支         回归分支
        Conv 3×3        Conv 3×3
        Conv 3×3        Conv 3×3
        Conv 1×1        Conv 1×1
       类别分数         边界距离分布
```

YOLO11 保留解耦结构，但分类分支采用深度可分离卷积形式。

### 4.2 普通卷积

假设输入 64 通道，输出 128 通道，卷积核 3×3：

$$
X\in\mathbb{R}^{64\times H\times W},\quad W\in\mathbb{R}^{128\times64\times3\times3}
$$

$$
P_{standard}=K^2C_{in}C_{out}=3^2\times64\times128=73728
$$

普通卷积同时承担空间特征提取与通道信息融合。能否拆开这两项任务？这就是深度可分离卷积的设计思想。

### 4.3 Depthwise Convolution：逐通道卷积

```text
普通卷积：
通道1 ──┐
通道2 ──┼──→ 多通道卷积 → 输出通道
通道3 ──┘

Depthwise Conv：
通道1 → 独立卷积 → 通道1'
通道2 → 独立卷积 → 通道2'
通道3 → 独立卷积 → 通道3'
```

当每个输入通道对应一个独立卷积核时：

$$
P_{DW}=K^2C_{in}=3^2\times64=576
$$

不足是没有跨通道信息融合，因此需要 Pointwise Convolution。

### 4.4 Pointwise Convolution：逐点卷积

1×1 卷积主要负责同一空间位置不同通道的线性组合。例如：

$$
x=[x_1,x_2,x_3]
$$

$$
y_1=w_{11}x_1+w_{12}x_2+w_{13}x_3
$$

$$
y_2=w_{21}x_1+w_{22}x_2+w_{23}x_3
$$

$$
P_{PW}=64\times128=8192
$$

### 4.5 Depthwise Separable Convolution

```text
Input [64,H,W]
       ↓
DWConv 3×3 [64,H,W]
       ↓
PWConv 1×1 [128,H,W]
```

$$
P_{DS}=K^2C_{in}+C_{in}C_{out}=576+8192=8768
$$

| 指标 | 普通卷积 | 深度可分离卷积 |
|---|---:|---:|
| 输入通道 | 64 | 64 |
| 输出通道 | 128 | 128 |
| 空间卷积核 | 3×3 | 3×3 |
| 参数量 | 73728 | 8768 |
| 相对参数量 | 100% | 11.89% |
| 参数减少 | — | 88.11% |

$$
\frac{P_{DS}}{P_{standard}}=\frac{1}{C_{out}}+\frac{1}{K^2}
$$

忽略偏置、BN 等额外开销。理论计算量降低不一定等比例转化为实际速度提升，硬件并行能力、内存访问及算子实现也有影响。

### 4.6 PyTorch 实现

```python
import torch
import torch.nn as nn

normal_conv = nn.Conv2d(64, 128, 3, padding=1, bias=False)

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, kernel_size=3,
                            padding=1, groups=c1, bias=False)
        self.pw = nn.Conv2d(c1, c2, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return x

ds_conv = DepthwiseSeparableConv(64, 128)
print(sum(p.numel() for p in normal_conv.parameters()))
print(sum(p.numel() for p in ds_conv.parameters()))
```

`groups=c1` 使每个输入通道独立卷积。理论输出：

```text
73728
8768
```

### 4.7 YOLO11 检测头结构变化

```text
              Input Feature
           ┌────────┴────────┐
       分类分支           回归分支
       DWConv 3×3         Conv 3×3
        Conv 1×1          Conv 3×3
       DWConv 3×3         Conv 1×1
        Conv 1×1             │
        Conv 1×1             │
        类别分数         边界距离分布
```

主要改造的是分类分支，而非所有检测头卷积。Anchor-Free、解耦头、四条边界距离回归、Softmax 分布预测、DFL 数学期望解码、BCE、CIoU、Task-Aligned Assigner、NMS 仍然适用。

对于 640×640 输入、80 类、16 个距离离散位置，合并后的原始预测张量：

$$
[B,144,8400],\qquad 144=80+4\times16
$$

解码后：

$$
[B,84,8400],\qquad 84=80+4
$$

检测头内部特征处理改变，但总体预测机制没有根本变化。

## 五、YOLO11 完整网络配置解析

### 5.1 YAML 基本语法

```yaml
[from, repeats, module, args]
```

| 参数 | 含义 |
|---|---|
| from | 输入来自哪一层 |
| repeats | 模块重复次数 |
| module | 模块名称 |
| args | 模块参数 |

```yaml
- [-1, 1, Conv, [64, 3, 2]]
- [-1, 2, C3k2, [256, False, 0.25]]
```

第一行从上一层输入，基础输出通道为 64，卷积核 3，步长 2。第二行使用 C3k2，基础重复次数 2，基础输出通道 256，`c3k=False`，隐藏通道扩展比例 0.25。实际值需要经过模型规模系数调整。

### 5.2 Backbone 配置

```yaml
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]
  - [-1, 2, C2PSA, [1024]]
```

以 YOLO11n、640×640 输入为例：

| 层索引 | 模块 | 输出通道 | 特征图尺寸 |
|---:|---|---:|---:|
| Input | RGB Image | 3 | 640×640 |
| 0 | Conv | 16 | 320×320 |
| 1 | Conv | 32 | 160×160 |
| 2 | C3k2 | 64 | 160×160 |
| 3 | Conv | 64 | 80×80 |
| 4 | C3k2 | 128 | 80×80 |
| 5 | Conv | 128 | 40×40 |
| 6 | C3k2 | 128 | 40×40 |
| 7 | Conv | 256 | 20×20 |
| 8 | C3k2 | 256 | 20×20 |
| 9 | SPPF | 256 | 20×20 |
| 10 | C2PSA | 256 | 20×20 |

$$
P_3\in\mathbb{R}^{B\times128\times80\times80}
$$

$$
P_4\in\mathbb{R}^{B\times128\times40\times40}
$$

$$
P_5\in\mathbb{R}^{B\times256\times20\times20}
$$

### 5.3 Neck 配置

```text
P5 [20×20] ── C2PSA
                  ↓
               Upsample
                  ↓
P4 [40×40] ──→ Concat
                  ↓
                 C3k2
                  ↓
               Upsample
                  ↓
P3 [80×80] ──→ Concat
                  ↓
                 C3k2 ───────────→ Detect P3
                  ↓
               Downsample
                  ↓
                Concat ← 前面的 P4 融合特征
                  ↓
                 C3k2 ───────────→ Detect P4
                  ↓
               Downsample
                  ↓
                Concat ← P5 Backbone 特征
                  ↓
                 C3k2 ───────────→ Detect P5
```

| 检测层 | 最终张量尺寸（YOLO11n） | Stride | 候选位置 |
|---|---|---:|---:|
| P3 | B×64×80×80 | 8 | 6400 |
| P4 | B×128×40×40 | 16 | 1600 |
| P5 | B×256×20×20 | 32 | 400 |
| 合计 | — | — | 8400 |

Backbone 输出的 P3 与 Neck 最终输出的 P3 不是同一个张量，空间尺寸虽然相同，但通道数和信息内容可能不同。

## 六、YOLO11 的 n、s、m、l、x 模型规模

```yaml
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]
```

| 参数 | 作用 |
|---|---|
| depth | 控制模块重复次数 |
| width | 控制网络通道宽度 |
| max_channels | 参与限制基础通道配置 |

对于基础输出通道 256，YOLO11n 为 256×0.25=64；YOLO11s 为 256×0.5=128；YOLO11m 为 256×1.0=256。实际实现还会进行通道对齐，部分规模存在额外模块配置调整，因此不能将所有差异完全归结为深度和宽度系数。

## 七、YOLO11 与 YOLOv8 性能对比

前次讲解引用的官方 COCO 目标检测典型基准数据（640 输入）：

| 模型 | mAP50-95 | 参数量 | FLOPs |
|---|---:|---:|---:|
| YOLOv8n | 37.3 | 3.2 M | 8.7 G |
| **YOLO11n** | **39.5** | **2.6 M** | **6.5 G** |
| YOLOv8s | 44.9 | 11.2 M | 28.6 G |
| **YOLO11s** | **47.0** | **9.4 M** | **21.5 G** |
| YOLOv8m | 50.2 | 25.9 M | 78.9 G |
| **YOLO11m** | **51.5** | **20.1 M** | **68.0 G** |
| YOLOv8l | 52.9 | 43.7 M | 165.2 G |
| **YOLO11l** | **53.4** | **25.3 M** | **86.9 G** |
| YOLOv8x | 53.9 | 68.2 M | 257.8 G |
| **YOLO11x** | **54.7** | **56.9 M** | **194.9 G** |

以 m 规模为例，mAP50-95 提高 1.3 个百分点，参数量减少约 22.4%，FLOPs 减少约 13.8%。优化方向是在精度和计算资源之间寻求更好的平衡。

不同软件版本的统计可能略有差异。以上并非项目数据集测试结果；整体提升也不能直接归因于某个新增模块，需要控制变量的消融实验来区分贡献。

## 八、如何阅读 YOLO11 源码

### 8.1 核心源码阅读地图

| 文件路径（相对于 ultralytics 包目录） | 重点内容 | 优先级 |
|---|---|---|
| `cfg/models/11/yolo11.yaml` | 完整网络结构 | ★★★★★ |
| `nn/modules/block.py` | C3k2、C3k、C2PSA、PSABlock、Attention | ★★★★★ |
| `nn/modules/conv.py` | Conv、DWConv | ★★★★ |
| `nn/modules/head.py` | Detect | ★★★★★ |
| `nn/tasks.py` | parse_model、模型构建与规模调整 | ★★★★ |
| `utils/loss.py` | 检测损失函数 | ★★★ |
| `utils/tal.py` | 标签分配机制 | ★★★ |

```text
yolo11.yaml → parse_model → C3k2 → C3k
→ C2PSA → PSABlock → Attention → DWConv → Detect
```

参考资料（沿用前次讲解中的来源）：

- [YOLO11 官方模型文档](https://docs.ultralytics.com/models/yolo11/)
- [YOLO11 YAML 网络配置](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)
- [Ultralytics YOLO 系列架构解析](https://docs.ultralytics.com/guides/yolo-architecture)

### 8.2 查看实际模型结构

```python
from ultralytics import YOLO
import ultralytics

model = YOLO('yolo11n.yaml')
print(model.model)
model.info(detailed=True)
print(ultralytics.__version__)
```

已有权重文件时：

```python
model = YOLO('yolo11n.pt')
print(model.model)
```

自定义工程应以实际权重、网络配置和对应版本源码为准，不能仅凭模型名称判断结构。

## 九、补充学习路线

此前两份 YOLOv8 讲义仍然适用，只需额外增加以下学习单元：

| 单元 | 新增知识 | 学习目标 | 建议学时 |
|---|---|---|---:|
| 09 | C3、C3k、C3k2 | 理解 CSP 演化与嵌套特征提取 | 1.5 h |
| 10 | Group Conv、DWConv、PWConv | 理解轻量化卷积数学原理 | 1.5 h |
| 11 | CNN 与 Self-Attention | 理解局部特征与全局上下文 | 1.5 h |
| 12 | Attention、PSABlock、C2PSA | 独立推导张量运算 | 2.5 h |
| 13 | YOLO11 YAML 与源码 | 独立分析完整网络架构 | 2 h |
| **合计** | | | **9 h** |

重点学习 C2PSA 与深度可分离卷积：前者通过注意力增强特征表达，后者通过算子分解提高计算效率。

## 十、课后自测

| 编号 | 问题 | 难度 |
|---:|---|---|
| 1 | YOLO11 相比 YOLOv8 有哪三项主要结构改进？ | ★ |
| 2 | C3k2 为什么继承自 C2f？ | ★★ |
| 3 | C3k2 中 `c3k=True` 和 `False` 有什么区别？ | ★★ |
| 4 | 两个连续的 3×3 卷积为何拥有 5×5 理论感受野？ | ★★ |
| 5 | 为什么 C2PSA 不放在高分辨率浅层特征图中？ | ★★★ |
| 6 | C2PSA 为什么只让部分通道参与 Attention？ | ★★★ |
| 7 | C2PSA 与 DETR Encoder 的区别是什么？ | ★★★ |
| 8 | DWConv 与普通卷积的数学区别是什么？ | ★★ |
| 9 | 如何推导深度可分离卷积参数量？ | ★★★ |
| 10 | 为什么 DWConv 后还需要 1×1 卷积？ | ★★★ |
| 11 | YOLO11 引入 Attention 后为何仍需要 NMS？ | ★★★ |
| 12 | YOLO11 损失函数与 YOLOv8 有什么区别？ | ★★ |
| 13 | 如何从 YAML 推导每一层张量维度？ | ★★★★ |
| 14 | 参数量减少为何不一定意味着推理速度等比例提高？ | ★★★★ |
| 15 | 如何验证不同模块对整体性能的独立贡献？ | ★★★★★ |

## 十一、核心知识总结

| 改进模块 | 技术层面 | 通用架构设计思想 |
|---|---|---|
| C3k2 | 特征提取 | 特征复用与内部结构优化 |
| C2PSA | 注意力 | 局部信息与全局信息联合建模 |
| DWConv + PWConv | 轻量化卷积 | 将复杂运算拆分为不同功能的子运算 |

```text
原始数据
    ↓
局部特征提取（CNN）
    ↓
深层特征处理（C3k2）
    ↓
全局上下文建模（C2PSA）
    ↓
多尺度信息融合（FPN + PAN）
    ↓
轻量化任务预测（Detect Head）
    ↓
最终输出
```

**学习 YOLO11 的重点不是重新认识 YOLO，而是在理解 YOLOv8 的基础上，认识成熟架构如何通过模块级改进不断演进。**

---

整理说明：本文依据前次对话讲解整理，保留十一章结构、数学推导、表格、流程图、代码、参考资料及自测题；统一 Markdown 和 LaTeX 排版。未重新核验远程源码或基准数据，教学代码未在本次整理中运行，也未检查实际项目配置。建议使用支持 LaTeX 的 Typora、Obsidian 或其他 Markdown 阅读器。

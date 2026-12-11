---
hide:
  - navigation
---

# Markdown 写作示例

[打开目标识别笔记](../目标识别/01_YOLOv8学习笔记.md)

## 数学与表格

向量 $x$ 的欧氏范数为 $\lVert x\rVert_2$。

$$
\lVert x\rVert_2 = \sqrt{\sum_{i=1}^{n}x_i^2}.
$$

| 符号 | 含义 |
| --- | --- |
| $n$ | 向量维数 |

## 代码

```python
def square(x):
    return x * x
```

```c
int square(int x) {
    return x * x;
}
```

```cpp
constexpr int square(int x) {
    return x * x;
}
```

## 图与提示

![Markdown 文档到网页的发布流程](../assets/publishing.png)

```mermaid
flowchart LR
    A[编辑 Markdown] --> B[提交并推送]
    B --> C[GitHub Pages 发布]
```

!!! tip "文档链接"
    用相对路径链接到源 Markdown 文件。

??? note "展开示例"
    这段内容可以收起。

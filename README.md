# veOS

veppenlay 的个人知识库。首批内容为目标识别学习笔记。访问 [veOS 网页](https://veppenlay.github.io/veOS/)。

## 本地预览

在项目根目录运行下列 PowerShell 命令。首次执行前需要安装 Python 3.12。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m mkdocs serve
```

打开 [本地预览](http://127.0.0.1:8000/veOS/)。以后预览只需运行最后一行，保存笔记后浏览器会自动刷新。

## 添加和发布笔记

1. 在 `docs/目标识别/` 保存 UTF-8 的 `.md` 文件，例如 `目标检测复习.md`。第一行可用 `# 目标检测复习`。新分类可以在 `docs/` 下建文件夹，子文件夹会自动进入导航。
2. 图片可以放在文章同级的 `images/` 内，用 `![图注](images/example.png)` 引用。链接其他文章时填写相对路径及 `.md` 后缀。公式用 `$...$` 或独立的 `$$` 块，代码围栏标记 `python`、`c` 或 `cpp`。
3. 执行 `.\.venv\Scripts\python.exe -m mkdocs build --strict`。检查本次变更可以公开后，将笔记及其图片提交并推送到 `main`。GitHub Actions 会自动发布。

## 常见问题

- **页面没有更新**。到 [Actions](https://github.com/veppenlay/veOS/actions) 检查最新运行，再刷新网页。
- **图片或文档链接报错**。检查相对路径和大小写，资源需与文档一同提交。Linux 构建环境区分大小写。
- **公式、图表或字体没有加载**。检查浏览器是否能访问 JS CDN 和 Google Fonts。正文与搜索索引由站点本身提供。

阅读界面使用 [Material for MkDocs](https://github.com/squidfunk/mkdocs-material)，布局参考 [X-Gen-Lab/knowledge-os](https://github.com/X-Gen-Lab/knowledge-os)。

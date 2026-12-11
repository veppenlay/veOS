# veOS 工程维护规范

## 架构与界面

- 本项目将 `docs/` 中可公开的 Markdown 构建为 GitHub Pages 静态站点。使用 MkDocs 1.6.1、Material 9.7.6、Awesome Pages、Material 搜索与 jieba。Python 版本和主要依赖由发布工作流和 `requirements.txt` 固定。
- 保持现有主题、靛蓝配色、Noto Sans SC / Roboto Mono、顶部分类导航、侧栏和文章目录。按需求修补具体问题。大规模重构、改版、替换框架或引入后端前须取得用户明确授权。
- 数学由 Arithmatex 和 MathJax 渲染，`docs/assets/math.js` 处理即时导航后的公式。Mermaid 使用 Material 原生渲染。

## 内容维护

- 正式笔记统一放进 `docs/`。首个分类是 `docs/目标识别/`。以文件夹承载分类和子分类。每篇用一个一级标题命名，章节从二级标题开始，使右侧目录覆盖全文。文件名可以用中文，使用 UTF-8。
- Awesome Pages 自动收录新文章。分类可添加 `index.md` 作为入口。只有需要定制目录名或排序时才加该目录的 `.pages`，保留 `...` 自动纳入新增文件。新增顶层分类时同步检查首页入口。
- 使用普通 Markdown 相对链接，链接源文件及其 `.md` 后缀。图片放在主题下就近的 `images/`，用相对路径引用，自带替代文本。共享站点资源放 `docs/assets/`。
- 优先用 `$...$` 和独立的 `$$` 块。代码围栏写明语言，包括 `python`、`c`、`cpp`、`bash`。流程图可用 `mermaid` 围栏。可折叠说明与提示框的样式见首页的写作示例。
- 新增与修改文档时保留用户原文，检查标题、引用、图片和表格。移动文档或更名时，查找并更新入链、出链、图片路径和受影响的首页入口。

## 验证与发布

- 内容变更后运行 `python -m mkdocs build --strict`，使用项目虚拟环境的 Python。预览检查改动页、上下篇链接和对应侧栏。涉及样式或渲染时，在电脑和手机视口核对导航、主题、搜索和相关渲染。
- `.github/workflows/pages.yml` 在推送 `main` 后严格构建并发布，亦可手动触发。Pages Source 使用 GitHub Actions，站点 URL 保持 `https://veppenlay.github.io/veOS/` 的项目子路径。发布后核对 Actions 与线上访问。
- 仓库及站点均公开。审查待提交文件与引用资源，只提交用户授权发布的内容。私人资料、课题组内部资料、合作方报告、未发表成果与凭据都应留在公开仓库之外。发现疑似敏感内容时，从本次公开发布中排除并向用户确认。

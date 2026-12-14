"""Keep existing links to renumbered lessons, including figure deep links."""

import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def on_post_page(output, *, page, config):
    # The original article path is also the stable key for its Giscus thread.
    original = PurePosixPath(page.meta.get("comment_id") or "")
    current = PurePosixPath(page.file.src_uri)
    if original.parent not in (PurePosixPath("目标识别"), PurePosixPath("分类任务与模型选型")) or original.parent != current.parent:
        return
    if not (re.fullmatch(r"[0-9]{2}_.+\.md", original.name)
            and original.name[2:] == current.name[2:]
            and re.fullmatch(r"[0-9]{2}_.+\.md", current.name)):
        return
    for number in {original.name[:2], *page.meta.get("previous_numbers", [])}:
        if re.fullmatch(r"[0-9]{2}", number) and number != current.name[:2]:
            _redirect(current.with_name(number + current.name[2:]), current, config)


def _redirect(old, current, config):
    # A restored, real article always takes precedence.
    if (Path(config.docs_dir) / old).exists():
        return
    path = Path(config.site_dir) / old.with_suffix("") / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    target = "../" + quote(current.stem) + "/"
    # The original introduction also contained the detailed detection losses.
    split = ""
    if current.stem.endswith("_YOLOv8学习笔记"):
        loss = "../" + quote("11_检测头的训练与损失") + "/"
        split = f'if (/^#9[1-5]/.test(hash) || hash === "#yolo_3") target = "{loss}";'
    path.write_text(
        f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>讲义已更新编号</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{target}">
<script>
const hash = location.hash.replace(/^#pic-{old.name[:2]}-/, "#pic-{current.name[:2]}-");
let target = "{target}";
{split}
location.replace(target + location.search + hash);
</script>
<noscript><meta http-equiv="refresh" content="0; url={target}"></noscript>
</head><body><a href="{target}">前往新版讲义</a></body></html>
""",
        encoding="utf-8",
    )

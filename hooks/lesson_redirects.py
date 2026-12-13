"""Keep existing links to renumbered lessons, including figure deep links."""

import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def on_post_page(output, *, page, config):
    # The original article path is also the stable key for its Giscus thread.
    old = PurePosixPath(page.meta.get("comment_id") or "")
    current = PurePosixPath(page.file.src_uri)
    if old.parent != PurePosixPath("目标识别") or old.parent != current.parent:
        return
    if not (re.fullmatch(r"[0-9]{2}_.+\.md", old.name)
            and re.fullmatch(r"[0-9]{2}_.+\.md", current.name)
            and old.name[2:] == current.name[2:] and old != current):
        return
    # A restored, real article always takes precedence.
    if (Path(config.docs_dir) / old).exists():
        return
    path = Path(config.site_dir) / old.with_suffix("") / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    target = "../" + quote(current.stem) + "/"
    path.write_text(
        f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>讲义已更新编号</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{target}">
<script>
const hash = location.hash.replace(/^#pic-{old.name[:2]}-/, "#pic-{current.name[:2]}-");
location.replace("{target}" + location.search + hash);
</script>
<noscript><meta http-equiv="refresh" content="0; url={target}"></noscript>
</head><body><a href="{target}">前往新版讲义</a></body></html>
""",
        encoding="utf-8",
    )

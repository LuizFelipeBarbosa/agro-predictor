"""Assemble site/index.html: the page template with its CSS and scripts inlined."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUILD, SITE

SCRIPTS = ("page_map.js", "page_charts.js", "page_lens.js", "page_main.js")


def encode_binaries() -> int:
    """Artifacts serve no generic binary type, so each gzipped .bin also ships as base64 text."""
    count = 0
    for path in (SITE / "assets").rglob("*.bin"):
        target = path.with_name(path.stem + ".b64.txt")
        target.write_text(base64.b64encode(path.read_bytes()).decode("ascii"), encoding="ascii")
        count += 1
    return count


def main() -> int:
    print("encoded", encode_binaries(), "binary files as base64 text")
    html = (BUILD / "page.html").read_text(encoding="utf-8")
    css = (BUILD / "page.css").read_text(encoding="utf-8")
    js = "\n".join((BUILD / name).read_text(encoding="utf-8") for name in SCRIPTS)
    if "</script" in js:
        raise SystemExit("inline script contains a closing script tag")
    html = html.replace("/*__CSS__*/", css).replace("/*__JS__*/", js)
    out = SITE / "index.html"
    out.write_text(html, encoding="utf-8")
    # local QA copy wrapped like the artifact host does (doctype, charset, viewport, small reset)
    skeleton = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        "<style>:root{padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}"
        "body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>"
    )
    (SITE / "local.html").write_text(skeleton + html + "</body></html>", encoding="utf-8")
    print(out, f"{out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

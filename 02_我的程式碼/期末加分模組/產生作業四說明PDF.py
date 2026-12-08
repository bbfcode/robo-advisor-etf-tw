"""把 作業四_說明.md 轉成 PDF（Chrome 無頭模式）。數學式用 KaTeX、Markdown 用 marked，兩者從 CDN 載入，所以需要網路。
圖片用 file:// 絕對路徑讓 Chrome 讀得到。暫存 html 放在系統暫存資料夾。執行：python3 產生作業四說明PDF.py"""
import json
import re
import subprocess
import tempfile
from pathlib import Path

FINAL = Path(__file__).resolve().parents[2] / "04_最終成品" / "作業四_BL模型"
md = (FINAL / "作業四_說明.md").read_text(encoding="utf-8")


def _text_table_to_html(m):
    """說明.md 裡用空格對齊的純文字表格，在 PDF 轉成真正的表格（等寬字型遇到中文會對不齊）。結構不規則的區塊維持原樣"""
    rows = [re.split(r"\s{2,}", l.strip()) for l in m.group(1).split("\n") if l.strip()]
    if len(rows) < 3:
        return m.group(0)
    if len(rows[0]) == len(rows[1]) - 1:
        rows[0] = [""] + rows[0]
    n = len(rows[0])
    if n < 3 or any(len(r) != n for r in rows):
        return m.group(0)
    first = rows[0][0] or rows[0][1]
    if not first.startswith(("組合", "模型", "設定", "歷史平均", "市場", "主結果", "觀點", "價格", "項目")):
        return m.group(0)
    esc = lambda t: t.replace("|", "\\|")
    out = ["| " + " | ".join(esc(c) for c in rows[0]) + " |", "|" + "|".join(["---"] + ["---:"] * (n - 1)) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n" + "\n".join(out) + "\n"


md = re.sub(r"```text\n(.*?)\n```", _text_table_to_html, md, flags=re.S)
md = re.sub(r"!\[(.*?)\]\((.+?)\)", lambda m: f"![{m.group(1)}]({(FINAL / m.group(2)).as_uri()})", md)   # 圖片改成絕對網址
page = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<style>@page{size:A4;margin:14mm}
body{font-family:'PingFang TC','Heiti TC',sans-serif;font-size:10.5pt;line-height:1.6;color:#111}
h1{font-size:17pt;margin:0 0 6px} h2{font-size:13pt;margin:16px 0 4px;border-bottom:1px solid #999;padding-bottom:2px;break-after:avoid}
p{margin:5px 0} ul,ol{margin:4px 0 4px 20px;padding:0} li{margin:3px 0}
img{max-width:100%;margin:6px 0;break-inside:avoid} code{font-family:'Menlo','PingFang TC',monospace;font-size:9pt;background:#f0f0f0;padding:0 3px;border-radius:2px}
pre{font-family:'Osaka-Mono','Menlo','PingFang TC',monospace;font-size:7.3pt;line-height:1.35;background:#f4f4f4;padding:6px 8px;border-radius:3px;white-space:pre;overflow:hidden;margin:4px 0;break-inside:avoid}
pre code{background:none;padding:0;font-size:inherit}
.katex-display{margin:6px 0;break-inside:avoid}
table{border-collapse:collapse;font-size:8.8pt;margin:6px 0;break-inside:avoid}th,td{border-bottom:1px solid #ccc;padding:2px 7px}th{border-bottom:1.5px solid #666;text-align:right}th:first-child,td:first-child{text-align:left}td{white-space:nowrap}</style></head><body><div id="out"></div>
<script id="md" type="application/json">__MD__</script>
<script>
let src = JSON.parse(document.getElementById('md').textContent);
const maths = [];
src = src.replace(/\\$\\$([\\s\\S]+?)\\$\\$/g, (_, t) => { maths.push([t, true]); return `@@M${maths.length - 1}@@`; })
         .replace(/\\$([^$\\n]+?)\\$/g, (_, t) => { maths.push([t, false]); return `@@M${maths.length - 1}@@`; });
let html = marked.parse(src);
html = html.replace(/@@M(\\d+)@@/g, (_, i) => katex.renderToString(maths[+i][0], { displayMode: maths[+i][1], throwOnError: false }));
document.getElementById('out').innerHTML = html;
</script></body></html>"""
with tempfile.TemporaryDirectory() as d:
    h = Path(d) / "report.html"
    h.write_text(page.replace("__MD__", json.dumps(md).replace("</", "<\\/")), encoding="utf-8")
    pdf = FINAL / "作業四_說明.pdf"
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                    "--allow-file-access-from-files", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={pdf}", h.as_uri()], check=True, capture_output=True, timeout=120)
print("已產生", pdf)

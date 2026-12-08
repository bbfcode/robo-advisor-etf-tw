"""把 作業三_分析報告.md 轉成 PDF（Chrome 無頭模式，沿用作業二的做法，另外支援插圖）。暫存 html 放在系統暫存資料夾。"""
import html, re, subprocess, tempfile
from pathlib import Path

FINAL = Path(__file__).resolve().parents[2] / "04_最終成品" / "作業三_投資人分類與最適投組"
md = (FINAL / "作業三_分析報告.md").read_text(encoding="utf-8")
inline = lambda t: re.sub(r"`(.+?)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(t)))
out, in_pre, in_ul = [], False, False
for l in md.split("\n"):
    if l.startswith("```"):
        if in_ul: out.append("</ul>"); in_ul = False
        out.append("</pre>" if in_pre else "<pre>"); in_pre = not in_pre; continue
    if in_pre: out.append(html.escape(l)); continue
    m = re.match(r"!\[(.*?)\]\((.+?)\)", l)
    if m:   # 插圖：用絕對路徑的 file:// 網址，Chrome 才讀得到
        out.append(f"<img src='{(FINAL / m.group(2)).as_uri()}' alt='{html.escape(m.group(1))}'>"); continue
    if re.match(r"圖 \d：", l): out.append(f"<p class='cap'>{inline(l)}</p>"); continue
    if l.startswith("# "): out.append(f"<h1>{inline(l[2:])}</h1>"); continue
    if l.startswith("## "):
        if in_ul: out.append("</ul>"); in_ul = False
        out.append(f"<h2>{inline(l[3:])}</h2>"); continue
    if l.startswith("- "):
        if not in_ul: out.append("<ul>"); in_ul = True
        out.append(f"<li>{inline(l[2:])}</li>"); continue
    if in_ul and l.strip() == "": out.append("</ul>"); in_ul = False; continue
    if l.strip() == "": continue
    out.append(f"<p>{inline(l)}</p>")
css = """<style>@page{size:A4;margin:14mm}
body{font-family:'PingFang TC','Heiti TC',sans-serif;font-size:10.5pt;line-height:1.55;color:#111}
h1{font-size:16pt;margin:0 0 6px} h2{font-size:12.5pt;margin:14px 0 4px;border-bottom:1px solid #999;padding-bottom:2px;break-after:avoid}
p{margin:4px 0} ul{margin:4px 0 4px 18px;padding:0} li{margin:3px 0}
img{width:100%;margin:6px 0 0;break-inside:avoid} p.cap{font-size:9pt;color:#444;margin:0 0 8px} code{font-family:'Menlo','PingFang TC',monospace;font-size:9pt;background:#f0f0f0;padding:0 3px;border-radius:2px}
pre{font-family:'Osaka-Mono','Menlo','PingFang TC',monospace;font-size:8.2pt;line-height:1.35;background:#f4f4f4;padding:6px 8px;border-radius:3px;white-space:pre;overflow:hidden;margin:4px 0;break-inside:avoid;page-break-inside:avoid}</style>"""
with tempfile.TemporaryDirectory() as d:
    h = Path(d) / "report.html"
    h.write_text("<!doctype html><html><head><meta charset='utf-8'>" + css + "</head><body>" + "\n".join(out) + "</body></html>", encoding="utf-8")
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                    "--allow-file-access-from-files", "--no-pdf-header-footer",
                    f"--print-to-pdf={FINAL / '作業三_分析報告.pdf'}", h.as_uri()],
                   check=True, capture_output=True)
print("已產生 PDF")

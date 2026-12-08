"""把 作業二_書面說明.md 轉成 PDF（用 Chrome 無頭模式，中文顯示穩定）。暫存 html 放在系統暫存資料夾。"""
import html, re, subprocess, tempfile
from pathlib import Path

FINAL = Path(__file__).resolve().parents[2] / "04_最終成品" / "作業二_MPT機會集合與MVP"
md = (FINAL / "作業二_書面說明.md").read_text(encoding="utf-8")
inline = lambda t: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(t))
out, in_pre, in_ul = [], False, False
for l in md.split("\n"):
    if l.startswith("```"):
        if in_ul: out.append("</ul>"); in_ul = False
        out.append("</pre>" if in_pre else "<pre>"); in_pre = not in_pre; continue
    if in_pre: out.append(html.escape(l)); continue
    if l.startswith("# "): out.append(f"<h1>{inline(l[2:])}</h1>"); continue
    if l.startswith("## "):
        if in_ul: out.append("</ul>"); in_ul = False
        out.append(f"<h2>{inline(l[3:])}</h2>"); continue
    if l.startswith("- "):
        if not in_ul: out.append("<ul>"); in_ul = True
        out.append(f"<li>{inline(l[2:])}</li>"); continue
    if l.startswith("  ") and in_ul: out.append(f"<li style='list-style:none'>{inline(l.strip())}</li>"); continue
    if in_ul and l.strip() == "": out.append("</ul>"); in_ul = False; continue
    if l.strip() == "": continue
    out.append(f"<p>{inline(l)}</p>")
css = """<style>@page{size:A4;margin:14mm}
body{font-family:'PingFang TC','Heiti TC',sans-serif;font-size:10.5pt;line-height:1.55;color:#111}
h1{font-size:16pt;margin:0 0 6px} h2{font-size:12.5pt;margin:14px 0 4px;border-bottom:1px solid #999;padding-bottom:2px;break-after:avoid}
p{margin:4px 0} ul{margin:4px 0 4px 18px;padding:0} li{margin:3px 0}
pre{font-family:'Osaka-Mono','Menlo','PingFang TC',monospace;font-size:8.6pt;line-height:1.35;background:#f4f4f4;padding:6px 8px;border-radius:3px;white-space:pre;overflow:hidden;margin:4px 0;break-inside:avoid;page-break-inside:avoid}</style>"""
with tempfile.TemporaryDirectory() as d:
    h = Path(d) / "report.html"
    h.write_text("<!doctype html><html><head><meta charset='utf-8'>" + css + "</head><body>" + "\n".join(out) + "</body></html>", encoding="utf-8")
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                    "--no-pdf-header-footer", f"--print-to-pdf={FINAL / '作業二_書面說明.pdf'}", f"file://{h}"],
                   check=True, capture_output=True)
print("已產生 PDF")

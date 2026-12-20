"""Builds the static website (GitHub Pages) from the daily Markdown reports.

    python -m fantasy_agent.site [reports_folder] [out_folder]

index.html = the latest report; one page per day under days/; archive.html
lists them all. Each report's sections (Suggested moves, Top free agents,
Breakout tracker, Declining players, ...) become tabs in a side menu.
"""

import html
import re
import sys
from pathlib import Path

import markdown

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--mute:#667085;--line:#e4e7ec;--accent:#2f6fde;
--up:#127a3d;--down:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--card:#171c23;--ink:#e6e9ee;--mute:#98a2b3;
--line:#2a313c;--accent:#7aa7ff;--up:#4cc38a;--down:#ff7a6b}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;
background:var(--bg);color:var(--ink)}
header{padding:18px 24px;border-bottom:1px solid var(--line);background:var(--card);display:flex;
gap:16px;align-items:baseline;flex-wrap:wrap}header h1{font-size:20px;margin:0}
header a{color:var(--accent);text-decoration:none;margin-right:12px}
.wrap{display:flex;gap:24px;padding:20px 24px;align-items:flex-start}
nav{position:sticky;top:16px;width:200px;flex:none;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:10px}nav a{display:block;padding:6px 10px;border-radius:6px;
color:var(--ink);text-decoration:none;font-size:14px}nav a:hover{background:var(--bg)}
main{flex:1;min-width:0}section{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:4px 20px 16px;margin-bottom:20px}
h2{font-size:18px;margin:16px 0 8px}h3{font-size:15px;margin:18px 0 6px;color:var(--mute)}
.meta{color:var(--mute);font-size:13px}.tbl{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
td:last-child{white-space:normal;min-width:220px}th{color:var(--mute);font-weight:600;
cursor:pointer;user-select:none;position:sticky;top:0;background:var(--card)}
tr:hover td{background:var(--bg)}.pos{color:var(--up);font-weight:600}
.neg{color:var(--down);font-weight:600}ul{padding-left:20px}
@media (max-width:800px){.wrap{display:block}nav{position:static;margin-bottom:16px}}
"""

# click a column heading to sort by it
JS = """
document.querySelectorAll('th').forEach((th,i)=>th.addEventListener('click',()=>{
const tb=th.closest('table').tBodies[0],rows=[...tb.rows],asc=th.dataset.asc!=='1';
const num=s=>{const m=s.replace(/[^0-9.+-]/g,'');return m===''||isNaN(+m)?null:+m};
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText,nx=num(x),ny=num(y);
const c=nx!==null&&ny!==null?nx-ny:x.localeCompare(y);return asc?c:-c});
th.dataset.asc=asc?'1':'0';rows.forEach(r=>tb.appendChild(r))}));
"""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _colour(body: str) -> str:
    """Green/red for signed changes in table cells (+3.2 / -4.1)."""
    return re.sub(r"<td>(<strong>)?([+-])(\d[\d.]*)(</strong>)?</td>",
                  lambda m: f'<td class="{"pos" if m[2] == "+" else "neg"}">'
                            f'{m[1] or ""}{m[2]}{m[3]}{m[4] or ""}</td>', body)


def page(md: str, day: str, nav_links: str) -> str:
    # the report never contains HTML; escape any in names (team names are user-chosen)
    md = md.replace("<", "&lt;").replace(">", "&gt;")
    lines = []
    for ln in md.splitlines():   # Markdown needs a blank line before a list
        if ln.startswith("- ") and lines and lines[-1].strip() and not lines[-1].startswith("- "):
            lines.append("")
        lines.append(ln)
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("# ") else day
    parts = re.split(r"^## ", "\n".join(lines[1:]), flags=re.M)
    intro, sections = parts[0], parts[1:]
    conv = lambda t: _colour(markdown.markdown(t, extensions=["tables"])
                             .replace("<table>", '<div class="tbl"><table>')
                             .replace("</table>", "</table></div>"))
    menu, body = [], [f'<section>{conv(intro)}</section>' if intro.strip() else ""]
    for sec in sections:
        head, _, rest = sec.partition("\n")
        sid = _slug(head)
        short = re.sub(r"\s*\(.*\)$", "", head)          # menu: drop the "(...)" detail
        menu.append(f'<a href="#{sid}">{html.escape(short)}</a>')
        body.append(f'<section id="{sid}"><h2>{conv(head)[3:-4]}</h2>{conv(rest)}</section>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<header><h1>{conv(title)[3:-4]}</h1><span>{nav_links}</span></header>
<div class="wrap"><nav>{''.join(menu)}</nav><main>{''.join(body)}</main></div>
<script>{JS}</script></body></html>"""


def build(reports: Path, out: Path) -> Path | None:
    days = sorted(reports.glob("*.md"), reverse=True)
    (out / "days").mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").write_text("")
    if not days:
        (out / "index.html").write_text(page("# No reports yet\n\nThe first daily run will "
                                             "publish one.", "", ""))
        return None
    for i, f in enumerate(days):
        day = f.stem
        prev = f'<a href="{days[i + 1].stem}.html">← {days[i + 1].stem}</a>' if i + 1 < len(days) else ""
        nxt = f'<a href="{days[i - 1].stem}.html">{days[i - 1].stem} →</a>' if i > 0 else ""
        links = f'<a href="../index.html">Latest</a><a href="../archive.html">All days</a>{prev}{nxt}'
        (out / "days" / f"{day}.html").write_text(page(f.read_text(), day, links))
    latest = days[0]
    links = (f'<a href="archive.html">All days</a>'
             + (f'<a href="days/{days[1].stem}.html">← {days[1].stem}</a>' if len(days) > 1 else ""))
    (out / "index.html").write_text(page(latest.read_text(), latest.stem, links))
    items = "".join(f'<li><a href="days/{f.stem}.html">{f.stem}</a></li>' for f in days)
    (out / "archive.html").write_text(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>All reports</title><style>{CSS}'
        f'</style></head><body><header><h1>All daily reports</h1><span><a href="index.html">'
        f'Latest</a></span></header><div class="wrap"><main><section><ul>{items}</ul>'
        f'</section></main></div></body></html>')
    (out / ".nojekyll").write_text("")
    return out / "index.html"


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "history/reports")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "site")
    print(build(src, dst) or f"no reports in {src}")

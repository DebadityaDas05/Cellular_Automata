"""Build publication-ready LaTeX (.tex), standalone offline HTML (.html), and print-grade PDF (.pdf)
from multiclass/paper/MULTICLASS_PAPER.md — author 'Debaditya Das', no date, zero raw LaTeX leaks.
"""

from __future__ import annotations

import argparse
import base64
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown


PAPER_DIR = Path(__file__).resolve().parent
MULTICLASS_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
SRC_FIG_DIR = MULTICLASS_ROOT / "results" / "figures"
MD_PATH = PAPER_DIR / "MULTICLASS_PAPER.md"

TITLE = (
    "Synergistic Collapse, Path-Order Hysteresis, and Non-Monotonic Complexity "
    "Under Sequential Multi-Class Mixing of Robust Elementary Cellular Automata"
)
AUTHOR = "Debaditya Das"

FIG_NAMES = [
    "stage2_regimes_and_tiers.png",
    "stage2_m1_vs_m2_zlib.png",
    "ternary_contact_sheet.png",
    "ordering_impact_ternary.png",
    "stage3_quaternary_and_async.png",
]


def sync_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name in FIG_NAMES:
        src = SRC_FIG_DIR / name
        if src.exists():
            shutil.copy2(src, FIG_DIR / name)


def latex_inline_to_html(expr: str) -> str:
    """Convert inline LaTeX used in MULTICLASS_PAPER.md cleanly to offline HTML math."""
    s = expr.strip()

    # Escape literal braces and pipes FIRST
    s = s.replace(r"\{", "&#123;").replace(r"\}", "&#125;")
    s = s.replace("|", "&#124;")

    # Longest/compound commands BEFORE short prefixes
    s = s.replace(r"\leftrightarrow", "&harr;")
    s = s.replace(r"\iff", "&hArr;")
    s = s.replace(r"\mathbb{Z}", "&#x2124;")
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"<b>\1</b>", s)
    s = s.replace(r"\text{", r"\mathrm{")
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"<span class='rm'>\1</span>", s)
    s = re.sub(r"\\max", "max", s)
    s = re.sub(r"\\min", "min", s)
    s = s.replace(r"\dots", "&hellip;")
    s = s.replace(r"\cdot", "&middot;")
    s = s.replace(r"\times", "&times;")
    s = s.replace(r"\ne", "&ne;")
    s = s.replace(r"\equiv", "&equiv;")
    s = s.replace(r"\le", "&le;")
    s = s.replace(r"\ge", "&ge;")
    s = s.replace(r"\approx", "&approx;")
    s = s.replace(r"\to", "&rarr;")
    s = s.replace(r"\in", "&isin;")
    s = s.replace(r"\notin", "&notin;")
    s = s.replace(r"\alpha", "&alpha;")
    s = s.replace(r"\rho", "&rho;")
    s = s.replace(r"\Delta", "&Delta;")
    s = s.replace(r"\%", "%")
    s = s.replace(r"\,", "&thinsp;")
    s = s.replace(r"\;", " ")
    s = s.replace(r"\!", "")
    s = s.replace(r"\bigl", "").replace(r"\bigr", "")
    s = s.replace("{,}", ",")

    # Subscripts & superscripts
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)

    s = s.replace("{", "").replace("}", "")
    return f"<span class='math'>{s}</span>"


def convert_display_math(md_text: str) -> str:
    replacements = {
        r"$$x_i(t+1) = f_{R_i}\!\bigl(x_{i-1}(t),\, x_i(t),\, x_{i+1}(t)\bigr),$$": (
            "<div class='eq'><i>x<sub>i</sub></i>(<i>t</i> + 1) = "
            "<i>f<sub>R<sub>i</sub></sub></i>(<i>x</i><sub><i>i</i>&minus;1</sub>(<i>t</i>), "
            "<i>x<sub>i</sub></i>(<i>t</i>), <i>x</i><sub><i>i</i>+1</sub>(<i>t</i>)),"
            "<span class='eqno'>(1)</span></div>"
        ),
        r"$$\frac{N - W_{\text{obs}}}{2} \ge T_{\text{total}} \iff N \ge W_{\text{obs}} + 2 T_{\text{total}}.$$": (
            "<div class='eq'>"
            "<span class='frac'><span class='num'><i>N</i> &minus; <i>W</i><sub>obs</sub></span>"
            "<span class='den'>2</span></span> &ge; <i>T</i><sub>total</sub>"
            " &nbsp;&hArr;&nbsp; <i>N</i> &ge; <i>W</i><sub>obs</sub> + 2<i>T</i><sub>total</sub>."
            "<span class='eqno'>(2)</span></div>"
        ),
        r"$$v = \max\!\left(0,\; \frac{w(T_{\text{eval}}) - 1}{2(T_{\text{eval}} - 1)}\right),$$": (
            "<div class='eq'><i>v</i> = max<span class='big'>(</span>0,&nbsp;"
            "<span class='frac'><span class='num'><i>w</i>(<i>T</i><sub>eval</sub>) &minus; 1</span>"
            "<span class='den'>2(<i>T</i><sub>eval</sub> &minus; 1)</span></span>"
            "<span class='big'>)</span>,<span class='eqno'>(3)</span></div>"
        ),
    }
    for k, v in replacements.items():
        md_text = md_text.replace(k, v)
    return md_text


def prepare_latex(md_text: str) -> Path:
    """Export Overleaf-ready LaTeX manuscript via pandoc (with author 'Debaditya Das', no date)."""
    tex_md = re.sub(r"^# [^\n]+\n\nDebaditya Das\n\n", "", md_text, count=1)
    tex_md = tex_md.replace("../results/figures/", "figures/")
    # Ensure blank line before lists after colon lines
    tex_md = re.sub(r"(:\s*\r?\n)(- )", r"\1\n\2", tex_md)
    # Escape pipes inside inline math in Markdown table headers
    front = (
        f"---\n"
        f"title: \"{TITLE}\"\n"
        f"author: \"{AUTHOR}\"\n"
        f"date: \"\"\n"
        f"documentclass: article\n"
        f"fontsize: 11pt\n"
        f"geometry: margin=0.85in\n"
        f"---\n\n"
    )
    tmp_md = PAPER_DIR / "_pandoc_tmp.md"
    tmp_md.write_text(front + tex_md, encoding="utf-8")

    tex_path = PAPER_DIR / "multiclass_paper.tex"
    header_tex = PAPER_DIR / "_header_tmp.tex"
    header_tex.write_text(
        "\\usepackage{float}\n\\setlength{\\parskip}{0.45em}\n\\setlength{\\parindent}{0pt}\n\\date{}\n",
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                "pandoc",
                str(tmp_md),
                "--standalone",
                "-H",
                str(header_tex),
                "-o",
                str(tex_path),
            ],
            check=True,
        )
    finally:
        tmp_md.unlink(missing_ok=True)
        header_tex.unlink(missing_ok=True)

    # Guarantee empty date and clean title block
    tex = tex_path.read_text(encoding="utf-8")
    tex = re.sub(r"\\date\{[^}]*\}", r"\\date{}", tex)
    tex_path.write_text(tex, encoding="utf-8")
    return tex_path


PRINT_CSS = r"""
@page {
  size: A4 portrait;
  margin: 15.5mm 16mm 16.5mm 16mm;
  @bottom-center {
    content: counter(page);
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9pt;
    color: #555;
  }
}
* { box-sizing: border-box; }
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 9.65pt;
  line-height: 1.42;
  color: #111;
  max-width: 178mm;
  margin: 0 auto;
  text-align: justify;
  hyphens: auto;
}
header.paper-head {
  text-align: center;
  margin: 4pt 0 18pt 0;
  padding-bottom: 10pt;
  border-bottom: 1pt solid #bbb;
}
header.paper-head h1.title {
  font-size: 16pt;
  line-height: 1.28;
  font-weight: 700;
  margin: 0 0 8pt 0;
  color: #111;
}
header.paper-head .author {
  font-size: 11.2pt;
  color: #222;
  margin: 0;
  font-weight: 400;
}
h1, h2, h3, h4 {
  font-family: Georgia, "Times New Roman", serif;
  color: #111;
  text-align: left;
  break-after: avoid;
  page-break-after: avoid;
}
h2 {
  font-size: 12pt;
  font-weight: 700;
  margin: 16pt 0 6pt 0;
  border-bottom: 0.7pt solid #888;
  padding-bottom: 2pt;
}
h3 {
  font-size: 10.6pt;
  font-weight: 700;
  margin: 12pt 0 4pt 0;
}
h4 {
  font-size: 10pt;
  font-weight: 700;
  font-style: italic;
  margin: 9pt 0 3pt 0;
}
p { margin: 0 0 6.5pt 0; }
ul, ol { margin: 3pt 0 6pt 18pt; padding: 0; text-align: left; }
li { margin-bottom: 2.2pt; }
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 8.6pt;
  background: #f3f4f6;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8pt 0 11pt 0;
  font-size: 8.3pt;
  line-height: 1.32;
  text-align: left;
  break-inside: avoid;
  page-break-inside: avoid;
}
thead { display: table-header-group; }
th {
  border-top: 1.2pt solid #222;
  border-bottom: 0.8pt solid #222;
  padding: 4pt 4.5pt;
  font-weight: 700;
  background: #f8f9fa;
}
td {
  border-bottom: 0.4pt solid #ddd;
  padding: 3.3pt 4.5pt;
  vertical-align: top;
}
tbody tr:last-child td { border-bottom: 1.1pt solid #222; }
figure {
  margin: 11pt 0 13pt 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure img {
  max-width: 100%;
  height: auto;
  border: 0.4pt solid #ddd;
}
figcaption {
  font-size: 8.5pt;
  line-height: 1.34;
  color: #333;
  text-align: left;
  margin-top: 4pt;
  padding: 0 4pt;
}
.math { font-style: italic; }
.math .rm { font-style: normal; }
.math sub, .math sup { font-style: normal; font-size: 72%; }
.eq {
  position: relative;
  text-align: center;
  margin: 8pt 0 10pt 0;
  font-style: italic;
  break-inside: avoid;
}
.eq .eqno {
  position: absolute;
  right: 0;
  top: 50%;
  transform: translateY(-50%);
  font-style: normal;
  font-size: 9.5pt;
}
.frac {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  vertical-align: middle;
  margin: 0 2pt;
  font-size: 92%;
}
.frac .num { border-bottom: 0.7pt solid #111; padding: 0 3pt 1pt 3pt; }
.frac .den { padding: 1pt 3pt 0 3pt; }
.big { font-size: 155%; font-style: normal; vertical-align: middle; }
hr { border: 0; border-top: 0.6pt solid #ddd; margin: 12pt 0; }
"""


def build_html(md_text: str) -> Path:
    body = re.sub(r"^# [^\n]+\n\nDebaditya Das\n\n", "", md_text, count=1)
    body = convert_display_math(body)
    body = re.sub(r"\$([^$\n]+)\$", lambda m: latex_inline_to_html(m.group(1)), body)
    # Ensure blank line before lists following colon lines
    body = re.sub(r"(:\s*\r?\n)(- )", r"\1\n\2", body)

    html_body = markdown.markdown(body, extensions=["tables", "fenced_code"])

    fig_counter = {"n": 0}

    def _embed_img_p(m: re.Match[str]) -> str:
        tag = m.group(1)
        alt_m = re.search(r'alt="([^"]*)"', tag)
        src_m = re.search(r'src="([^"]*)"', tag)
        if not src_m:
            return m.group(0)
        alt = alt_m.group(1) if alt_m else ""
        fname = Path(src_m.group(1)).name
        fpath = FIG_DIR / fname
        fig_counter["n"] += 1
        if not fpath.exists():
            return m.group(0)
        b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        return (
            f"<figure>"
            f"<img src='data:image/png;base64,{b64}' alt='{alt}' />"
            f"<figcaption><b>Figure {fig_counter['n']}.</b> {alt}.</figcaption>"
            f"</figure>"
        )

    html_body = re.sub(r"<p>(<img [^>]+>)</p>", _embed_img_p, html_body)

    doc = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='UTF-8' />\n"
        f"<title>{TITLE}</title>\n<style>{PRINT_CSS}</style>\n</head>\n<body>\n"
        f"<header class='paper-head'><h1 class='title'>{TITLE}</h1>"
        f"<p class='author'>{AUTHOR}</p></header>\n"
        f"{html_body}\n</body>\n</html>\n"
    )
    html_path = PAPER_DIR / "multiclass_paper.html"
    html_path.write_text(doc, encoding="utf-8")
    return html_path


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.exists() else edge
    with tempfile.TemporaryDirectory() as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    sync_figures()
    md_text = MD_PATH.read_text(encoding="utf-8")
    tex_path = prepare_latex(md_text)
    html_path = build_html(md_text)
    print(f"Saved LaTeX: {tex_path} ({tex_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved HTML:  {html_path} ({html_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if not args.no_pdf:
        pdf_path = PAPER_DIR / "multiclass_paper.pdf"
        pdf_path.unlink(missing_ok=True)
        print_pdf(html_path.resolve(), pdf_path.resolve())
        print(f"Saved PDF:   {pdf_path} ({pdf_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()

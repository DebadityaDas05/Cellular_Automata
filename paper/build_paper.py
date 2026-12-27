"""Build publication-ready LaTeX (.tex), standalone HTML (.html), and print-grade PDF (.pdf)
from RESEARCH_REPORT.md — 100% offline, with author 'Debaditya Das', no date, no raw LaTeX leaks.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
MD_PATH = ROOT / "RESEARCH_REPORT.md"

TITLE = (
    "Dynamical Robustness, Regime Transitions, and Asynchronous Convergence "
    "Under Deterministic Spatial Mixing of Elementary Cellular Automata"
)
AUTHOR = "Debaditya Das"


def sync_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        ROOT / "results" / "mode1" / "figures" / "sync_baseline_overview.png",
        ROOT / "results" / "mode1" / "figures" / "sync_robustness_matrices_k5.png",
        ROOT / "results" / "mode1" / "figures" / "robustness_vs_k.png",
        ROOT / "results" / "mode1" / "figures" / "contact_sheet_mode1_k5.png",
        ROOT / "results" / "mode2" / "figures" / "mode1_vs_mode2_scatter.png",
        ROOT / "results" / "mode2" / "figures" / "uniform_regime_breakdown.png",
        ROOT / "results" / "mode2" / "figures" / "mode2_matrices.png",
        ROOT / "results" / "mode2" / "figures" / "mode2_top_emergent.png",
        ROOT / "results" / "mode2" / "figures" / "async_mix_summary.png",
        ROOT / "results" / "mode2" / "figures" / "async_robustness_funnel.png",
    ]
    for src in sources:
        if src.exists():
            shutil.copy2(src, FIG_DIR / src.name)


def latex_inline_to_html(expr: str) -> str:
    """Convert inline LaTeX expressions used in RESEARCH_REPORT.md to clean offline HTML math."""
    s = expr.strip()

    # Escape literal braces and absolute-value pipes BEFORE stripping LaTeX grouping braces / markdown parsing
    s = s.replace(r"\{", "&#123;").replace(r"\}", "&#125;")
    s = s.replace("|", "&#124;")

    # Specific compound forms & longer commands FIRST (so \le never eats \leftrightarrow!)
    s = s.replace(r"\leftrightarrow", "&harr;")
    s = s.replace(r"\mathcal{R}_{88}", "&#x211B;<sub>88</sub>")
    s = s.replace(r"\mathbb{Z}", "&#x2124;")
    s = s.replace(r"\Pr(T_c > t)", "Pr(<i>T</i><sub><i>c</i></sub> &gt; <i>t</i>)")
    s = s.replace(r"\text{RMST}(H) = \int_0^H S(t)\,dt", "RMST(<i>H</i>) = &int;<sub>0</sub><sup><i>H</i></sup> <i>S</i>(<i>t</i>) <i>dt</i>")
    s = s.replace(r"\mathbf{1}", "<b>1</b>")
    s = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"<span class='rm'>\1</span>", s)
    s = re.sub(r"\\max", "max", s)
    s = re.sub(r"\\min", "min", s)
    s = re.sub(r"\\log_2", "log<sub>2</sub>", s)
    s = re.sub(r"\\sum_\{([^}]*)\}", r"&sum;<sub>\1</sub>", s)
    s = re.sub(r"\\sum", "&sum;", s)
    s = re.sub(r"\\int_0\^H", "&int;<sub>0</sub><sup><i>H</i></sup>", s)
    s = re.sub(r"\\langle\s*", "&lang;", s)
    s = re.sub(r"\s*\\rangle", "&rang;", s)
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
    s = s.replace(r"\subset", "&sub;")
    s = s.replace(r"\infty", "&infin;")
    s = s.replace(r"\alpha", "&alpha;")
    s = s.replace(r"\rho", "&rho;")
    s = s.replace(r"\Delta", "&Delta;")
    s = s.replace(r"\,", "&thinsp;")
    s = s.replace(r"\;", " ")
    s = s.replace("{,}", ",")
    s = s.replace(r"\%", "%")

    # Simple subscripts & superscripts
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)

    # Clean up remaining braces around single symbols
    s = s.replace("{", "").replace("}", "")
    return f"<span class='math'>{s}</span>"


def convert_display_math(md_text: str) -> str:
    """Replace the known display equations cleanly with crisp CSS math blocks."""
    replacements = {
        r"$$N \ge k + 4T.$$": (
            "<div class='eq'><i>N</i> &ge; <i>k</i> + 4<i>T</i>. <span class='eqno'>(1)</span></div>"
        ),
        (
            "$$x_i^{A,B}(1) = \\begin{cases} f_B(x_{i-1}(0), x_i(0), x_{i+1}(0)), & i \\in I_k, \\\\ "
            "f_A(x_{i-1}(0), x_i(0), x_{i+1}(0)), & i \\notin I_k, \\end{cases}$$"
        ): (
            "<div class='eq'><i>x<sub>i</sub><sup>A,B</sup></i>(1) = "
            "<span class='cases'><span><i>f<sub>B</sub></i>(<i>x</i><sub><i>i</i>&minus;1</sub>(0), <i>x<sub>i</sub></i>(0), <i>x</i><sub><i>i</i>+1</sub>(0)), &nbsp; <i>i</i> &isin; <i>I<sub>k</sub></i>,</span>"
            "<span><i>f<sub>A</sub></i>(<i>x</i><sub><i>i</i>&minus;1</sub>(0), <i>x<sub>i</sub></i>(0), <i>x</i><sub><i>i</i>+1</sub>(0)), &nbsp; <i>i</i> &notin; <i>I<sub>k</sub></i>,</span></span>"
            "<span class='eqno'>(2)</span></div>"
        ),
        (
            "$$x_i^{A,B}(t+1) = \\begin{cases} f_B(x_{i-1}^{A,B}(t), x_i^{A,B}(t), x_{i+1}^{A,B}(t)), & i \\in F, \\\\ "
            "f_A(x_{i-1}^{A,B}(t), x_i^{A,B}(t), x_{i+1}^{A,B}(t)), & i \\in F^c. \\end{cases}$$"
        ): (
            "<div class='eq'><i>x<sub>i</sub><sup>A,B</sup></i>(<i>t</i>+1) = "
            "<span class='cases'><span><i>f<sub>B</sub></i>(<i>x</i><sub><i>i</i>&minus;1</sub><sup><i>A,B</i></sup>(<i>t</i>), <i>x<sub>i</sub><sup>A,B</sup></i>(<i>t</i>), <i>x</i><sub><i>i</i>+1</sub><sup><i>A,B</i></sup>(<i>t</i>)), &nbsp; <i>i</i> &isin; <i>F</i>,</span>"
            "<span><i>f<sub>A</sub></i>(<i>x</i><sub><i>i</i>&minus;1</sub><sup><i>A,B</i></sup>(<i>t</i>), <i>x<sub>i</sub><sup>A,B</sup></i>(<i>t</i>), <i>x</i><sub><i>i</i>+1</sub><sup><i>A,B</i></sup>(<i>t</i>)), &nbsp; <i>i</i> &isin; <i>F<sup>c</sup></i>.</span></span>"
            "<span class='eqno'>(3)</span></div>"
        ),
        r"$$v = \max\!\left(0,\; \frac{w(T) - k}{2(T - 1)}\right),$$": (
            "<div class='eq'><i>v</i> = max&#x2061;<span class='paren'>(</span>0, "
            "<span class='frac'><span class='num'><i>w</i>(<i>T</i>) &minus; <i>k</i></span>"
            "<span class='den'>2(<i>T</i> &minus; 1)</span></span>"
            "<span class='paren'>)</span>, <span class='eqno'>(4)</span></div>"
        ),
    }
    out = md_text
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def prepare_latex(md_text: str) -> Path:
    """Create clean standalone LaTeX manuscript via pandoc (author Debaditya Das, no date, booktabs)."""
    body_md = md_text
    # Remove top H1 title + author line because pandoc YAML frontmatter generates \title/\author/\date{}
    body_md = re.sub(r"^# [^\n]+\n\nDebaditya Das\n\n", "", body_md, count=1)
    # Point images to figures/<name>.png relative to paper/
    body_md = re.sub(
        r"results/(?:mode1|mode2)/figures/([A-Za-z0-9_.-]+\.png)",
        r"figures/\1",
        body_md,
    )
    # Strip bold from **Keywords:** only? Leave clean academic style
    temp_md = PAPER_DIR / "_tmp_paper.md"
    frontmatter = (
        "---\n"
        f'title: "{TITLE}"\n'
        f'author: "{AUTHOR}"\n'
        'date: ""\n'
        "geometry: margin=0.9in\n"
        "fontsize: 11pt\n"
        "colorlinks: true\n"
        "linkcolor: black\n"
        "urlcolor: black\n"
        "---\n\n"
    )
    temp_md.write_text(frontmatter + body_md, encoding="utf-8")

    tex_path = PAPER_DIR / "research_paper.tex"
    cmd = [
        "pandoc",
        str(temp_md),
        "-f",
        "markdown+tex_math_dollars+pipe_tables",
        "-t",
        "latex",
        "-s",
        "--wrap=preserve",
        "-o",
        str(tex_path),
    ]
    subprocess.run(cmd, check=True)
    temp_md.unlink(missing_ok=True)
    # Ensure \date{} is completely empty so no date ever renders
    tex = tex_path.read_text(encoding="utf-8")
    tex = re.sub(r"\\date\{[^}]*\}", r"\\date{}", tex)
    tex_path.write_text(tex, encoding="utf-8")
    return tex_path


def build_html_and_pdf(md_text: str, do_pdf: bool = True) -> tuple[Path, Path]:
    body_md = md_text
    # Remove title + author (rendered cleanly in academic header block)
    body_md = re.sub(r"^# [^\n]+\n\nDebaditya Das\n\n", "", body_md, count=1)

    # Convert display math first
    body_md = convert_display_math(body_md)

    # Replace inline $...$ math with clean offline HTML math (protect currency? none in report)
    body_md = re.sub(r"\$([^$\n]+)\$", lambda m: latex_inline_to_html(m.group(1)), body_md)

    # Convert markdown to HTML
    html_body = markdown.markdown(body_md, extensions=["tables", "sane_lists"])

    # Replace image tags with base64-embedded figures & numbered figure captions
    fig_counter = {"n": 0}

    def _embed_img(m: re.Match[str]) -> str:
        alt = m.group(1)
        src = m.group(2)
        fname = Path(src).name
        fpath = FIG_DIR / fname
        fig_counter["n"] += 1
        if not fpath.exists():
            return m.group(0)
        b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        return (
            f"<figure>"
            f"<img src='data:image/png;base64,{b64}' alt='{alt}' />"
            f"<figcaption>Figure {fig_counter['n']}. {alt}.</figcaption>"
            f"</figure>"
        )

    # Fix markdown figure captions (allow flexible attribute order from Python-Markdown)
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
            f"<figcaption>Figure {fig_counter['n']}. {alt}.</figcaption>"
            f"</figure>"
        )

    html_body = re.sub(r"<p>(<img [^>]+>)</p>", _embed_img_p, html_body)

    # Add Table captions right before tables
    table_captions = [
        "Table 1. Homogeneous synchronous baseline observables across the 88 minimal representative ECAs grouped by literature Wolfram class.",
        "Table 2. Weighted conditional Mode 1 perturbation metrics by Wolfram class across foreign block widths k.",
        "Table 3. Pearson correlation between Mode 1 summary observables and conditional containment rate across all 88 rules (k in {1, 3, 5}).",
        "Table 4. Robustness gate threshold sensitivity across Mode 1 synchronous, Mode 2 synchronous (m = 1), and coupled-noise asynchronous containment.",
        "Table 5. Class II rules that passed Mode 1 transient robustness (threshold 0.90) but collapsed under Mode 2 persistent single-column forcing.",
        "Table 6. Macroscopic mixing regime distribution across all 7,656 directed pairs and six uniform foreign column spacings (N = 1024).",
        "Table 7. Strongest distinct emergent complexity pairs formed solely from Class II parent rules (uniform periodic mixing, N = 1024).",
        "Table 8. Selected order-induced suppression pairs where sparse or alternating Class II inclusions collapse Class III or IV rules into uniform states.",
        "Table 9. Equalized-horizon homogeneous asynchronous convergence of the 39 Mode-2 robust base rules (N = 1024, H = 2,000 effective sweeps).",
        "Table 10. Mean fixed-point convergence fraction, residual activity, and normalized compression ratio for 39 × 87 Mode 2 asynchronous mixing (N = 1024, H = 500 effective sweeps).",
        "Table 11. Coupled-noise asynchronous containment (m = 1, N = 1024, H = 250 effective sweeps) for representative α-sensitive rules and the three rules failing under asynchronous updating.",
    ]
    tbl_idx = {"i": 0}

    def _cap_table(m: re.Match[str]) -> str:
        i = tbl_idx["i"]
        tbl_idx["i"] += 1
        cap = table_captions[i] if i < len(table_captions) else f"Table {i + 1}."
        return f"<div class='table-wrap'><p class='tcap'>{cap}</p>{m.group(0)}</div>"

    html_body = re.sub(r"<table>.*?</table>", _cap_table, html_body, flags=re.S)

    # Also format Abstract nicely without heavy styling
    html_body = html_body.replace(
        "<h2>Abstract</h2>",
        "<section class='abstract'><h2>Abstract</h2>",
    )
    html_body = html_body.replace(
        "<hr />\n<h2>1. Introduction</h2>",
        "</section>\n<h2>1. Introduction</h2>",
    )
    # Remove stray horizontal rules for clean journal layout
    html_body = html_body.replace("<hr />", "")

    css = """
    @page {
      size: A4;
      margin: 20mm 18mm 20mm 18mm;
      @bottom-center {
        content: counter(page);
        font-family: Georgia, "Times New Roman", serif;
        font-size: 9pt;
        color: #444;
      }
    }
    * { box-sizing: border-box; }
    body {
      font-family: Georgia, "Times New Roman", serif;
      font-size: 10.2pt;
      line-height: 1.48;
      color: #111;
      max-width: 174mm;
      margin: 0 auto;
      padding: 0;
      text-align: justify;
      hyphens: auto;
    }
    header.paper-head {
      text-align: center;
      margin-bottom: 18pt;
      padding-bottom: 10pt;
      border-bottom: 0.75pt solid #888;
    }
    header.paper-head h1 {
      font-size: 15.8pt;
      line-height: 1.25;
      font-weight: normal;
      margin: 0 0 10pt 0;
      letter-spacing: 0.1px;
    }
    header.paper-head .author {
      font-size: 11.5pt;
      color: #222;
      margin: 0;
    }
    section.abstract {
      margin: 0 10mm 14pt 10mm;
      font-size: 9.4pt;
      line-height: 1.42;
    }
    section.abstract h2 {
      text-align: center;
      font-size: 10pt;
      font-variant: small-caps;
      letter-spacing: 0.6px;
      margin: 0 0 6pt 0;
      border: none;
    }
    h2 {
      font-size: 12pt;
      font-weight: bold;
      margin: 16pt 0 6pt 0;
      page-break-after: avoid;
      text-align: left;
    }
    h3 {
      font-size: 10.5pt;
      font-weight: bold;
      margin: 11pt 0 4pt 0;
      page-break-after: avoid;
      text-align: left;
    }
    h4 {
      font-size: 10pt;
      font-style: italic;
      font-weight: normal;
      margin: 9pt 0 3pt 0;
      page-break-after: avoid;
      text-align: left;
    }
    p { margin: 0 0 6.5pt 0; }
    ul, ol { margin: 4pt 0 8pt 18pt; padding: 0; }
    li { margin-bottom: 2.5pt; }
    strong { font-weight: bold; }
    .math { font-family: Georgia, "Times New Roman", serif; }
    .math .rm { font-style: normal; }
    .eq {
      display: flex;
      justify-content: center;
      align-items: center;
      position: relative;
      margin: 9pt 0;
      font-size: 10pt;
      text-align: center;
      page-break-inside: avoid;
    }
    .eq .eqno {
      position: absolute;
      right: 0;
      font-style: normal;
      color: #333;
    }
    .cases {
      display: inline-flex;
      flex-direction: column;
      align-items: flex-start;
      border-left: 1.5pt solid #222;
      padding-left: 7pt;
      margin-left: 5pt;
      text-align: left;
      line-height: 1.4;
    }
    .frac {
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      vertical-align: middle;
      margin: 0 3pt;
      font-size: 9pt;
    }
    .frac .num { border-bottom: 0.7pt solid #111; padding: 0 3pt 1pt 3pt; }
    .frac .den { padding: 1pt 3pt 0 3pt; }
    .paren { font-size: 14pt; font-weight: normal; vertical-align: middle; margin: 0 1pt; }
    .table-wrap {
      margin: 10pt 0 12pt 0;
      page-break-inside: avoid;
    }
    p.tcap {
      font-size: 8.8pt;
      text-align: left;
      margin: 0 0 3.5pt 0;
      color: #222;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 8.2pt;
      line-height: 1.3;
      border-top: 1.1pt solid #111;
      border-bottom: 1.1pt solid #111;
    }
    thead th {
      border-bottom: 0.6pt solid #333;
      padding: 4pt 4pt;
      font-weight: bold;
      text-align: right;
      vertical-align: bottom;
    }
    thead th:first-child { text-align: left; }
    tbody td {
      padding: 3pt 4pt;
      text-align: right;
      vertical-align: top;
      border-bottom: 0.25pt solid #e5e5e5;
    }
    tbody td:first-child { text-align: left; }
    tbody tr:last-child td { border-bottom: none; }
    figure {
      margin: 11pt 0 12pt 0;
      text-align: center;
      page-break-inside: avoid;
    }
    figure img {
      max-width: 100%;
      max-height: 115mm;
      height: auto;
      display: block;
      margin: 0 auto 4pt auto;
    }
    figcaption {
      font-size: 8.6pt;
      color: #333;
      text-align: left;
      line-height: 1.35;
      margin: 0 2mm;
    }
    """

    html = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n"
        "<meta charset='UTF-8' />\n"
        f"<title>{TITLE}</title>\n"
        f"<style>{css}</style>\n</head>\n<body>\n"
        f"<header class='paper-head'><h1>{TITLE}</h1><p class='author'>{AUTHOR}</p></header>\n"
        f"{html_body}\n"
        "</body>\n</html>\n"
    )
    html_path = PAPER_DIR / "research_paper.html"
    html_path.write_text(html, encoding="utf-8")

    pdf_path = PAPER_DIR / "research_paper.pdf"
    if do_pdf:
        print_pdf(html_path, pdf_path)
    return html_path, pdf_path


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    import tempfile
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
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    sync_figures()
    md_text = MD_PATH.read_text(encoding="utf-8")
    tex_path = prepare_latex(md_text)
    html_path, pdf_path = build_html_and_pdf(md_text, do_pdf=not args.no_pdf)
    print(f"Saved LaTeX: {tex_path} ({tex_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved HTML:  {html_path} ({html_path.stat().st_size / (1024*1024):.2f} MB)")
    if not args.no_pdf:
        print(f"Saved PDF:   {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()

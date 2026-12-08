"""Build the IEEE TVT Word manuscript from the LaTeX source.

pandoc alone loses equation numbers, cross-references, numbered citations and the algorithm, so this script
(1) resolves every \\ref/\\eqref from the compiled .aux file, (2) numbers equations and captions IEEE-style,
(3) turns \\cite into [n] and the bibliography into an [n]-list, (4) rewrites the algorithm as a numbered list,
then runs pandoc and (5) applies an IEEE-like Word layout: Times New Roman 10 pt, single-column title block,
two-column body, wide tables and figures in single-column sections.
"""
import re, subprocess, copy, os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
AUX = os.path.join(HERE, "main_tvt.aux")   # run pdflatex on main_tvt.tex first to create it


def inline(fn):
    s = open(os.path.join(HERE, fn)).read()
    return re.sub(r"\\input\{([^}]+)\}", lambda m: inline(m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"), s)


labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", open(AUX).read()))
s = inline("main_tvt.tex")
body = s[s.index("\\begin{document}"):]

# ---------- citations -> [n]
order = re.findall(r"\\bibitem\{([^}]+)\}", body)
num = {k: i + 1 for i, k in enumerate(order)}


def cite(m):
    ns = sorted(num[k.strip()] for k in m.group(1).split(","))
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
        out.append(f"[{ns[i]}]" if j == i else (f"[{ns[i]}], [{ns[j]}]" if j == i + 1 else f"[{ns[i]}]--[{ns[j]}]"))
        i = j + 1
    return ", ".join(out)


body = re.sub(r"\\cite\{([^}]*)\}", cite, body)

# ---------- equation numbers: label inside equation -> \qquad (n)
def eqnum(m):
    return re.sub(r"\\label\{(eq:[^}]+)\}", lambda q: r"\qquad(" + labels[q.group(1)] + ")", m.group(0))
body = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", eqnum, body, flags=re.S)

# ---------- captions: Fig. n. / TABLE N
def caption(m):
    env, inner = m.group(1), m.group(2)
    lab = re.search(r"\\label\{([^}]+)\}", inner)
    n = labels.get(lab.group(1), "?") if lab else "?"
    rep = ("\\caption{Fig.~" + n + ". ") if env.startswith("figure") else ("\\caption{TABLE " + n + ". ")
    inner = re.sub(r"\\caption\{", lambda _m: rep, inner, count=1)
    return f"\\begin{{{env}}}{inner}\\end{{{env}}}"
body = re.sub(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", caption, body, flags=re.S)
body = body.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}").replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")

# ---------- remaining refs
body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(" + labels.get(m.group(1), "?") + ")", body)
body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), body)

# ---------- algorithm -> numbered list
def algo(m):
    a = m.group(0)
    cap = re.search(r"\\caption\{(.*?)\}\\label", a, re.S).group(1)
    n = labels.get("alg:crleo", "1")
    lines = []
    req = re.search(r"\\REQUIRE (.*?)\n", a).group(1)
    for tok in re.findall(r"\\(STATE|IF|ELSIF|ELSE|ENDIF)\s*(\{.*?\}(?=\s*\n)|[^\n]*)", a):
        kind, txt = tok
        txt = txt.strip()
        if kind in ("IF", "ELSIF"): txt = txt[1:-1] if txt.startswith("{") else txt
        txt = txt.replace("\\AND", "and")
        lines.append({"STATE": txt, "IF": f"\\textbf{{if}} {txt} \\textbf{{then}}", "ELSIF": f"\\textbf{{else if}} {txt} \\textbf{{then}}",
                      "ELSE": "\\textbf{else}", "ENDIF": "\\textbf{end if}"}[kind])
    items = "\n".join(f"\\item {l}" for l in lines)
    return (f"\\noindent\\textbf{{Algorithm {n}:}} {cap}\n\n\\noindent\\textbf{{Input:}} {req}\n\n"
            f"\\begin{{enumerate}}\n{items}\n\\end{{enumerate}}\n")
body = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", algo, body, flags=re.S)

# ---------- simple inline math -> plain text (OMML conversion of "\%" etc. is unreliable)
def plainmath(m):
    t = m.group(1)
    if re.fullmatch(r"[\s\d.,+\-\\%a-z{}^<>=~()]*", t) and not re.search(r"\\(?!%|times|pm|le|leq|ge|geq|approx|cdot|,)[a-zA-Z]", t):
        r = (t.replace("\\%", "\\%").replace("\\times", "×").replace("\\pm", "±").replace("\\leq", "≤").replace("\\le", "≤")
               .replace("\\geq", "≥").replace("\\ge", "≥").replace("\\approx", "≈").replace("\\cdot", "·").replace("\\,", " ")
               .replace("^{", "^").replace("{", "").replace("}", "").replace("-", "−").replace("~", " "))
        r = re.sub(r"10\^(−?\d+)", lambda q: "10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] if c.isdigit() else "⁻" for c in q.group(1)), r)
        return r
    return m.group(0)
body = re.sub(r"(?<![\\$])\$([^$]+?)\$", plainmath, body)

# ---------- IEEE macros, resize wrappers, bibliography, bios
body = body.replace(r"\IEEEPARstart{S}{ixth-generation}", "Sixth-generation")
body = body.replace(r"~\IEEEmembership{Member,~IEEE}", r" \textit{Member, IEEE}")
body = re.sub(r"\\markboth\{.*?\}%?\n\{.*?\}\n", "", body, flags=re.S)
body = body.replace(r"\IEEEpeerreviewmaketitle", "")
body = re.sub(r"%\n\\thanks\{The authors are with.*?\}\}", "}", body, count=1, flags=re.S)
body = body.replace(r"\resizebox{\linewidth}{!}{\begin{tabular}", r"\begin{tabular}").replace(r"\resizebox{\columnwidth}{!}{\begin{tabular}", r"\begin{tabular}")
body = re.sub(r"\\end\{tabular\}\}", r"\\end{tabular}", body)
body = re.sub(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", r"\\noindent\\textbf{\\textit{Index Terms}---}\1", body, flags=re.S)
body = body.replace(r"\begin{abstract}", r"\noindent\textbf{\textit{Abstract}---}").replace(r"\end{abstract}", "")
body = re.sub(r"\\begin\{IEEEbiographynophoto\}\{(.*?)\}(.*?)\\end\{IEEEbiographynophoto\}",
              lambda m: "\n\n\\noindent\\textbf{" + m.group(1) + "} " + m.group(2).strip() + "\n\n", body, flags=re.S)
bib = re.search(r"\\begin\{thebibliography\}\{\d+\}(.*?)\\end\{thebibliography\}", body, re.S)
refs = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|$)", bib.group(1), re.S)
reflist = "\\section*{References}\n\n" + "\n\n".join(f"\\noindent{{}}[{num[k]}] {t.strip()}" for k, t in refs) + "\n\n"
body = body[:bib.start()] + reflist + body[bib.end():]
body = body.replace(r"\section*{Standards documents}", r"\section*{Standards Documents}")

# title block (IEEEtran \thanks/\markboth are not understood by pandoc)
title = re.search(r"\\title\{(.*?)\}\n", s).group(1)
front = (f"\\begin{{center}}{{\\Large {title}}}\\end{{center}}\n\n"
         "\\begin{center}Anitha Julian, Ramya Devi R, and G. Arul Dalton, \\textit{Member, IEEE}\\end{center}\n\n"
         "\\noindent\\textit{Manuscript received XX XXXX 2026. [Funding statement: to be completed by the authors, or ``This work "
         "received no external funding.''] (Corresponding author: G. Arul Dalton.) The authors are with the Department of Computer "
         "Science and Engineering, Saveetha Engineering College, Chennai, Tamil Nadu, India (e-mail: anithajulia@saveetha.ac.in; "
         "ramyadevir@saveetha.ac.in; aruldalton@saveetha.ac.in). ORCID: A. Julian 0000-0002-8684-6220; R. Devi R "
         "0000-0002-0734-5402; G. A. Dalton 0000-0002-5981-7176.}\n\n")
AFFIL = (r"\begin{center}\small Department of Computer Science and Engineering, Saveetha Engineering College, Chennai, Tamil Nadu, India\\ "
         r"E-mail: anithajulia@saveetha.ac.in (ORCID 0000-0002-8684-6220); ramyadevir@saveetha.ac.in (ORCID 0000-0002-0734-5402); "
         r"aruldalton@saveetha.ac.in (ORCID 0000-0002-5981-7176). Corresponding author: G. Arul Dalton\end{center}" + "\n\n")
body = body.replace("\\maketitle", AFFIL, 1)
pre = "\\documentclass{article}\n\\usepackage{amsmath,amssymb,graphicx,booktabs}\n"
open(os.path.join(HERE, "_word_build.tex"), "w").write(pre + body)

# ---------- pandoc with an IEEE-like reference document
ref = os.path.join(HERE, "_ref.docx")
with open(ref, "wb") as fh:
    fh.write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout)
rd = Document(ref)
for st in rd.styles:
    try:
        st.font.name = "Times New Roman"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman") if st.element.rPr is not None and st.element.rPr.rFonts is not None else None
    except Exception:
        pass
sizes = {"Heading 4": 10, "Title": 22, "Author": 11, "Normal": 10, "Body Text": 10, "First Paragraph": 10, "Compact": 10, "Heading 1": 10, "Heading 2": 10, "Heading 3": 10,
         "Image Caption": 8, "Table Caption": 8, "Caption": 8, "Bibliography": 8}
for name, sz in sizes.items():
    try:
        st = rd.styles[name]; st.font.size = Pt(sz); st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None: rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
        for a in list(rf.attrib): del rf.attrib[a]
        for a in ("ascii", "hAnsi", "cs", "eastAsia"): rf.set(qn("w:" + a), "Times New Roman")
        if name.startswith("Heading"):
            st.font.bold = False; st.font.italic = name != "Heading 1"; st.font.small_caps = name == "Heading 1"
        pf = st.paragraph_format; pf.space_before = Pt(3 if not name.startswith("Heading") else 4); pf.space_after = Pt(2)
        if name == "Heading 1": pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if name in ("Body Text", "First Paragraph", "Normal", "Compact"):
            pf.space_before = Pt(0); pf.space_after = Pt(0); pf.line_spacing = 1.0
            if name == "Body Text": pf.first_line_indent = Inches(0.14)
    except KeyError:
        pass
for st in rd.styles:                                   # remove theme colours / theme fonts everywhere
    rpr = st.element.find(qn("w:rPr"))
    if rpr is None: continue
    c = rpr.find(qn("w:color"))
    if c is not None:
        for a in list(c.attrib): del c.attrib[a]
        c.set(qn("w:val"), "000000")
    rf = rpr.find(qn("w:rFonts"))
    if rf is not None:
        for a in list(rf.attrib): del rf.attrib[a]
        for a in ("ascii", "hAnsi", "cs", "eastAsia"): rf.set(qn("w:" + a), "Times New Roman")
rd.save(ref)
out = os.path.join(HERE, "CR-LEO_TVT_manuscript.docx")
subprocess.run(["pandoc", "_word_build.tex", "-o", out, f"--reference-doc={ref}", "--resource-path=."], cwd=HERE, check=True)

# ---------- layout: margins, numbered headings, sections (1 col title, 2 col body, 1 col wide floats)
d = Document(out)
WIDE = ("TABLE I.", "TABLE II.", "TABLE III.", "TABLE IV.", "TABLE V.", "TABLE VI.", "TABLE VII.", "Fig. 1.", "Fig. 2.", "Fig. 3.", "Fig. 4.")
roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
h1 = h2 = 0
for p in d.paragraphs:
    if p.style.name == "Heading 1" and p.text not in ("References", "Acknowledgment", "Standards Documents"):
        h2 = 0; p.runs[0].text = f"{roman[h1]}. " + p.runs[0].text if p.runs else p.text; h1 += 1
    elif p.style.name == "Heading 2":
        if p.runs: p.runs[0].text = f"{chr(65 + h2)}. " + p.runs[0].text
        h2 += 1


def sect(cols):
    s_ = OxmlElement("w:sectPr")
    t = OxmlElement("w:type"); t.set(qn("w:val"), "continuous"); s_.append(t)
    pg = OxmlElement("w:pgSz"); pg.set(qn("w:w"), "12240"); pg.set(qn("w:h"), "15840"); s_.append(pg)
    mar = OxmlElement("w:pgMar")
    for k, v in dict(top="1080", bottom="1440", left="900", right="900", header="720", footer="720", gutter="0").items(): mar.set(qn("w:" + k), v)
    s_.append(mar)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), "288"); s_.append(c)
    return s_


def break_after(el, cols):
    p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr"); ppr.append(sect(cols)); p.append(ppr)
    el.addnext(p); return p


bodyel = d.element.body
els = list(bodyel.iterchildren())
# 1) end of title block: after the Index Terms paragraph -> section with 1 column
for e in els:
    if e.tag == qn("w:p") and "Index Terms" in "".join(e.itertext()):
        break_after(e, 1); break
# 2) wide floats: wrap each (caption + table/figure) in a 1-column section
def text(e): return "".join(e.itertext()).replace("\xa0", " ").strip()
els = list(bodyel.iterchildren())
i = 0
while i < len(els):
    e = els[i]
    t = text(e)
    if e.tag == qn("w:p") and t.startswith(WIDE):
        # tables: caption paragraph precedes table; figures: image paragraph precedes caption
        start = e if t.startswith("TABLE") else els[i - 1]
        end = els[i + 1] if t.startswith("TABLE") and i + 1 < len(els) and els[i + 1].tag == qn("w:tbl") else e
        prev = start.getprevious()
        if prev is not None:
            break_after(prev, 2)          # close the preceding two-column text
        break_after(end, 1)               # the float itself as a one-column section
    i += 1
# 3) final section (document sectPr) = 2 columns
final = bodyel.find(qn("w:sectPr"))
newf = sect(2); newf.remove(newf.find(qn("w:type")))
if final is not None: bodyel.replace(final, newf)
else: bodyel.append(newf)
# tables: 7 pt, full width, content-sized columns
for tb in d.tables:
    tblPr = tb._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        x = tblPr.find(qn(tag))
        if x is not None: tblPr.remove(x)
    w_ = OxmlElement("w:tblW"); w_.set(qn("w:w"), "5000"); w_.set(qn("w:type"), "pct"); tblPr.append(w_)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tblPr.append(lay)
    for tc in tb._tbl.iter(qn("w:tcW")): tc.set(qn("w:type"), "auto"); tc.set(qn("w:w"), "0")
    grid = tb._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc in grid: gc.attrib.pop(qn("w:w"), None)
for tb in d.tables:
    for row in tb.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs: r.font.size = Pt(7)
# images: limit width
for shp in d.inline_shapes:
    w = Inches(6.9)
    if shp.width > w:
        shp.height = int(shp.height * w / shp.width); shp.width = w
for p in list(d.paragraphs):                      # drop empty paragraphs left by LaTeX markup
    if not p.text.strip() and not p._p.xpath(".//w:drawing|.//m:oMath|.//w:sectPr"):
        p._p.getparent().remove(p._p)
# Table VIII sits in one column: fixed column widths so the setting names do not wrap letter by letter
for tb in d.tables:
    prev = tb._tbl.getprevious()
    if prev is not None and "".join(prev.itertext()).replace("\xa0", " ").startswith("TABLE VIII."):
        widths = [1750, 820, 640, 480, 640, 480]
        tblPr = tb._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout"):
            x = tblPr.find(qn(tag))
            if x is not None: tblPr.remove(x)
        w_ = OxmlElement("w:tblW"); w_.set(qn("w:w"), str(sum(widths))); w_.set(qn("w:type"), "dxa"); tblPr.append(w_)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        mar = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e_ = OxmlElement("w:" + side); e_.set(qn("w:w"), "40"); e_.set(qn("w:type"), "dxa"); mar.append(e_)
        tblPr.append(mar)
        grid = tb._tbl.find(qn("w:tblGrid"))
        for gc, wv in zip(grid, widths): gc.set(qn("w:w"), str(wv))
        for row in tb.rows:
            for c, wv in zip(row.cells, widths):
                tcw = c._tc.get_or_add_tcPr().find(qn("w:tcW"))
                if tcw is None: tcw = OxmlElement("w:tcW"); c._tc.get_or_add_tcPr().append(tcw)
                tcw.set(qn("w:w"), str(wv)); tcw.set(qn("w:type"), "dxa")
small = False
for p in d.paragraphs:
    if p.style.name.startswith("Heading") and p.text.strip() == "References": small = True; continue
    if small:
        for r in p.runs: r.font.size = Pt(8)
        p.paragraph_format.space_after = Pt(0)
d.save(out)
print("wrote", out)

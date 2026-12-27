"""Shared loaders, era rule, palette and output helpers for the analysis outputs.

Run every script with `python -I <script>` from this folder: scratchpad/inspect.py
shadows the stdlib `inspect` module and breaks numpy if scratchpad/ is on sys.path.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

csv.field_size_limit(10**9)
sys.stdout.reconfigure(encoding="utf-8")

REV = Path(__file__).resolve().parent


def out(name):
    """Path for an output or intermediate file, routed into a subfolder of analysis/ by its name."""
    name = str(name)
    ext = name.rsplit(".", 1)[-1].lower()
    if name.startswith("validation_"):
        sub = "validation"
    elif name.startswith("purpose_coding"):
        sub = "purpose_coding"
    elif ext == "npy":
        sub = "cache"
    elif name.startswith("fig_"):
        sub = "figures" if ext in ("pdf", "png") else "figures/source_data"
    elif name.startswith("tab_"):
        sub = "tables" if ext == "tex" else "tables/source_data"
    elif name.startswith("para_"):
        sub = "text"
    elif name in ("numbers_log.csv", "environment.txt", "step0_inventory.md", "REPORT.md"):
        sub = ""
    else:
        sub = "data"
    p = REV / sub / name if sub else REV / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
SCR = REV.parent
DATA = SCR / "data"
SEED = 42

# Okabe-Ito subset, order validated with the dataviz validate_palette.js (light mode, all checks pass
# except a contrast WARN on orange/sky, which is why every figure also has direct labels or a CSV).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7"]
GREY = "#BBBBBB"
DARK = "#333333"

TRACKS = ["AI in Education", "Education", "Technology in Education"]
TRACK_SHORT = {"AI in Education": "AIEd", "Education": "Education", "Technology in Education": "Tech in Ed"}

# Era rule: an era covers [start, next start). A boundary year belongs to the era that STARTS in it
# (1965 -> CAI, 1975 -> ITS, 1995 -> Adaptive/Web, 2010 -> LA/EDM, 2015 -> DL/Multimodal, 2022 -> GenAI).
ERAS = [
    ("Conceptual Foundations", "Foundations", 1950, 1965),
    ("CAI", "CAI", 1965, 1975),
    ("ITS", "ITS", 1975, 1995),
    ("Adaptive/Web", "Adaptive/Web", 1995, 2010),
    ("LA/EDM", "LA/EDM", 2010, 2015),
    ("Deep Learning/Multimodal", "DL/Multimodal", 2015, 2022),
    ("GenAI", "GenAI", 2022, 2100),
]
ERA_ORDER = [e[1] for e in ERAS]
# full era names (as in _report_era_counts.json) for figures and tables: no abbreviations in public outputs
ERA_FULL = {  # as in Table II of the paper, with "AIEd" spelled out
    "Foundations": "Conceptual Foundations",
    "CAI": "Computer-Assisted Instruction",
    "ITS": "Intelligent Tutoring Systems",
    "Adaptive/Web": "Adaptive and Web-Based Learning",
    "LA/EDM": "Learning Analytics and Data Mining",
    "DL/Multimodal": "Deep Learning and Multimodal AI in Education",
    "GenAI": "Generative AI and Agentic Learning",
}
# periods as printed in Table II (shared boundary years); counting still follows the era rule above
ERA_YEARS = {"Foundations": "1950–1965", "CAI": "1965–1975", "ITS": "1975–1995", "Adaptive/Web": "1995–2010",
             "LA/EDM": "2010–2015", "DL/Multimodal": "2015–2022", "GenAI": "2022–2025"}
ERA_TICK = {  # two-line tick labels for narrow axes
    "Foundations": "Conceptual\nFoundations", "CAI": "Computer-Assisted\nInstruction",
    "ITS": "Intelligent Tutoring\nSystems", "Adaptive/Web": "Adaptive and\nWeb-Based Learning",
    "LA/EDM": "Learning Analytics\nand Data Mining", "DL/Multimodal": "Deep Learning\nand Multimodal",
    "GenAI": "Generative AI and\nAgentic Learning"}
ERA_TICK3 = {  # three-line version for dense column headers
    "Foundations": "Conceptual\nFoundations\n", "CAI": "Computer-\nAssisted\nInstruction",
    "ITS": "Intelligent\nTutoring\nSystems", "Adaptive/Web": "Adaptive and\nWeb-Based\nLearning",
    "LA/EDM": "Learning\nAnalytics and\nData Mining", "DL/Multimodal": "Deep\nLearning and\nMultimodal",
    "GenAI": "Generative\nAI and Agentic\nLearning"}


def era_of(year):
    if year is None or pd.isna(year):
        return None
    y = int(year)
    for _, short, a, b in ERAS:
        if a <= y < b:
            return short
    return None


CLUSTER_SHORT = {
    "General Education, Innovation & Pedagogy": "General Education",
    "Learning Analytics & Educational Data Mining": "LA/EDM",
    "Unclustered / Miscellaneous": "Unclustered",
    "Foundational AI/ML Methods (general-purpose, weak education link)": "Foundational AI/ML",
    "AI in Education: Reviews, Literacy & Foundations": "AIEd Reviews & Literacy",
    "Generative AI in Higher Education": "GenAI in HE",
    "Computer-Assisted Instruction & Learning Outcomes": "CAI & Outcomes",
    "Intelligent Tutoring Systems": "ITS",
    "Chatbots & Conversational Agents in Education": "Chatbots",
    "LLMs & ChatGPT in Medical/Health Education": "LLMs in Health Ed",
    "AI in Medical & Health Education": "AI in Health Ed",
    "Language Learning & Teaching": "Language Learning",
}
# order of Table III in the paper
CLUSTER_ORDER = list(CLUSTER_SHORT.values())
# names exactly as printed in Table III, for every public figure and table
CLUSTER_FULL = {
    "General Education": "General Education, Innovation & Pedagogy",
    "LA/EDM": "Learning Analytics & Educational Data Mining",
    "Unclustered": "Unclustered / Miscellaneous",
    "Foundational AI/ML": "Foundational AI/ML Methods",
    "AIEd Reviews & Literacy": "AI in Education: Reviews, Literacy & Foundations",
    "GenAI in HE": "Generative AI in Higher Education",
    "CAI & Outcomes": "Computer-Assisted Instruction & Learning Outcomes",
    "ITS": "Intelligent Tutoring Systems",
    "Chatbots": "Chatbots & Conversational Agents in Education",
    "LLMs in Health Ed": "LLMs & ChatGPT in Medical/Health Education",
    "AI in Health Ed": "AI in Medical & Health Education",
    "Language Learning": "Language Learning & Teaching",
}
TRACK_FULL = {t: t for t in TRACKS}


# OpenAlex gives ISO 3166 short names ("Korea, Republic of"); tables, figures and the dashboard use the common forms.
COUNTRY_SHORT = {
    "Brunei Darussalam": "Brunei", "Iran, Islamic Republic of": "Iran", "Korea, Republic of": "South Korea",
    "Moldova, Republic of": "Moldova", "Palestine, State of": "Palestine", "Russian Federation": "Russia",
    "Taiwan, Province of China": "Taiwan", "Tanzania, United Republic of": "Tanzania",
    "Venezuela, Bolivarian Republic of": "Venezuela", "Viet Nam": "Vietnam", "Macao": "Macau",
}


def short_countries(v):
    """Common country names in a ';'-separated OpenAlex country field."""
    return ";".join(COUNTRY_SHORT.get(c.strip(), c.strip()) for c in v.split(";")) if v else v


# Studies kept as enabling-technology background: no education term in the title, journal name or abstract.
# "learning" alone is not an education term here (it also means machine learning).
EDU_TERMS = re.compile(r"educat|teach|student|school|pupil|classroom|curricul|pedagog|tutor|learner|universit|college|"
                       r"literacy|mooc|e-learning|elearning|instruction|course", re.I)


def enabling_background(df):
    """True where a record has no education term in its title, journal name or abstract."""
    text = df["title"].fillna("") + " " + df["venue"].fillna("") + " " + df["abstract"].fillna("")
    return ~text.str.contains(EDU_TERMS)


def load_corpus():
    """All 6,048 screened records (post-dedup)."""
    df = pd.read_csv(DATA / "aied_papers.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    df["year_i"] = pd.to_numeric(df["year"], errors="coerce")
    df["cites"] = pd.to_numeric(df["cited_by_count"], errors="coerce").fillna(0).astype(int)
    df["era"] = df["year_i"].map(era_of)
    df["eligible"] = df["sjr_quartile"].isin(["Q1", "Q2"]) & (df["category"] != "Off-topic")
    for col in ("first_author_country_name", "all_countries_names"):
        df[col] = df[col].map(short_countries)
    return df


def load_included():
    """The 3,268 included records joined to map coordinates, cluster label and target."""
    df = load_corpus()
    inc = df[df["eligible"]].copy()
    m = pd.DataFrame(json.loads((DATA / "semantic_map_data.json").read_text(encoding="utf-8")))
    # two foundational records have a blank openalex_id, so key those on title
    m["key"] = np.where(m["id"] == "", "T:" + m["title"], m["id"])
    inc["key"] = np.where(inc["openalex_id"] == "", "T:" + inc["title"], inc["openalex_id"])
    assert m["key"].is_unique and inc["key"].is_unique
    inc = inc.merge(m[["key", "x", "y", "topic", "target"]], on="key", how="left", validate="1:1")
    assert len(inc) == 3268 and inc["topic"].notna().all()
    inc["cluster"] = inc["topic"].map(CLUSTER_SHORT)
    # the classifier's label was spelt the American way; the paper (Table 5, Fig. 6) uses British spelling
    inc["target"] = inc["target"].replace({"Personalized & Individual Learning": "Personalised & Individual Learning"})
    return inc.reset_index(drop=True)


# The three milestone lanes of Fig. 7, in figure order (data/milestones_65.csv uses the same names)
LANES = ["Advancement in Computing & the Internet", "Integration of AI into Education", "Impact of AI on Education"]

# Corrections made only in the published files (included_studies.csv, excluded_records.csv, the dashboard), after
# every count has been computed, so no result changes. One included study came from OpenAlex without a title (the
# analysis used it that way); its title is the one OpenAlex gives now. DOIs are written as https://doi.org/ links.
TITLE_FILL = {"https://doi.org/10.1023/a:1009932514731":
              "Classroom Environment Instruments: Development, Validity and Applications"}


def doi_url(doi):
    d = "" if pd.isna(doi) else str(doi).strip()
    if not d:
        return ""
    for p in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if d.lower().startswith(p):
            d = d[len(p):]
    return "https://doi.org/" + d


def public_title(title, doi):
    t = "" if pd.isna(title) else str(title).strip()
    return t or TITLE_FILL.get(doi_url(doi), "")


# ---------- figures ----------
def setup_mpl():
    import matplotlib as mpl
    # Elsevier artwork guidance: Arial/Helvetica, lettering legible at final size (>= 7 pt here)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": DARK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


# Elsevier widths: single column 90 mm, 1.5 column 140 mm, double column 190 mm
MM = 1 / 25.4
COL_W = 90 * MM
MID_W = 140 * MM
PAGE_W = 190 * MM


def draw_era_key(fig, counts=None, gap=0.10, fontsize=7):
    """Era key as an aligned table under the figure: No. | Era | Years | Studies, in two blocks (eras 1-4, 5-7).

    Positions are in inches from the figure's bottom-left corner, so the key keeps the same layout in every figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation
    row = fontsize / 72 * 1.5
    blocks = [ERA_ORDER[:4], ERA_ORDER[4:]]
    renderer = fig.canvas.get_renderer()

    def width(s, bold=False):
        t = fig.text(0, 0, s, fontsize=fontsize, weight="bold" if bold else "normal")
        w = t.get_window_extent(renderer).width / fig.dpi
        t.remove()
        return w

    def put(x, y, s, **kw):
        fig.text(0, 0, s, fontsize=fontsize, va="top", color=DARK,
                 transform=fig.transFigure + ScaledTranslation(x, y, fig.dpi_scale_trans), **kw)

    def rule(x_a, x_b, y, lw):
        # figure-fraction coordinates: bbox_inches="tight" shifts transFigure, not dpi_scale_trans
        w_in, h_in = fig.get_size_inches()
        fig.add_artist(Line2D([x_a / w_in, x_b / w_in], [y / h_in, y / h_in], lw=lw, color=DARK, clip_on=False,
                              transform=fig.transFigure))

    # column widths measured from the text, so the columns fit the longest entry in each block
    no_w, pad = 0.16, 0.18
    years_w = max(width(ERA_YEARS[e]) for e in ERA_ORDER) + pad
    n_w = max(width("Studies", True), max(width(f"{int(counts[e]):,}") for e in ERA_ORDER)) if counts is not None else 0
    x0, layout = 0.0, []
    for eras in blocks:
        name_w = max(width(ERA_FULL[e]) for e in eras) + pad
        layout.append((x0, name_w))
        x0 += no_w + name_w + years_w + n_w + 0.45
    right = x0 - 0.45

    top = -gap
    rule(0, right, top, 0.8)
    head_y, body_y = top - row * 0.25, top - row * 1.45
    rule(0, right, top - row * 1.25, 0.5)
    for (bx, name_w), eras in zip(layout, blocks):
        xn, xy = bx + no_w, bx + no_w + name_w
        put(xn, head_y, "Era", weight="bold")
        put(xy, head_y, "Years", weight="bold")
        if counts is not None:
            put(xy + years_w + n_w, head_y, "Studies", weight="bold", ha="right")
        for k, e in enumerate(eras):
            y = body_y - row * k
            put(bx + no_w - 0.05, y, "F1234567"[ERA_ORDER.index(e)], weight="bold", ha="right")
            put(xn, y, ERA_FULL[e])
            put(xy, y, ERA_YEARS[e])
            if counts is not None:
                put(xy + years_w + n_w, y, f"{int(counts[e]):,}", ha="right")
    rule(0, right, body_y - row * max(len(b) for b in blocks) - row * 0.15, 0.8)


def save_fig(fig, name):
    fig.savefig(out(f"{name}.pdf"), dpi=1200)  # rasterised layers (dense scatter, heatmap cells) above the 1000 dpi line-art minimum when scaled to print
    fig.savefig(out(f"{name}.png"), dpi=300)


# ---------- LaTeX ----------
def tex_escape(s):
    s = str(s).replace("‐", "-").replace("‑", "-").replace("–", "--").replace("—", "---")
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


def booktabs(df, caption, label, colspec, notes=None, wide=False, escape=True, size=None):
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[!t]", "\\centering"]
    if size:
        lines.append(f"\\{size}")
    lines += [f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    cols = [tex_escape(c) if escape else str(c) for c in df.columns]
    lines.append(" & ".join(cols) + r" \\")
    lines.append("\\midrule")
    for _, row in df.iterrows():
        cells = [tex_escape(v) if escape else str(v) for v in row.values]
        lines.append(" & ".join(cells) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\par\\vspace{{2pt}}{{\\footnotesize {notes}\\par}}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines) + "\n"


def write(name, text):
    out(name).write_text(text, encoding="utf-8")


def fmt_int(n):
    return f"{int(n):,}"


def pct(a, b, d=1):
    return f"{100 * a / b:.{d}f}" if b else "NA"


# ---------- provenance ----------
NUMBERS = []  # (section, quantity, value, source)


def record(section, quantity, value, source):
    NUMBERS.append((section, quantity, value, source))


def flush_numbers(fname):
    p = REV / "numbers_log.csv"
    new = pd.DataFrame(NUMBERS, columns=["section", "quantity", "value", "source"])
    new["script"] = fname
    if p.exists():
        old = pd.read_csv(p, dtype=str, keep_default_na=False)
        old = old[old["script"] != fname]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(p, index=False, encoding="utf-8")

"""Interactive dashboard: builds dashboard/data.json from the corpus and a single-file standalone copy.

Usage (from analysis/):  python dashboard.py
Writes
  dashboard/data.json                         data the page loads (published next to dashboard/index.html)
  dashboard/semantic_map.html                 semantic map and citation network for the page's two extra view tabs
                                              (published next to dashboard/index.html)
  dashboard/aied_dashboard_standalone.html    one file with the data and both extra views inlined (supplementary
                                              material; opens offline except for Plotly, which loads from cdn.plot.ly)
  figures/aied_semantic_map_supplementary.html  the semantic map and citation network on their own
The page itself is dashboard/index.html (hand-written; edit it there).
"""
import json
import re

import pandas as pd

from common import CLUSTER_FULL, CLUSTER_ORDER, COUNTRY_SHORT, DATA, enabling_background, ERA_FULL, ERA_ORDER, ERA_YEARS, ERAS, REV, TRACKS, load_included, out

D = REV / "dashboard"
inc = load_included()

TARGETS = ["Personalized & Individual Learning", "Assessment & Feedback", "Teaching & Instructor Support",
           "Collaborative & Peer Learning", "Institutional & Administrative Management", "Curriculum & Content Design",
           "Special & Inclusive Education", "General / Unspecified"]
topics = [CLUSTER_FULL[c] for c in CLUSTER_ORDER]

# records in the validation sample (matched on OpenAlex id, or title where the id is blank)
blind = pd.read_csv(out("validation_sample_blind.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
vkeys = set(blind["openalex_id"].where(blind["openalex_id"] != "", "T:" + blind["title"]))
keys = inc["openalex_id"].where(inc["openalex_id"] != "", "T:" + inc["title"])

rec = {
    "t": inc["title"].str.strip().tolist(),
    "y": inc["year_i"].astype(int).tolist(),
    "k": inc["category"].map(TRACKS.index).tolist(),
    "c": inc["cluster"].map(CLUSTER_ORDER.index).tolist(),
    "g": inc["target"].map(TARGETS.index).tolist(),
    "n": inc["first_author_country_name"].fillna("").str.strip().tolist(),
    "ci": inc["cites"].astype(int).tolist(),
    "x": inc["x"].astype(float).round(3).tolist(),
    "yy": inc["y"].astype(float).round(3).tolist(),
    "d": inc["doi"].fillna("").str.strip().tolist(),
    "v": inc["venue"].fillna("").str.strip().tolist(),
    "s": keys.isin(vkeys).astype(int).tolist(),
    "b": enabling_background(inc).astype(int).tolist(),  # enabling-technology background
}
assert sum(rec["s"]) == len(blind), (sum(rec["s"]), len(blind))

data = {
    "eras": [[int(a), ERA_FULL[k], ERA_YEARS[k]] for _, k, a, _ in ERAS],
    "tracks": TRACKS, "topics": topics, "targets": TARGETS,
    "unclustered": topics.index("Unclustered / Miscellaneous"),
    "rec": rec,
}
# The 65 milestones on the three timelines of Fig. 7 in the paper. Each row: lane, year, milestone, source, and the
# title of the included study when the milestone is itself one (matched by hand in validation.MILESTONE_MATCH).
from validation import MILESTONE_MATCH
_ms = pd.read_csv(DATA / "milestones_65.csv")
LANE_OF = {"Computing & internet": 0, "AI in education": 1, "Education": 2}
data["lanes"] = ["Advancement in Computing & the Internet", "Integration of AI into Education",
                 "Impact of AI on Education"]
data["ms"] = []
for _i, _r in _ms.iterrows():
    _t = ""
    if _i in MILESTONE_MATCH:
        _yr, _tt = MILESTONE_MATCH[_i]
        _h = inc[(inc["year_i"] == _yr) & inc["title"].str.contains(_tt, regex=False)]
        if len(_h) > 1:
            _h = _h[_h["title"].str.strip() == _tt]
        assert len(_h) == 1, (_i, _tt)
        _t = _h["title"].iloc[0].strip()
    # The first version of the figure printed "Felder-Silverman" with a hyphen; the CSV has an en dash
    data["ms"].append([LANE_OF[_r["lane"]], int(_r["year"]), _r["milestone"].replace("–", "-"), _r["citation"], _t])
assert len(data["ms"]) == 65 and sum(1 for m in data["ms"] if m[4]) == len(MILESTONE_MATCH)

# The paper behind each milestone. Its reference comes from the paper's own list in APA 7 (text/references_apa7.tex,
# MILESTONE_BIB below); 8 milestones have no entry there and keep the short citation of milestones_65.csv.
# Where the retrieved records (data/aied_papers.csv, 6,048) hold the paper, the record adds its OpenAlex citations
# and whether the review included it: the 18 included studies above plus 13 retrieved but screened out (matched by
# hand on authors, year and title; Koedinger et al. is held as a 2018 repository copy of the 1997 paper).
MILESTONE_BIB = {0: "turing1950", 1: "dartmouth1955", 2: "newell1956", 3: "kahn1974", 4: "bernerslee1989",
    5: "andreessen1993", 6: "lecun2015", 7: "abadi2016", 8: "vaswani2017", 9: "devlin2019", 10: "paszke2019",
    11: "brown2020", 12: "bommasani2021", 13: "openai2022", 15: "openai2023", 16: "crowder1959", 17: "bitzer1961",
    18: "suppes1966", 19: "suppes1968", 20: "bitzer1970", 21: "carbonell1970", 22: "sleeman1982", 23: "anderson1985",
    24: "anderson1987", 25: "wenger1987", 26: "brusilovsky1996", 27: "koedinger1997", 28: "brusilovsky1998",
    29: "brusilovsky2001", 30: "romero2010", 31: "long2011", 32: "worsley2012", 33: "blikstein2013", 34: "siemens2013",
    35: "romero2013", 36: "baker2014", 37: "piech2015", 38: "taghipour2016", 39: "prieto2018", 40: "sung2019",
    41: "mu2020", 42: "wang2022", 43: "wang2024", 44: "skinner1954", 45: "bloom1956", 48: "kolb1984", 49: "honey1986",
    50: "felder1988", 51: "fleming1992", 52: "zimmerman2002", 58: "holmes2022", 59: "unesco2023", 60: "kasneci2023",
    61: "lo2023", 62: "tlili2023", 63: "dwivedi2023", 64: "oecd2024"}
# not in the paper's reference list: Wei et al. 2022 (14), Atkinson 1968 (46), Gilman 1969 (47), Wiliam 2011 (53),
# Nicol 2013 (54), Panadero 2017 (55), Schneider 2017 (56), van Laar 2017 (57)
def _latex_text(s):
    s = s.replace(r"\end{thebibliography}", "")
    for a, b in [(r"\ldots{}", "\u2026"), (r"\&", "&"), ("``", "\u201c"), ("''", "\u201d"), ("---", "\u2014"),
                 ("--", "\u2013"), (r"\_", "_"), ("~", " "), (r"{\'E}", "\u00c9"), (r'{\"o}', "\u00f6"),
                 (r'{\"O}', "\u00d6"), (r'{\"u}', "\u00fc"), (r"{\'c}", "\u0107"), (r"{\'i}", "\u00ed"), (r"{\i}", "\u0131"),
                 (r"{\ss}", "\u00df"), (r"{\L}", "\u0141"), (r"{\v s}", "\u0161")]:
        s = s.replace(a, b)
    s = re.sub(r"\\textit\{([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()
_bib = {k: _latex_text(v) for k, v in re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}(.*?)(?=\\bibitem|\Z)",
        re.sub(r"(?m)^%.*$", "", (REV / "text" / "references_apa7.tex").read_text(encoding="utf-8")), flags=re.S)}
assert set(MILESTONE_BIB.values()) <= set(_bib) and len(MILESTONE_BIB) == 57
def _short_authors(ref):  # tooltip only: a list of 8 or more authors becomes "First, A. et al."; the paper keeps APA's 20
    m = re.match(r"(.+?) \((\d{4}[^)]*)\)\. (.*)", ref)
    if not m or m.group(1).count("., ") + 1 < 8:
        return ref
    return f"{m.group(1).split('., ')[0]}. et al. ({m.group(2)}). {m.group(3)}"
MILESTONE_RECORD = {**MILESTONE_MATCH,
    1: (1955, "A Proposal for the Dartmouth Summer Research Project"), 2: (1956, "The Logic Theory Machine"),
    12: (2021, "On the Opportunities and Risks of Foundation Models"), 16: (1959, "Automatic Tutoring by Means of Intrinsic Programming"),
    19: (1968, "Stanford's 1965-66 arithmetic program"), 21: (1970, "AI in CAI"),
    27: (2018, "Intelligent Tutoring Goes To School in the Big City"), 30: (2010, "Educational Data Mining: A Review of the State of the Art"),
    31: (2011, "Penetrating the Fog"), 32: (2012, "Multimodal learning analytics"), 33: (2013, "Multimodal learning analytics"),
    45: (1956, "Taxonomy of Educational Objectives"), 59: (2023, "Guidance for generative AI in education and research")}
# Not matched on purpose: Brusilovsky (1996), Bitzer & Lyman (1970), Baker & Inventado (2014) and Holmes et al. (2022).
# The nearest records are other works (ELM-ART by Brusilovsky, Schwarz & Weber; a 1970 book by Bitzer & Holtzman; a
# chapter by Baker & Siemens with the same title; the Holmes et al. ethics framework, where the paper cites the
# Holmes, Bialik & Fadel book).
BAD_VENUE = {19}   # OpenAlex gives "Medical Entomology and Zoology" for Suppes, Jerman & Brian's Stanford CAI book
def _clean(title):  # OpenAlex punctuation: "--" for a dash, a space before a colon, a trailing full stop
    title = title.strip().replace("--", "\u2014").replace(" :", ":")
    return title[:-1] if title.endswith(".") else title
_ret = pd.read_csv(DATA / "aied_papers.csv")
_inc_titles = set(inc["title"].str.strip())
for _i, _m in enumerate(data["ms"]):
    _rec = None
    if _i in MILESTONE_RECORD:
        _yr, _tt = MILESTONE_RECORD[_i]
        _h = _ret[(_ret["year"] == _yr) & _ret["title"].fillna("").str.contains(_tt, regex=False)]
        if len(_h) > 1:
            _h = _h[_h["title"].str.strip() == _tt]
        assert len(_h) == 1, (_i, _tt, len(_h))
        _x = _h.iloc[0]
        _au = [a.strip() for a in str(_x["all_authors"]).split(";") if a.strip() and not pd.isna(_x["all_authors"])]
        _au = ", ".join(_au[:3]) + (f" and {len(_au) - 3} other{'s' if len(_au) > 4 else ''}" if len(_au) > 3 else "")
        _manual = pd.isna(_x["openalex_id"])   # added by hand from other sources: no OpenAlex citation count
        _rec = [_clean(_x["title"]), _au, "" if pd.isna(_x["venue"]) or _i in BAD_VENUE else _x["venue"],
                "" if pd.isna(_x["doi"]) else _x["doi"], None if _manual else int(_x["cited_by_count"]),
                _x["title"].strip() in _inc_titles]
    _m += [_rec, _short_authors(_bib.get(MILESTONE_BIB.get(_i), "")).replace("Retrieved [ACCESS DATE], from ", "")]
assert sum(1 for m in data["ms"] if m[5]) == 31 and sum(1 for m in data["ms"] if m[5] and m[5][5]) == len(MILESTONE_MATCH) == 18
assert [e[1] for e in data["eras"]] == [ERA_FULL[e] for e in ERA_ORDER]

js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
(D / "data.json").write_text(js, encoding="utf-8")

page = (D / "index.html").read_text(encoding="utf-8")
inline = '<script id="data" type="application/json">' + js.replace("</", "<\\/") + "</script>"
marker = "<!--DATA-->"
assert page.count(marker) == 1
page = page.replace(marker, inline)  # standalone copy is written at the end, once the supplement is built
print(f"{len(inc)} records, {sum(rec['s'])} in validation sample; data.json {len(js) / 1e6:.2f} MB")

# ---------------------------------------------------------------- reviewer copy of the semantic map / citation network
# figures/aied_semantic_map.html also carries an unrelated "learning loop" infographic above the two interactive tabs.
# The reviewer copy keeps only the Semantic Map and Citation Network tabs, with abbreviation-free titles.
src = (REV.parent / "figures" / "aied_semantic_map.html").read_text(encoding="utf-8")
a, b = src.index('<div class="loop-story">'), src.index('<div class="tabnav">')
html = src[:a] + src[b:]
_m = re.search(r'(<script[^>]*id="network-data"[^>]*>)(.*?)(</script>)', html, re.S)
_net = json.loads(_m.group(2))
_have = {n["id"] for n in _net["nodes"]}
_inc = load_included()
for _r in _inc[_inc["openalex_id"].fillna("").str.strip() == ""].itertuples():
    _id = f"manual-{_r.year_i}-{len(_net['nodes'])}"
    _net["nodes"].append({"id": _id, "title": _r.title.strip(), "year": int(_r.year_i), "category": _r.category,
                          "quartile": _r.sjr_quartile, "cited_by_count": int(_r.cites), "venue": _r.venue or "",
                          "first_author": _r.first_author or "", "degree": 0, "topic": _r.topic, "target": _r.target})
assert len(_net["nodes"]) == len(_inc), (len(_net["nodes"]), len(_inc))
html = html[:_m.start(2)] + json.dumps(_net, ensure_ascii=False).replace("</", "<\/") + html[_m.end(2):]
# Titles, captions and labels in the same journal style as the dashboard (each string occurs once in the source).
swaps = [
    ("<title>AIED Research Landscape — Semantic Map & Timeline</title>",
     "<title>Artificial intelligence in education research, 1950–2025: semantic map and citation network</title>"),
    ("<h1>AIED Research Landscape (SJR Q1/Q2)</h1>",
     '<p class="eyebrow">Supplementary material</p>\n'
     "  <h1>Artificial intelligence in education research, 1950–2025: semantic map and citation network</h1>"),
    ('<p class="subtitle">The story behind this shift, followed by two interactive views of the same 3,268 high-quality '
     'papers: a semantic similarity map, and research volume over time against the history of computing and AI.</p>',
     '<p class="subtitle">This supplement accompanies the scoping review and presents two interactive views of the 3,268 '
     'included studies published in journals ranked Q1 or Q2 by the Scimago Journal Rank (SJR). The semantic map '
     'positions studies by the similarity of their titles and abstracts; the citation network shows the citation links '
     'among the included studies over time. Hover over a study for its details, or click it to keep them visible.</p>'),
    ('<button id="tabMapBtn" class="active">Semantic Map</button>', '<button id="tabMapBtn" class="active">Semantic map</button>'),
    ('<button id="tabTimelineBtn">Citation Network</button>', '<button id="tabTimelineBtn">Citation network</button>'),
    ("Each point is one paper (title + abstract), embedded with a sentence-transformer and laid out in 2D with UMAP — "
     "papers discussing similar things sit close together. Position has no units; proximity is what carries meaning. "
     "Circle size scales with citation count.",
     "Each point is one study, positioned by the similarity of its title and abstract (sentence embeddings projected to "
     "two dimensions with Uniform Manifold Approximation and Projection). Proximity indicates similarity; the axes have "
     "no units. Point size increases with the OpenAlex citation count (logarithmic scale). Click a study to highlight it and fade "
     "the others; click it again, click the background or press Escape to clear."),
    # tooltip placed from its measured size (it was assumed to be 300 x 140 px and ran off the edge)
    ("if (y + 140 > window.innerHeight) y = evt.clientY - 140 - pad;",
     "if (y + tip.offsetHeight > window.innerHeight) y = Math.max(4, evt.clientY - tip.offsetHeight - pad);"),
    ("if (y + 220 > window.innerHeight) y = evt.clientY - 220 - pad;",
     "if (y + tip.offsetHeight > window.innerHeight) y = Math.max(4, evt.clientY - tip.offsetHeight - pad);"),
    # semantic map: click a study to focus it (others fade, tooltip stays); click again, background or Escape clears
    ("const nodes = DATA.map((d, i) => {", "let mapFocus = null;\n  const nodes = DATA.map((d, i) => {"),
    ("    function showTip(evt) {\n", "    function showTip(evt) {\n      if (mapFocus && mapFocus !== d) return;\n"),
    ("    function hideTip() {\n", "    function hideTip() {\n      if (mapFocus === d) return;\n"),
    ("hit.addEventListener('blur', hideTip);",
     "hit.addEventListener('blur', hideTip);\n"
     "    hit.addEventListener('click', evt => {\n"
     "      evt.stopPropagation();\n"
     "      mapFocus = mapFocus === d ? null : d;\n"
     "      applyFocus();\n"
     "      if (mapFocus) showTip(evt);\n"
     "    });"),
    ("    return { d, dot, g };\n  });\n",
     "    return { d, dot, g };\n  });\n"
     "  function applyFocus() {\n"
     "    nodes.forEach(n => {\n"
     "      n.dot.classList.toggle('dim', !!mapFocus && n.d !== mapFocus);\n"
     "      n.dot.classList.toggle('focus', n.d === mapFocus);\n"
     "      if (n.d === mapFocus) n.g.parentNode.appendChild(n.g);\n"
     "    });\n"
     "    if (!mapFocus) { nodes.forEach(n => n.dot.classList.remove('hover')); document.getElementById('tooltip').classList.remove('show'); }\n"
     "  }\n"
     "  svg.addEventListener('click', () => { if (mapFocus) { mapFocus = null; applyFocus(); } });\n"
     "  document.addEventListener('keydown', e => { if (e.key === 'Escape' && mapFocus) { mapFocus = null; applyFocus(); } });\n"),
    ("Every dot is one paper, positioned by year and grouped into a lane by category. Hover (or click to pin) a paper to "
     "see which other papers in this corpus it cites, and which cite it — the actual influence structure of the "
     "literature, not just counts.",
     "Each point is one study, positioned by publication year and placed in a lane by research track. Hover over a "
     "study, or click it to keep it selected, to show the included studies it cites and the included studies that "
     "cite it."),
    ("Data: OpenAlex, filtered to SJR Q1/Q2 journals, categories AI in Education / Technology in Education / Education "
     '(Off-topic excluded). n = <span id="footerN"></span> papers, 1950–2025.',
     "Source: OpenAlex bibliographic records, restricted to journals ranked Q1 or Q2 by the Scimago Journal Rank and to "
     "the three research tracks (AI in Education, Education and Technology in Education); records screened out as off-topic are not shown. "
     'n = <span id="footerN"></span> studies, 1950–2025.'),
    ("Data: OpenAlex — edges are citation links where BOTH the citing and cited paper are in this SJR Q1/Q2 corpus "
     "(citations to work outside this set aren't shown, since there's no node to draw them to). Node size = number of "
     "in-corpus citation links (in + out). Era boundaries are a general periodization of AI-in-education history "
     "combined with this corpus's own growth pattern — approximate, not a claim about exact transition years.",
     "Source: OpenAlex. A link is drawn only where both the citing and the cited study are among the included studies; "
     "citations to other works are not shown. Point size increases with the number of citation links to and from "
     "other included studies. Two studies added by hand from other sources have no OpenAlex record and so no links. Eras follow the periodisation used in the review."),
    ("note.textContent = 'Circle size = citation count (log scale)';",
     "note.innerHTML = '<span class=\"lg-head\">Point size</span>OpenAlex citations (logarithmic scale)';"),
    ("sizeNote.textContent = 'Size = in-corpus citation links';",
     "sizeNote.innerHTML = '<span class=\"lg-head\">Point size</span>Links to and from other included studies';"),
    # legends in labelled groups: Track | Point size | Citation links of the selected study
    ("  const legend = document.getElementById('legend');\n",
     "  const legend = document.getElementById('legend');\n"
     "  legend.insertAdjacentHTML('beforeend', '<span class=\"lg-head\">Track</span>');\n"),
    ("  const tlLegend = document.getElementById('tlLegend');\n",
     "  const tlLegend = document.getElementById('tlLegend');\n"
     "  tlLegend.insertAdjacentHTML('beforeend', '<span class=\"lg-head\">Track</span>');\n"),
    ("  const outNote = document.createElement('div');",
     "  tlLegend.insertAdjacentHTML('beforeend', '<span class=\"lg-head lg-group\">Selected study</span>');\n"
     "  const outNote = document.createElement('div');"),
    ("document.createTextNode('cites (on hover/click)')", "document.createTextNode('Cites')"),
    ("document.createTextNode('cited by (on hover/click)')", "document.createTextNode('Cited by')"),
    ("of <span id=\"totalCount\"></span> papers shown", "of <span id=\"totalCount\"></span> studies shown"),
    ("y0 + '–' + y1 + ' · ' + visibleNodes.length.toLocaleString() + ' papers shown'",
     "visibleNodes.length.toLocaleString('en-US') + ' studies shown (' + y0 + '–' + y1 + ')'"),
    # Tooltips: the same rows, labels and order as the dashboard's (helpers rankLabel/nIncluded are in `house`).
    # The "Education · Q1" footer becomes plain labelled rows.
    ("const rows = [['Year', d.year || '—'], ['Citations', d.cited_by_count], ['Venue', d.venue || '—'], "
     "['Author', d.first_author || '—'], ['Country', d.country || '—'], ['Topic', d.topic || '—'], ['Target', d.target || '—']];",
     "const rows = [['Year', d.year || '—'], ['Journal', d.venue || '—'], ['Journal rank', rankLabel(d.quartile)], "
     "['First author', d.first_author || '—'], ['First-author country', d.country || 'Not recorded'], ['Track', d.category], "
     "['Topic cluster', d.topic || '—'], ['Application target', d.target || '—'], "
     "['Citations (OpenAlex)', Number(d.cited_by_count || 0).toLocaleString('en-US')]];"),
    ("        ['Year', n.year || '—'],\n"
     "        ['Citations', n.cited_by_count != null ? n.cited_by_count.toLocaleString() : '—'],\n"
     "        ['In-corpus links', (a.out.length + a.in.length) + ' (' + a.out.length + ' cites · ' + a.in.length + ' cited by)'],\n"
     "        ['Venue', n.venue || '—'],\n        ['Author', n.first_author || '—'],\n        ['Topic', n.topic || '—'],\n"
     "        ['Target', n.target || '—'],\n",
     "        ['Year', n.year || '—'],\n        ['Journal', n.venue || '—'],\n        ['Journal rank', rankLabel(n.quartile)],\n"
     "        ['First author', n.first_author || '—'],\n        ['Track', n.category],\n        ['Topic cluster', n.topic || '—'],\n"
     "        ['Application target', n.target || '—'],\n"
     "        ['Citations (OpenAlex)', Number(n.cited_by_count || 0).toLocaleString('en-US')],\n"
     "        ['Cites', nIncluded(a.out.length)],\n        ['Cited by', nIncluded(a.in.length)],\n"),
    ("      const catRow = document.createElement('div'); catRow.className = 't-cat';\n"
     "      const cdot = document.createElement('span'); cdot.className = 'dot'; cdot.style.background = catColor(d.category);\n"
     "      const clabel = document.createElement('span'); clabel.textContent = d.category + ' · ' + d.quartile;\n"
     "      catRow.appendChild(cdot); catRow.appendChild(clabel); tip.appendChild(catRow);\n", ""),
    ("      const catRow = document.createElement('div'); catRow.className = 't-cat';\n"
     "      const cdot = document.createElement('span'); cdot.className = 'dot'; cdot.style.background = catColor(n.category);\n"
     "      const clabel = document.createElement('span'); clabel.textContent = n.category + ' · ' + n.quartile;\n"
     "      catRow.appendChild(cdot); catRow.appendChild(clabel); tip.appendChild(catRow);\n", ""),
    ('<th data-key="category">Category</th>', '<th data-key="category">Track</th>'),
    ('<th data-key="quartile">Rank</th>', '<th data-key="quartile">Journal rank</th>'),
    ('<th data-key="cited_by_count">Citations</th>', '<th data-key="cited_by_count">Citations (OpenAlex)</th>'),
    ('<th data-key="venue">Venue</th>', '<th data-key="venue">Journal</th>'),
    ('<th data-key="country">Country</th>', '<th data-key="country">First&#8209;author country</th>'),
    ('<th data-key="topic">Topic</th>', '<th data-key="topic">Topic cluster</th>'),
    ('<th data-key="target">Target</th>', '<th data-key="target">Application target</th>'),
    ('<span class="glabel">Rank</span>', '<span class="glabel">Journal quartile</span>'),
    # The network SVG is 2,400 units wide and shown at about 1,240 px, so text renders at about half its size.
    # Larger SVG fonts (era 25, lane 29, years 24) give about 13-15 px on screen; margins grow to fit them.
    ("const W = 2400, H = 900, PAD_L = 24, PAD_R = 20, PAD_T = 84, PAD_B = 40;",
     "const W = 2400, H = 900, PAD_L = 24, PAD_R = 40, PAD_T = 124, PAD_B = 52;"),
    ("measureCanvas.font = '15px system-ui, -apple-system, \"Segoe UI\", sans-serif';",
     "measureCanvas.font = '25px Segoe UI, Roboto, sans-serif';"),
    ("lbl.setAttribute('x', PAD_L + 6); lbl.setAttribute('y', PAD_T + i * laneH + 14);",
     "lbl.setAttribute('x', PAD_L + 8); lbl.setAttribute('y', PAD_T + i * laneH + 32);"),
]
swaps_all = [("lbl.setAttribute('x', sx(yr)); lbl.setAttribute('y', H - PAD_B + 16);",
              "lbl.setAttribute('x', sx(yr)); lbl.setAttribute('y', H - PAD_B + 30);"),
             ("if (x + 300 > window.innerWidth) x = evt.clientX - 300 - pad;",
              "if (x + tip.offsetWidth > window.innerWidth) x = Math.max(4, evt.clientX - tip.offsetWidth - pad);")]
for old, new in swaps_all:
    assert html.count(old) == 2, old
    html = html.replace(old, new)
# filter labels repeated on both tabs: same names as the dashboard's filter bar
swaps_all = [('<span class="glabel">Category</span>', '<span class="glabel">Track</span>'),
             ('<span class="glabel">Topic</span>', '<span class="glabel">Topic cluster</span>'),
             ('<span class="glabel">Target</span>', '<span class="glabel">Application target</span>'),
             ('All topics <span class="car">', 'All topic clusters <span class="car">'),
             # track order as in the paper and the dashboard (chips, legends)
             ('const CATS = ["AI in Education", "Technology in Education", "Education"];',
              'const CATS = ["AI in Education", "Education", "Technology in Education"];')]
for old, new in swaps_all:
    assert html.count(old) == 2, old
    html = html.replace(old, new)
# network: same track order for the lanes; topic dropdown says "topic clusters"; the eight era pills wrapped onto
# three rows, so they become one "Era" dropdown in the filter row
swaps_net = [
    ("td.textContent = 'Showing first 800 of ' + rows.length.toLocaleString() + ' matching rows (narrow filters above to see more specific results).';",
     "td.textContent = 'Showing the first 800 of ' + rows.length.toLocaleString() + ' matching studies; narrow the filters to see the rest.';"),
    ('const LANES = ["AI in Education", "Technology in Education", "Education"];',
     'const LANES = ["AI in Education", "Education", "Technology in Education"];'),
    ("ALL_TOPICS, topicCounts, state.topics, render, 'topic');", "ALL_TOPICS, topicCounts, state.topics, render, 'topic cluster');"),
    ("ALL_TOPICS, topicCounts, state.topics, renderNetwork, 'topic');", "ALL_TOPICS, topicCounts, state.topics, renderNetwork, 'topic cluster');"),
    ("""  const allBtn = document.createElement('button');
  allBtn.className = 'era-btn active';
  allBtn.textContent = 'All time';
  allBtn.addEventListener('click', () => selectEra(-1));
  eraRow.appendChild(allBtn);
  const eraBtns = [allBtn];
  ERAS.forEach((era, i) => {
    const btn = document.createElement('button');
    btn.className = 'era-btn';
    btn.appendChild(document.createTextNode(era.name));
    const yrs = document.createElement('span');
    yrs.className = 'yrs';
    yrs.textContent = era.start + '–' + era.end;
    btn.appendChild(yrs);
    btn.addEventListener('click', () => selectEra(i));
    eraRow.appendChild(btn);
    eraBtns.push(btn);
  });""",
     """  const eraLab = document.createElement('span');
  eraLab.className = 'glabel';
  eraLab.textContent = 'Era';
  const eraSel = document.createElement('select');
  eraSel.className = 'topic-btn era-sel';
  eraSel.setAttribute('aria-label', 'Era');
  eraSel.add(new Option('All eras (1950–2025)', '-1'));
  ERAS.forEach((era, i) => eraSel.add(new Option((i + 1) + '. ' + era.name + ' (' + era.start + '–' + era.end + ')', String(i))));
  eraSel.addEventListener('change', () => selectEra(+eraSel.value));
  eraRow.append(eraLab, eraSel);"""),
    ("    eraBtns.forEach((b, i) => b.classList.toggle('active', i === idx + 1));",
     "    eraSel.value = String(idx);"),
]
for old, new in swaps_net:
    assert html.count(old) == 1, old[:80]
    html = html.replace(old, new)
# Era names and years as in the paper and the dashboard. The source page's eras share their boundary years
# (1950–1965, 1965–1975, ...) and put a 1965 study in era 1; here each era runs up to the next start, exclusive.
src_names = ["Conceptual Foundations", "Computer-Assisted Instruction", "Intelligent Tutoring Systems",
             "Adaptive and Web-Based Learning", "Learning Analytics and Data Mining",
             "Deep Learning and Multimodal AIEd", "Generative AI and Agentic Learning"]
for (_, k, _, _), old in zip(ERAS, src_names):
    swaps.append((f'{{name: "{old}", start:', f'{{name: "{ERA_FULL[k]}", start:'))
swaps += [
    ("else { state.yearMin = ERAS[idx].start; state.yearMax = ERAS[idx].end; }",
     "else { state.yearMin = ERAS[idx].start; state.yearMax = idx === ERAS.length - 1 ? ERAS[idx].end : ERAS[idx].end - 1; }"),
    ("let idx = ERAS.findIndex(e => year >= e.start && year <= e.end);",
     "let idx = ERAS.findIndex((e, i) => year >= e.start && (year < e.end || i === ERAS.length - 1));"),
]
for old, new in swaps:
    assert html.count(old) == 1, old[:50]
    html = html.replace(old, new)
for old, new in COUNTRY_SHORT.items():
    html = html.replace(f'"{old}"', f'"{new}"')
# Era names over the network: the source staggers them on three rows, which reads as scattered at a legible size.
# Here each name is centred over its own band and wrapped to the band's width, bottom-aligned above the plot.
era_label = r"""const lines = [], maxW = sx(be) - sx(bs) - 16;
        era.name.split(' ').forEach(w => {
          const t = lines.length ? lines[lines.length - 1] + ' ' + w : w;
          if (lines.length && measureTextWidth(t) > maxW) lines.push(w); else if (lines.length) lines[lines.length - 1] = t; else lines.push(w);
        });
        const label = document.createElementNS(NS, 'text');
        label.setAttribute('class', 'era-label');
        label.setAttribute('text-anchor', 'middle');
        lines.forEach((ln, j) => {
          const ts = document.createElementNS(NS, 'tspan');
          ts.setAttribute('x', (sx(bs) + sx(be)) / 2);
          ts.setAttribute('y', PAD_T - 14 - (lines.length - 1 - j) * 29);
          ts.textContent = ln;
          label.appendChild(ts);
        });
        svg.appendChild(label);"""
html, n = re.subn(r"const row = i % 3;.*?rowLastEndX\[row\] = centerX \+ width / 2;\n\s*\}", lambda m: era_label, html,
                  flags=re.S)
assert n == 1
# Same typography, colours and widths as the dashboard (dashboard/index.html), so the two supplements read as one set.
# Track colours follow the dashboard's Okabe-Ito order: AI in Education blue, Technology in Education green,
# Education orange.
house = """<script>
function rankLabel(q) { return q === 'Q1' ? 'Q1 (top 25% of its field)' : q === 'Q2' ? 'Q2 (second quarter of its field)' : (q || '—'); }
function nIncluded(k) { return k.toLocaleString('en-US') + (k === 1 ? ' included study' : ' included studies'); }
</script>
<style>
  .viz-root { --page:#ffffff; --surface-1:#ffffff; --text-primary:#1b1d21; --text-secondary:#5d6470; --text-muted:#5d6470;
    --gridline:#d9dce1; --baseline:#c3c7cd; --border:#d9dce1;
    --series-1:#0072B2; --series-2:#009E73; --series-3:#E69F00; }
  body { font:14px/1.5 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color:#1b1d21; }
  .viz-root { max-width:none; padding:28px max(16px,4vw) 48px; }
  .viz-root > h1, .viz-root > .subtitle, .viz-root > .tabnav, .page { max-width:1240px; margin-left:auto; margin-right:auto; }
  .viz-root > h1 { font-size:clamp(24px,3vw,30px); line-height:1.08; letter-spacing:-.02em; font-weight:bold;
    margin-bottom:8px; text-wrap:wrap; }
  .viz-root > .subtitle { font-size:15px; line-height:1.5; max-width:1240px; margin-bottom:22px; }
  .page > .subtitle { font-size:14px; max-width:none; }
  #pageMap .card { max-width:none; }
  .card { border:0; border-top:1px solid var(--gridline); border-radius:0; padding:12px 0 0; }
  .tabnav button { font-size:18px; font-weight:bold; color:var(--text-secondary); margin-right:26px; }
  .filter-group, .chip, .seg button, .view-toggle button, .topic-btn, .topic-row, .year-range, .count-readout,
  .legend, table.data-table { font-size:14px; }
  .era-btn, .topic-panel .actions a { font-size:14px; }
  /* two-option switches (Rank, Map/Table): separate buttons, no box around the pair */
  .seg { border:0; border-radius:0; overflow:visible; gap:6px; }
  .era-row { align-items:center; gap:8px; margin-bottom:10px; }
  .era-row .glabel { color:var(--text-muted); font-size:14px; }
  .era-sel { font:inherit; font-size:14px; cursor:pointer; width:auto; max-width:100%; flex:0 0 auto; }
  .seg button { border:1px solid var(--gridline); border-radius:8px; }
  .seg button.active { border-color:var(--text-primary); }
  table.data-table th { font-size:14px; text-transform:none; letter-spacing:0; color:var(--text-primary);
    border-bottom:1px solid var(--text-primary); font-weight:bold; }
  .tooltip { font-size:13px; }
  /* the tooltip sits outside .viz-root, where the colour variables live, so it gets explicit solid colours */
  .tooltip { background:#ffffff; border:1px solid #d9dce1; color:#1b1d21; max-width:360px; padding:10px 12px;
    font:13px/1.4 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; box-shadow:0 6px 20px rgba(0,0,0,.18); }
  .tooltip .t-title { font-weight:bold; color:#1b1d21; margin-bottom:8px; }
  .tooltip .t-row { display:grid; grid-template-columns:10.6em minmax(0,1fr); gap:10px; padding:1px 0; }
  .tooltip .t-row .k { color:#5d6470; min-width:0; }
  .tooltip .t-row .v { color:#1b1d21; font-weight:normal; }
  .tooltip .t-cat { color:#5d6470; font-size:12px; margin-top:8px; padding-top:6px; border-top:1px solid #eceef1; width:100%; }
  .pt.dim { fill-opacity:.04; stroke-opacity:.04; }
  .pt.focus { fill-opacity:1; stroke:#1b1d21; stroke-width:2px; }
  .viz-root > .eyebrow { max-width:1240px; margin:0 auto 10px; font-size:12px; font-weight:bold; letter-spacing:.08em;
    text-transform:uppercase; color:var(--text-secondary); }
  footer.note { font-size:12px; }
  svg text { font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  .era-label { font-size:25px; fill:var(--text-secondary); }
  .legend { align-items:center; gap:10px 16px; }
  .legend .lg-head { font-weight:bold; color:var(--text-primary); margin-right:-6px; }
  .legend .lg-head:not(:first-child) { margin-left:14px; padding-left:16px; border-left:1px solid var(--gridline); }
  .legend .note .lg-head { margin-right:0; }
  .legend .note { color:var(--text-secondary); margin-left:14px; padding-left:16px; border-left:1px solid var(--gridline); gap:8px; }
  .lane-label { font-size:27px; font-weight:bold; }
  .tl-axis-label { font-size:25px; fill:var(--text-secondary); }
  /* type scale, buttons and status text: interactive-dashboard-builder pattern (same as the dashboard tab) */
  .page > .subtitle { font-size:13px; }
  .filter-group { font-size:12px; }
  .filter-group .glabel, .era-row .glabel { font-size:12px; }
  .chip, .seg button, .view-toggle button, .topic-btn, .topic-row, .era-sel, .year-range { font-size:13px; }
  .seg button, .view-toggle button, .topic-btn, .era-sel { border:1px solid #dee2e6; border-radius:4px; padding:6px 10px; min-height:32px; }
  .seg button.active, .view-toggle button.active { border-color:var(--text-primary); }
  .count-readout { font-size:13px; font-weight:500; color:var(--text-secondary); }
  .legend { font-size:13px; }
  table.data-table { font-size:13px; }
  table.data-table th { font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.5px;
    color:var(--text-secondary); border-bottom:2px solid #dee2e6; padding:10px 12px; }
  table.data-table td { padding:10px 12px; border-bottom:1px solid #f0f0f0; }
  html[data-mode=dark] table.data-table th, html[data-mode=dark] table.data-table td { border-bottom-color:var(--gridline); }
  /* study table: fixed column roles so short values stay on one line and long text wraps in wide columns */
  .table-scroll { overflow-x:auto; }
  table.data-table { table-layout:auto; }
  table.data-table th { white-space:normal; padding:10px 8px; vertical-align:bottom; }
  table.data-table td { padding:10px 8px; }
  table.data-table td { line-height:1.45; }
  table.data-table th:nth-child(2), table.data-table td:nth-child(2),
  table.data-table th:nth-child(5), table.data-table td:nth-child(5) { text-align:right; font-variant-numeric:tabular-nums; }
  table.data-table td:nth-child(2), table.data-table td:nth-child(3), table.data-table td:nth-child(4),
  table.data-table td:nth-child(5) { white-space:nowrap; }
  table.data-table td:nth-child(1) { min-width:190px; color:var(--text-primary); }
  table.data-table td:nth-child(6) { min-width:140px; }
  table.data-table td:nth-child(8) { min-width:150px; }
  table.data-table td:nth-child(9) { min-width:140px; }
  table.data-table .cat-dot { width:9px; height:9px; margin-right:7px; vertical-align:0; }
  table.data-table tbody tr:hover td { background:rgba(127,127,127,.08); }
  html[data-mode=dark] .seg button, html[data-mode=dark] .view-toggle button, html[data-mode=dark] .topic-btn,
  html[data-mode=dark] .era-sel { border-color:var(--gridline); }
</style>
"""
cut = html.index("</style>") + len("</style>")  # after the page's own styles, so these win
html = html[:cut] + house + html[cut:]
assert "loop-story\">" not in html and 'id="pageMap"' in html and 'id="pageTimeline"' in html
dest = REV.parent / "figures" / "aied_semantic_map_supplementary.html"
dest.write_text(html, encoding="utf-8")
print(f"{dest.name}: {len(html) / 1e6:.2f} MB (story section removed: {(b - a) / 1e3:.0f} kB)")

# ---------------------------------------------------------------- the same views inside the dashboard's view tabs
# The dashboard shows this page in a frame (its CSS and scripts would clash with the dashboard's if merged inline).
# Embedded, the page drops its own header and tabs, switches tab on the parent's message and reports its height
# so the frame fits the content without an inner scrollbar.
embed = """<style>
  .viz-root > .eyebrow, .viz-root > h1, .viz-root > .subtitle, .viz-root > .tabnav { display:none; }
  .viz-root { padding:14px 0 8px !important; }
  html[data-mode=dark] { color-scheme:dark; }
  html[data-mode=dark], html[data-mode=dark] .viz-root { --surface-1:#121418; --page:#121418; --text-primary:#e9ebee;
    --text-secondary:#b4bac3; --text-muted:#a3a9b3; --gridline:#3a4049; --baseline:#4a515c; --border:transparent; }
  html[data-mode=dark] body { color:#e9ebee; }
  html[data-mode=dark] .pt.focus { stroke:#e9ebee; }
  html[data-mode=dark] .card, html[data-mode=dark] .viz-root .card { border-color:transparent; box-shadow:none; }
  html[data-mode=dark] body, html[data-mode=dark] .viz-root, html[data-mode=dark] .card { background:#121418; }
  html[data-mode=dark] .tooltip { background:#1a1d22; border-color:#2e333b; color:#e9ebee; }
  html[data-mode=dark] .tooltip .t-title, html[data-mode=dark] .tooltip .t-row .v { color:#e9ebee; }
  html[data-mode=dark] .tooltip .t-row .k, html[data-mode=dark] .tooltip .t-cat { color:#a3a9b3; }
  html[data-mode=dark] .tooltip .t-cat { border-top-color:#2e333b; }
  html[data-mode=dark] select, html[data-mode=dark] button, html[data-mode=dark] .topic-panel { background:#1a1d22; color:#e9ebee; }
  html[data-mode=dark] .seg button.active, html[data-mode=dark] .view-toggle button.active { background:#e9ebee; color:#121418; }
</style>
<script>
addEventListener('message', e => {
  if (e.data && e.data.mode) document.documentElement.dataset.mode = e.data.mode;
  const v = e.data && e.data.view;
  if (v === 'map' || v === 'net') document.getElementById(v === 'map' ? 'tabMapBtn' : 'tabTimelineBtn').click();
});
addEventListener('DOMContentLoaded', () => {
  const root = document.querySelector('.viz-root');
  const report = () => parent.postMessage({suppHeight: root.getBoundingClientRect().height}, '*');
  new ResizeObserver(report).observe(root);
});
</script>
"""
cut2 = cut + len(house)  # after the house styles too, so the embedded overrides win
emb = html[:cut2] + embed + html[cut2:]
(D / "semantic_map.html").write_text(emb, encoding="utf-8")
# inline as a JSON string; every "<" escaped so nothing inside can close or confuse the <script> element
supp = '<script id="supp-html" type="application/json">' + json.dumps(emb, ensure_ascii=False).replace("<", "\\u003c") + "</script>"
assert page.count("<!--SUPP-->") == 1
standalone = page.replace("<!--SUPP-->", supp)
(D / "aied_dashboard_standalone.html").write_text(standalone, encoding="utf-8")
print(f"aied_dashboard_standalone.html: {len(standalone) / 1e6:.2f} MB (dashboard + semantic map + citation network)")

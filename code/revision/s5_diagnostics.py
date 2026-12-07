"""Section 5: search and screening diagnostics (phrase yield, SJR filter effect, language, type, overlap)."""
import json
import re

import pandas as pd

from common import out
from common import (DATA, ERA_FULL, ERA_ORDER, ERA_YEARS, REV, booktabs, era_of, flush_numbers, fmt_int,
                    load_corpus, pct, record, tex_escape, write)

ROUND1 = ["artificial intelligence in education", "AI in education", "machine learning in education",
          "intelligent tutoring system", "adaptive learning system", "educational data mining", "learning analytics",
          "generative AI education", "large language model education", "chatbot education learning",
          "innovation in education artificial intelligence", "deep learning education",
          "natural language processing education", "computer assisted instruction", "AI teaching"]
ROUND2 = ["educational innovation", "innovation in education", "pedagogical innovation",
          "disruptive innovation in education", "innovative teaching practices",
          "technology-enhanced learning innovation", "digital innovation in education",
          "innovation diffusion higher education", "innovation in teacher education", "STEM education innovation"]
R1 = {k.lower(): k for k in ROUND1}
R2 = {k.lower(): k for k in ROUND2}


def strand(kw):
    k = (kw or "").strip().lower()
    if k in R1:
        return "Round 1: AI in education"
    if k in R2:
        return "Round 2: education innovation"
    return "Foundational works (manual)"


pre = pd.read_csv(DATA / "aied_papers_pre_dedup_6125.csv", dtype=str, keep_default_na=False)
df = load_corpus()
for d in (pre, df):
    d["strand"] = d["matched_keyword"].map(strand)
    d["kw"] = d["matched_keyword"].str.strip().str.lower()
screened = df  # 6,048 after de-duplication
eligible_scr = df[df["category"] != "Off-topic"]  # 5,563
inc = df[df["eligible"]]

# ---------------------------------------------------------------- phrase yield
rows = []
for k, name in list(R1.items()) + list(R2.items()):
    a = int((pre["kw"] == k).sum())
    b = int((screened["kw"] == k).sum())
    c = int((eligible_scr["kw"] == k).sum())
    e = int((inc["kw"] == k).sum())
    rows.append({"Strand": "Round 1" if k in R1 else "Round 2", "Search phrase": name,
                 "OpenAlex hits": "[TODO: not logged]", "Records first retrieved by phrase": a,
                 "After de-duplication": b, "After relevance screening": c, "In final corpus": e,
                 "% of retrieved in final corpus": pct(e, a)})
f = pre[pre["strand"] == "Foundational works (manual)"]
rows.append({"Strand": "Manual", "Search phrase": "Foundational works (13 curated records)",
             "OpenAlex hits": "n/a", "Records first retrieved by phrase": len(f),
             "After de-duplication": int((screened["strand"] == "Foundational works (manual)").sum()),
             "After relevance screening": int((eligible_scr["strand"] == "Foundational works (manual)").sum()),
             "In final corpus": int((inc["strand"] == "Foundational works (manual)").sum()),
             "% of retrieved in final corpus": pct((inc["strand"] == "Foundational works (manual)").sum(), len(f))})
py = pd.DataFrame(rows)
tot = {"Strand": "Total", "Search phrase": "", "OpenAlex hits": "",
       **{c: int(py[c].sum()) for c in ["Records first retrieved by phrase", "After de-duplication",
                                        "After relevance screening", "In final corpus"]}}
tot["% of retrieved in final corpus"] = pct(tot["In final corpus"], tot["Records first retrieved by phrase"])
py = pd.concat([py, pd.DataFrame([tot])], ignore_index=True)
py.to_csv(out("tab_phrase_yield.csv"), index=False)
pyl = py.copy()
pyl.columns = ["Strand", "Search phrase", "OpenAlex hits", "Retrieved", "After de-duplication",
               "After screening", "Included", "\\% included"]
pyl["Search phrase"] = pyl["Search phrase"].map(tex_escape)
write("tab_phrase_yield.tex", booktabs(
    pyl, "Yield of each search phrase", "tab:phrase_yield", "llrrrrrr", wide=True, escape=False,
    size="footnotesize",
    notes="Retrieval took at most 300 records per phrase (three pages of 100, OpenAlex relevance order). A record "
          "returned by several phrases is attributed to the first phrase that returned it, in the order listed; "
          "later phrases only add records not already retrieved, so phrase counts are not independent. The total "
          "number of OpenAlex hits per phrase was not stored at retrieval and is not reported. Screening removed "
          "records with no education signal; inclusion additionally required an SJR Q1 or Q2 venue."))
record("5", "records retrieved (pre-dedup, incl. 13 foundational)", len(pre), "data/aied_papers_pre_dedup_6125.csv")

# ---------------------------------------------------------------- SJR filter effect (5,563 -> 3,268)
rem = eligible_scr[~eligible_scr["sjr_quartile"].isin(["Q1", "Q2"])].copy()
rem["quartile_status"] = rem["sjr_quartile"].map(
    lambda q: {"Q3": "Q3", "Q4": "Q4", "": "Venue not in SJR", "-": "In SJR, no quartile"}.get(q, q))
TYPE = {"article": "Journal article", "review": "Journal article", "editorial": "Journal article",
        "conference-paper": "Conference paper", "conference-abstract": "Conference paper",
        "book": "Book or book chapter", "book-chapter": "Book or book chapter", "book-review": "Other",
        "preprint": "Preprint", "report": "Other", "dissertation": "Other", "other": "Other",
        "paratext": "Other", "reference-entry": "Other", "dataset": "Other", "data-paper": "Other"}
rem["type_group"] = rem["type"].map(lambda t: TYPE.get(t, "Other"))
xt = pd.crosstab(rem["type_group"], rem["quartile_status"], margins=True, margins_name="Total")
xt.to_csv(out("sjr_removed_type_by_quartile.csv"))
era_tab = pd.DataFrame({
    "Era": [ERA_FULL[e] for e in ERA_ORDER], "Years": [ERA_YEARS[e] for e in ERA_ORDER],
    "Screened in": [int((eligible_scr["era"] == e).sum()) for e in ERA_ORDER],
    "Removed by SJR filter": [int((rem["era"] == e).sum()) for e in ERA_ORDER]})
era_tab["% removed"] = [pct(r, s) for r, s in zip(era_tab["Removed by SJR filter"], era_tab["Screened in"])]
era_tab["Included"] = era_tab["Screened in"] - era_tab["Removed by SJR filter"]
era_tab.to_csv(out("sjr_removed_by_era.csv"), index=False)
record("5", "records removed by SJR filter", len(rem), "data/aied_papers.csv")
for _, r in era_tab.iterrows():
    record("5", f"SJR removed in era {r['Era']}", f"{r['Removed by SJR filter']} of {r['Screened in']} ({r['% removed']}%)",
           "data/aied_papers.csv")
type_tab = pd.crosstab(rem["type_group"], rem["era"]).reindex(columns=ERA_ORDER).fillna(0).astype(int)
type_tab.rename(columns=ERA_FULL).to_csv(out("sjr_removed_type_by_era.csv"))

etl = era_tab.copy()
etl = etl.map(lambda v: tex_escape(v).replace("–", "--") if isinstance(v, str) else v)
etl.columns = ["Era", "Years", "Screened in", "Removed (not Q1/Q2)", "\\% removed", "Included"]
write("tab_sjr_filter.tex", booktabs(
    etl, "Records removed by the SJR quartile filter, by era", "tab:sjr_filter", "p{4.2cm}lrrrr", wide=True,
    escape=False, size="footnotesize",
    notes=f"Of the {fmt_int(len(rem))} records removed, "
          + "; ".join(f"{tex_escape(k)}: {v}" for k, v in xt.loc["Total"].drop("Total").items())
          + ". By document type: "
          + "; ".join(f"{tex_escape(k).lower()}: {v}" for k, v in xt["Total"].drop("Total").items()) + "."))

# ---------------------------------------------------------------- language and document type of the final corpus
js = json.loads((DATA / "aied_papers.json").read_text(encoding="utf-8"))
lang = {r.get("openalex_id") or ("T:" + r.get("title", "")): r.get("detected_language", "") for r in js}
inc_keys = inc["openalex_id"].where(inc["openalex_id"] != "", "T:" + inc["title"])
lv = inc_keys.map(lang).fillna("").replace("", "unknown").value_counts()
lv.rename_axis("detected_language").rename("n").to_csv(out("final_corpus_language.csv"))
tv = inc["type"].value_counts()
tv.rename_axis("openalex_type").rename("n").to_csv(out("final_corpus_doctype.csv"))
for k, v in lv.items():
    record("5", f"final corpus language {k}", int(v), "data/aied_papers.json detected_language")
for k, v in tv.items():
    record("5", f"final corpus type {k}", int(v), "data/aied_papers.csv type")

# ---------------------------------------------------------------- strand overlap (observable part only)
def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower())


def norm_title(t):
    t = re.sub(r"[^a-z0-9 ]", " ", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()


parent = list(range(len(pre)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for key_fn in (lambda r: norm_doi(r["doi"]), lambda r: (norm_title(r["title"]), r["year"].strip())
               if norm_title(r["title"]) and r["year"].strip() else ""):
    groups = {}
    for i, r in pre.iterrows():
        k = key_fn(r)
        if k:
            groups.setdefault(k, []).append(i)
    for idx in groups.values():
        for j in idx[1:]:
            parent[find(j)] = find(idx[0])
pre["grp"] = [find(i) for i in range(len(pre))]
g = pre.groupby("grp").agg(size=("strand", "size"), strands=("strand", lambda s: " + ".join(sorted(set(s)))))
dup = g[g["size"] > 1]
ov = dup.groupby("strands").agg(groups=("size", "size"), records=("size", "sum")).reset_index()
ov["removed_as_duplicates"] = ov["records"] - ov["groups"]
ov.to_csv(out("strand_overlap_duplicates.csv"), index=False)
record("5", "duplicate groups (DOI or title+year) in pre-dedup set", len(dup), "s5_diagnostics.py union-find")
record("5", "records removed as duplicates", int(ov["removed_as_duplicates"].sum()), "s5_diagnostics.py")

# ---------------------------------------------------------------- paragraph
worst = era_tab.sort_values("% removed", key=lambda s: s.astype(float), ascending=False).head(2)
cross = ov[ov["strands"].str.contains(r"\+")]
para = (
    f"Table~\\ref{{tab:phrase_yield}} reports the yield of each search phrase. The SJR quartile filter removed "
    f"{fmt_int(len(rem))} of {fmt_int(len(eligible_scr))} screened records (Table~\\ref{{tab:sjr_filter}}). "
    f"The highest removal rates were in the {tex_escape(worst.iloc[0]['Era'])} era "
    f"({worst.iloc[0]['% removed']}\\%) and the {tex_escape(worst.iloc[1]['Era'])} era "
    f"({worst.iloc[1]['% removed']}\\%). Of the {fmt_int(len(inc))} included records, {lv.get('en', 0):,} were "
    f"detected as English and {tv.get('article', 0):,} were OpenAlex type \\emph{{article}}. De-duplication by "
    f"DOI and by normalised title plus year found {len(dup)} groups of duplicate records "
    f"({int(ov['removed_as_duplicates'].sum())} records removed); "
    f"{int(cross['groups'].sum()) if len(cross) else 0} of these groups spanned more than one search strand. "
    f"Records returned under the same OpenAlex identifier by more than one phrase or round were dropped at "
    f"retrieval without being logged, so the full overlap between strands cannot be reported.\n")
write("para_search_diagnostics.tex", para)
flush_numbers("s5_diagnostics.py")
print(py.to_string())
print(xt.to_string())
print(era_tab.to_string())
print(lv.to_string())
print(tv.to_string())
print(ov.to_string())

"""Check the enabling-technology background flag against the 65 era milestones, which the authors placed by hand.

Usage (from this folder):  python milestone_check.py
A milestone on the Advancement in Computing & the Internet lane should be flagged as background; one on the
Integration of AI into Education or Impact of AI on Education lane should not. Writes
data/milestone_background_check.csv and text/para_enabling_background.tex.
"""
import re

# Milestones (data/milestones_65.csv row) that are themselves included studies, matched by hand on year and title.
# Rows not listed are books, conference papers, software or reports that are not in the corpus.
MILESTONE_MATCH = {
    0: (1950, "Computing Machinery and Intelligence"),
    23: (1985, "Intelligent Tutoring Systems"),
    34: (2013, "Learning Analytics"),
    35: (2012, "Data mining in education"),
    44: (1954, "The Science of Learning and the Art of Teaching"),
    46: (1968, "Computer-Assisted Instruction"),
    47: (1969, "Comparison of several feedback methods"),
    53: (2011, "What is assessment for learning"),
    54: (2013, "Rethinking feedback practices"),
    55: (2017, "A Review of Self-regulated Learning: Six Models"),
    56: (2017, "Variables associated with achievement"),
    57: (2017, "The relation between 21st-century skills and digital skills"),
    60: (2023, "ChatGPT for good"),
    61: (2023, "What Is the Impact of ChatGPT on Education"),
    62: (2023, "What if the devil is my guardian angel"),
    41: (2020, "Multimodal Data Fusion in Learning Analytics"),
    43: (2024, "Artificial intelligence in education: A systematic literature review"),
    63: (2023, "So what if ChatGPT wrote it"),
}


def main():
    """Check the enabling-technology background flag against the 65 era milestones, which the authors placed by hand.

    The expected flag for each lane is given in the module docstring above.
    """
    import pandas as pd

    from common import DATA, LANES, REV, enabling_background, load_included, out
    COMPUTING = LANES[0]

    inc = load_included()
    inc["bg"] = enabling_background(inc)
    flag = inc[inc["bg"]]
    ms = pd.read_csv(DATA / "milestones_65.csv")
    rows = []
    for i, m in ms.iterrows():
        expected = "background" if m["lane"] == COMPUTING else "education"
        rec = {"no": i + 1, "lane": m["lane"], "year": m["year"], "milestone": m["milestone"],
               "citation": m["citation"], "expected": expected, "in_corpus": "no", "title": "", "journal": "",
               "flagged_as": "", "agrees": ""}
        if i in MILESTONE_MATCH:
            yr, t = MILESTONE_MATCH[i]
            hit = inc[(inc["year_i"] == yr) & inc["title"].str.contains(t, regex=False)]
            if len(hit) > 1:
                hit = hit[hit["title"].str.strip() == t]
            assert len(hit) == 1, (i, t, len(hit))
            h = hit.iloc[0]
            got = "background" if h["bg"] else "education"
            rec.update(in_corpus="yes", title=h["title"].strip(), journal=h["venue"], flagged_as=got,
                       agrees="yes" if got == expected else "no",
                       has_abstract="yes" if str(h["abstract"]).strip() not in ("", "nan") else "no")
        rows.append(rec)
    sheet = pd.DataFrame(rows)
    path = out("milestone_background_check.csv")
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    hit = sheet[sheet["in_corpus"] == "yes"]
    ok = hit[hit["agrees"] == "yes"]
    miss = hit[hit["agrees"] == "no"]
    print(f"{len(hit)} of {len(ms)} milestones are included studies; flag agrees for {len(ok)}; written to {path}")
    print(miss[["citation", "title", "expected", "flagged_as"]].to_string())

    # methods paragraph; every number computed here
    N, k = len(inc), len(flag)
    top_cl = flag["topic"].value_counts()
    top15 = int(enabling_background(inc.sort_values("cites", ascending=False).head(15)).sum())
    tr = flag["category"].value_counts()
    n_comp = int((hit["lane"] == COMPUTING).sum())
    n_edu = len(hit) - n_comp
    def why(r):
        cite = re.sub(r",\s*(\d{4})$", r" (\1)", r.citation).replace("&", chr(92) + "&")
        reason = ("its record has no abstract and neither its title nor its journal name contains an education term"
                  if r.has_abstract == "no" else
                  "none of its title, journal name and abstract contains one of the education terms")
        return f"{cite}, ``{r.title}'' ({reason})"
    ws = [why(r) for r in miss.itertuples()]
    miss_txt = ws[0] if len(ws) == 1 else "; ".join(ws[:-1]) + "; and " + ws[-1]
    para = (
        "The search strategy retrieved records on the technologies behind educational applications as well as on "
        "education itself, in line with the review's parallel tracks. To make this visible, we flagged as "
        "\\emph{enabling-technology background} every included study with no education term in its title, journal "
        "name or abstract (education terms: educat*, teach*, student*, school*, pupil*, classroom*, curricul*, "
        "pedagog*, tutor*, learner*, universit*, college*, literacy, MOOC, e-learning, instruction*, course*; "
        "``learning'' alone was not counted because it also denotes machine learning). "
        f"Of the {N:,} included studies, {k:,} ({100 * k / N:.1f}\\%) were flagged: "
        f"{tr.get('AI in Education', 0):,} in the AI in Education track, {tr.get('Education', 0):,} in Education and "
        f"{tr.get('Technology in Education', 0):,} in Technology in Education. "
        f"The {re.sub(r'\s*\(.*\)$', '', top_cl.index[0]).replace('&', chr(92) + '&')} cluster accounted for {int(top_cl.iloc[0]):,} of them. "
        f"They include {top15} of the 15 most-cited studies. We retained them as context for the methods and "
        "infrastructure on which educational applications draw, and report them separately in the interactive "
        "supplement (``Study focus'' filter). "
        f"We checked the flag against the {len(ms)} milestones that define the eras, each placed by hand on the "
        "Advancement in Computing \\& the Internet, Integration of AI into Education or Impact of AI on Education "
        "lane of Fig. 7. "
        f"Of these, {len(hit)} are themselves included studies ({n_comp} on the computing lane, "
        f"{n_edu} on the two education lanes); the rest are books, conference papers, software releases or reports. "
        f"The flag matched the lane for {len(ok)} of the {len(hit)}"
        + ((". The other one, which its lane places in education, was flagged as background: " if len(miss) == 1 else
            f". The other {['', '', 'two', 'three', 'four'][len(miss)] if len(miss) < 5 else len(miss)}, which their lanes place in "
            "education, were flagged as background: ") + miss_txt + "." if len(miss) else ".")
    )
    (REV / "text" / "para_enabling_background.tex").write_text(para + "\n", encoding="utf-8")
    print("text/para_enabling_background.tex written")



if __name__ == "__main__":
    main()

"""Validation of the automated labels on a 20% stratified sample (654 of 3,268 records).

  sample: draw the sample, write the blind coding file, the hidden key and fig_validation_sample.
  check:  after both coders have filled the blind file, compute agreement and write tab_validation.tex,
          para_validation_methods.tex and fig_validation_agreement. Optional argument: a coded CSV path.

One file, one function per step. Run a step by name:
  python validation.py <step> [arguments of that step]

Steps:
  sample                       Section 3: classifier branch counts, and the stratified 20% validation sample (blind file + key).  (was s3_validation_sample.py)
  check                        Validate automated labels against the human-coded 20% sample.  (was validate.py)
  background                   Check the enabling-technology background flag against the 65 era milestones.
"""
import re
import sys


# ============================================================================================================
# STEP: sample   (was s3_validation_sample.py)
# ============================================================================================================
def step_sample():
    """Section 3: classifier branch counts, and the stratified 20% validation sample (blind file + key).

Sample size: 20% of the 3,268 included records = 654, allocated to eras in proportion to era size
(largest-remainder rounding), drawn at random within each era with seed 42.
"""
    import math

    import numpy as np
    import pandas as pd

    from common import (ERA_ORDER, REV, SEED, out, booktabs, fmt_int, flush_numbers, load_corpus, load_included, pct,
                        record, write)

    df = load_corpus()
    inc = load_included()

    # ---------------------------------------------------------------- classifier branches
    BRANCH = {
        "no education stem in title/abstract/concepts": "Off-topic (no education stem)",
        "unambiguous AI concept or keyword present": "AI signal -> AI in Education",
        "edtech concept or keyword present, no AI signal": "Technology signal -> Technology in Education",
        "education-related, no AI/tech signal": "Remainder -> Education",
    }


    def branch(reason):
        if reason in BRANCH:
            return BRANCH[reason]
        if reason.startswith("manual review"):
            return "Ambiguous 'deep learning' -> manual review"
        return "Other: " + reason


    df["branch"] = df["category_reason"].map(branch)
    inc["branch"] = inc["category_reason"].map(branch)
    b_all = df["branch"].value_counts()
    b_inc = inc["branch"].value_counts()
    bt = pd.DataFrame({"Screened (n = 6,048)": b_all, "Included (n = 3,268)": b_inc}).fillna(0).astype(int)
    bt.index.name = "Rule branch"
    bt.to_csv(out("classifier_branches.csv"))
    manual = df[df["branch"].str.startswith("Ambiguous")]["category"].value_counts()
    for k, v in b_all.items():
        record("3", f"branch count (6,048): {k}", int(v), "aied_papers.csv category_reason; classify_rule_based.py")
    for k, v in b_inc.items():
        record("3", f"branch count (3,268): {k}", int(v), "aied_papers.csv category_reason")
    for k, v in manual.items():
        record("3", f"manual review outcome: {k}", int(v), "finalize_classification.py MANUAL dict")

    # ---------------------------------------------------------------- stratified 20% sample
    N = len(inc)
    n_target = round(0.20 * N)
    sizes = inc["era"].value_counts().reindex(ERA_ORDER).fillna(0).astype(int)
    quota = sizes * n_target / N
    alloc = np.floor(quota).astype(int)
    rem = n_target - alloc.sum()
    for e in (quota - alloc).sort_values(ascending=False).index[:rem]:
        alloc[e] += 1
    alloc = alloc.clip(lower=np.minimum(1, sizes))  # keep every era represented

    rng = np.random.default_rng(SEED)
    parts = []
    for e in ERA_ORDER:
        pool = inc[inc["era"] == e]
        take = rng.choice(pool.index.to_numpy(), size=int(alloc[e]), replace=False)
        parts.append(inc.loc[np.sort(take)])
    samp = pd.concat(parts)
    samp = samp.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle so era/track order is not visible
    samp.insert(0, "sample_id", [f"V{i + 1:03d}" for i in range(len(samp))])

    # The sample verifies the automated and harvested labels (author's decision, 2026-12-03); Biesta purposes are not
    # coded here because they come from the author's own reading of the literature.
    from common import CLUSTER_FULL

    NO_TOPIC = "None of these topics"
    FIELDS = ["topic", "year", "title_correct", "country", "track", "target"]
    blind = samp[["sample_id", "openalex_id", "doi", "title", "year", "venue", "abstract"]].copy()
    for c in ("coder1", "coder2", "consensus"):
        for f in FIELDS:
            blind[f"{c}_{f}"] = ""
        blind[f"{c}_note"] = ""
    blind.to_csv(out("validation_sample_blind.csv"), index=False, encoding="utf-8-sig")

    key = samp[["sample_id", "openalex_id", "era", "year", "category", "branch", "target", "first_author_country_name",
                "all_countries_names", "cluster"]].rename(columns={
        "category": "rule_track", "target": "auto_target", "first_author_country_name": "auto_country_first",
        "all_countries_names": "auto_country_all", "year": "auto_year"})
    key["auto_topic"] = key["cluster"].map(lambda c: NO_TOPIC if c == "Unclustered" else CLUSTER_FULL[c])
    key["auto_title_correct"] = "1"  # the stored title is the claim under test
    key.to_csv(out("validation_key.csv"), index=False, encoding="utf-8-sig")

    alloc_df = pd.DataFrame({"era": ERA_ORDER, "population": sizes.values, "sample": alloc.values})
    alloc_df["sampling_fraction_pct"] = (100 * alloc_df["sample"] / alloc_df["population"]).round(1)
    alloc_df.to_csv(out("validation_allocation.csv"), index=False)
    record("3", "validation sample size", len(samp), "validation.py sample (20% of 3,268, seed 42)")

    # ---------------------------------------------------------------- precision achievable with this n
    n = len(samp)
    fpc = (N - n) / (N - 1)
    prec = []
    for p in (0.70, 0.80, 0.90):
        hw = 1.96 * math.sqrt(p * (1 - p) / n * fpc)
        prec.append({"quantity": f"accuracy {p:.2f}", "n": n, "ci95_halfwidth": round(hw, 3)})
    # kappa: large-sample SE (Fleiss, Cohen & Everitt 1969 simplified form) for a binary code
    for prev in (0.15, 0.30, 0.50):
        for po in (0.85, 0.90):
            pe = prev ** 2 + (1 - prev) ** 2
            k = (po - pe) / (1 - pe)
            se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
            prec.append({"quantity": f"kappa, prevalence {prev:.2f}, agreement {po:.2f}", "n": n,
                         "kappa": round(k, 2), "ci95_halfwidth": round(1.96 * se, 3)})
    # smallest era cells
    pr = pd.DataFrame(prec)
    pr.to_csv(out("validation_precision.csv"), index=False)

    # ---------------------------------------------------------------- figure: sample vs corpus composition
    from common import ERA_FULL, ERA_YEARS, PAGE_W, PALETTE, TRACKS, save_fig, setup_mpl

    setup_mpl()
    import matplotlib.pyplot as plt

    comp = []
    for dim, levels, lab in (("era", ERA_ORDER, lambda e: f"{ERA_FULL[e]} ({ERA_YEARS[e]})"),
                             ("category", TRACKS, lambda t: t)):
        for lv in levels:
            comp.append({"dimension": "Era" if dim == "era" else "Track", "level": lab(lv),
                         "corpus_n": int((inc[dim] == lv).sum()), "sample_n": int((samp[dim] == lv).sum())})
    comp = pd.DataFrame(comp)
    for c in ("corpus", "sample"):
        comp[f"{c}_pct"] = comp.groupby("dimension")[f"{c}_n"].transform(lambda s: 100 * s / s.sum()).round(1)
    comp.to_csv(out("fig_validation_sample.csv"), index=False)

    fig, axes = plt.subplots(2, 1, figsize=(PAGE_W, 3.9), gridspec_kw={"height_ratios": [7, 3]})
    for ax, dim in zip(axes, ["Era", "Track"]):
        s = comp[comp["dimension"] == dim].iloc[::-1]
        y = np.arange(len(s))
        ax.barh(y + 0.19, s["corpus_pct"], height=0.36, color=PALETTE[0], label=f"Included corpus (n = {N:,})")
        ax.barh(y - 0.19, s["sample_pct"], height=0.36, color=PALETTE[1], label=f"Validation sample (n = {len(samp):,})")
        for yi, (cp, sp_, sn) in enumerate(zip(s["corpus_pct"], s["sample_pct"], s["sample_n"])):
            ax.text(max(cp, sp_) + 1, yi, f"{sn}", va="center", fontsize=7)
        ax.set_yticks(y, list(s["level"]))
        ax.set_xlabel("Share of records (%)")
        ax.set_title(f"By {dim.lower()}", loc="left", fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, comp.loc[comp["dimension"] == dim, ["corpus_pct", "sample_pct"]].to_numpy().max() * 1.18)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    fig.text(0.0, -0.02, "Numbers beside the bars are the sampled records in each group.", fontsize=7, va="top")
    save_fig(fig, "fig_validation_sample")
    plt.close(fig)

    flush_numbers("validation.py sample")
    print(bt.to_string())
    print(manual.to_string())
    print(alloc_df.to_string())
    print(pr.to_string())
    print(samp["category"].value_counts().to_string())


# ============================================================================================================
# STEP: check   (was validate.py)
# ============================================================================================================
def step_check():
    """Validate automated labels against the human-coded 20% sample.

Usage (from revision/):  python validation.py check [coded_file.csv]
  default coded file: validation_sample_blind.csv (filled in by coder 1 and coder 2)

Reads
  - the coded sample (coder1_*, coder2_*, optional consensus_* columns)
  - validation_key.csv               (topic cluster, OpenAlex year and country, rule track, embedding target)
Writes
  - validation_results.csv           (every comparison, every metric)
  - validation_per_class.csv         (precision / recall per class)
  - tab_validation.tex, para_validation_methods.tex

Consensus rule: a filled consensus_<field> wins; otherwise the value both coders agree on;
records where coders disagree and no consensus is entered are dropped from consensus comparisons
and counted as unresolved.
"""
    import sys
    from pathlib import Path

    import pandas as pd
    from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support

    from common import out, short_countries

    REV = Path(__file__).resolve().parent
    _arg = sys.argv[1] if len(sys.argv) > 1 else "validation_sample_blind.csv"
    coded_path = Path(_arg) if Path(_arg).exists() else out(_arg)

    FIELDS = ["topic", "year", "title_correct", "country", "track", "target"]
    BINARY = ["title_correct"]
    NO_KAPPA = {"year", "title_correct"}  # exact-match checks: accuracy only (kappa is unstable at prevalence near 1)
    TRACK_ALIASES = {"aied": "AI in Education", "ai in education": "AI in Education", "ai": "AI in Education",
                     "education": "Education", "edu": "Education", "tech": "Technology in Education",
                     "tech in ed": "Technology in Education", "technology in education": "Technology in Education"}


    def norm(field, v):
        if pd.isna(v):
            return None
        s = str(v).strip()
        if s == "":
            return None
        if field in BINARY:
            return {"1": "1", "yes": "1", "y": "1", "true": "1", "0": "0", "no": "0", "n": "0",
                    "false": "0"}.get(s.lower(), s)
        if field == "track":
            return TRACK_ALIASES.get(s.lower(), s)
        if field == "country":  # the key may hold the ISO form ("Korea, Republic of"), coders the common one
            return short_countries(s).lower()
        if field == "year":
            try:
                return str(int(float(s)))
            except ValueError:
                return s
        return s.lower()


    coded = pd.read_csv(coded_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key = pd.read_csv(out("validation_key.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d = coded.merge(key, on=["sample_id", "openalex_id"], how="left")


    for f in FIELDS:
        for who in ("coder1", "coder2", "consensus"):
            col = f"{who}_{f}"
            d[col] = d[col].map(lambda v, f=f: norm(f, v)) if col in d else None
        agree = d[f"coder1_{f}"].where(d[f"coder1_{f}"] == d[f"coder2_{f}"])
        d[f"final_{f}"] = d[f"consensus_{f}"].where(d[f"consensus_{f}"].notna(), agree)

    AUTO = {"topic": ("auto_topic", "UMAP + HDBSCAN topic"),
            "year": ("auto_year", "OpenAlex publication year"),
            "title_correct": ("auto_title_correct", "OpenAlex title")}
    AUTO["track"] = ("rule_track", "Rule-based classifier")
    AUTO["country"] = ("auto_country_first", "OpenAlex first-author country")
    AUTO["target"] = ("auto_target", "Embedding zero-shot")

    rows, per_class = [], []


    def compare(field, a_col, b_col, label):
        if a_col not in d or b_col not in d:
            rows.append({"field": field, "comparison": label, "n": 0, "note": f"missing column {b_col}"})
            return
        a = d[a_col]
        b = d[b_col].map(lambda v: norm(field, v))
        m = a.notna() & b.notna()
        if m.sum() == 0:
            rows.append({"field": field, "comparison": label, "n": 0, "note": "no coded records yet"})
            return
        y1, y2 = a[m].astype(str), b[m].astype(str)
        rows.append({"field": field, "comparison": label, "n": int(m.sum()),
                     "accuracy": round(accuracy_score(y1, y2), 3),
                     "kappa": round(cohen_kappa_score(y1, y2), 3)
                     if field not in NO_KAPPA and y1.nunique() + y2.nunique() > 2 else None})
        labels = sorted(set(y1) | set(y2))
        p, r, f1, s = precision_recall_fscore_support(y1, y2, labels=labels, zero_division=0)
        for lab, pp, rr, ff, ss in zip(labels, p, r, f1, s):
            per_class.append({"field": field, "comparison": label, "class": lab, "precision": round(pp, 3),
                              "recall": round(rr, 3), "f1": round(ff, 3), "support_reference": int(ss)})


    for f in FIELDS:
        compare(f, f"coder1_{f}", f"coder2_{f}", "Coder 1 vs coder 2")
        col, lab = AUTO[f]
        compare(f, f"final_{f}", col, f"Consensus vs {lab}")

    res = pd.DataFrame(rows)
    res.to_csv(out("validation_results.csv"), index=False)
    pd.DataFrame(per_class).to_csv(out("validation_per_class.csv"), index=False)
    unresolved = {f: int((d[f"coder1_{f}"].notna() & d[f"coder2_{f}"].notna() &
                          (d[f"coder1_{f}"] != d[f"coder2_{f}"]) & d[f"consensus_{f}"].isna()).sum()) for f in FIELDS}


    def cell(f, comp, metric):
        if metric == "kappa" and f in NO_KAPPA:
            return "--"
        r = res[(res["field"] == f) & (res["comparison"].str.startswith(comp))]
        if r.empty or r["n"].iat[0] == 0 or pd.isna(r.get(metric, pd.Series([None])).iat[0]):
            return "[TODO]"
        return f"{r[metric].iat[0]:.2f}"


    def ncell(f, comp):
        r = res[(res["field"] == f) & (res["comparison"].str.startswith(comp))]
        return "[TODO]" if r.empty or r["n"].iat[0] == 0 else str(r["n"].iat[0])


    NAMES = {"topic": "Topic cluster", "year": "Publication year", "title_correct": "Title",
             "track": "Track", "country": "Country (first author)", "target": "Application target"}
    lines = []
    for f in FIELDS:
        lines.append(f"{NAMES[f]} & {AUTO[f][1]} & {ncell(f, 'Coder')} & {cell(f, 'Coder', 'accuracy')} & "
                     f"{cell(f, 'Coder', 'kappa')} & {ncell(f, 'Consensus')} & {cell(f, 'Consensus', 'accuracy')} & "
                     f"{cell(f, 'Consensus', 'kappa')} \\\\")
    tex = r"""\begin{table*}[!t]
\centering
\caption{Agreement between human coders and automated labels on the validation sample}
\label{tab:validation}
\begin{tabular}{llrrrrrr}
\toprule
 & & \multicolumn{3}{c}{Coder 1 vs coder 2} & \multicolumn{3}{c}{Consensus vs automated} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Field & Automated method & $n$ & Acc. & $\kappa$ & $n$ & Acc. & $\kappa$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}{\footnotesize Sample: 654 records (20\% of the included corpus), stratified by era, seed 42.
Acc.: proportion of exact agreement; $\kappa$: Cohen's kappa (not reported for year and title, which are
exact-match checks against the publisher record). Topic: coders chose one of the 11 topics in Table~III or
``none of these topics'' (compared with Unclustered). Per-class precision and recall are in
validation\_per\_class.csv.\par}
\end{table*}
"""
    (out("tab_validation.tex")).write_text(tex, encoding="utf-8")

    para = (
        "To validate the automated labels, we drew a stratified random sample of 654 records (20\\% of the 3,268 "
        "included records), allocated to eras in proportion to their size (seed 42). With this sample, an observed "
        "accuracy of 0.80 has a 95\\% confidence interval of about $\\pm 0.03$. Two coders independently checked each "
        "record's publication year and title against the publisher record (via the DOI) and assigned its topic, "
        "first-author country, track and application target, blind to the automated labels. Disagreements "
        "([TODO] records) were resolved by discussion. Against the consensus labels "
        "(Table~\\ref{tab:validation}), the topic clusters reached accuracy "
        f"{cell('topic', 'Consensus', 'accuracy')} ($\\kappa = $ {cell('topic', 'Consensus', 'kappa')}), the "
        f"rule-based track classifier {cell('track', 'Consensus', 'accuracy')} "
        f"($\\kappa = $ {cell('track', 'Consensus', 'kappa')}), the application targets "
        f"{cell('target', 'Consensus', 'accuracy')} ($\\kappa = $ {cell('target', 'Consensus', 'kappa')}) and the "
        f"OpenAlex first-author country {cell('country', 'Consensus', 'accuracy')}; "
        f"{cell('year', 'Consensus', 'accuracy')} of publication years and "
        f"{cell('title_correct', 'Consensus', 'accuracy')} of titles matched the publisher record.\n")
    (out("para_validation_methods.tex")).write_text(para, encoding="utf-8")

    # ---------------------------------------------------------------- figure: kappa per field with bootstrap 95% CI
    def boot_kappa(a_col, b_col, field, reps=1000, seed=42):
        if a_col not in d or b_col not in d:
            return None
        a, b = d[a_col], d[b_col].map(lambda v: norm(field, v))
        m = a.notna() & b.notna()
        if m.sum() < 10:
            return None
        y1, y2 = a[m].astype(str).to_numpy(), b[m].astype(str).to_numpy()
        if len(set(y1) | set(y2)) < 2:
            return None
        import numpy as np
        rng = np.random.default_rng(seed)
        ks = []
        for _ in range(reps):
            i = rng.integers(0, len(y1), len(y1))
            if len(set(y1[i]) | set(y2[i])) > 1:
                ks.append(cohen_kappa_score(y1[i], y2[i]))
        return cohen_kappa_score(y1, y2), np.percentile(ks, 2.5), np.percentile(ks, 97.5), int(m.sum())


    pts = []
    for f in [f for f in FIELDS if f not in NO_KAPPA]:
        for lab, a_col, b_col in (("Coder 1 vs coder 2", f"coder1_{f}", f"coder2_{f}"),
                                  ("Consensus vs automated label", f"final_{f}", AUTO[f][0])):
            r = boot_kappa(a_col, b_col, f)
            if r:
                pts.append({"field": NAMES[f], "comparison": lab, "kappa": r[0], "ci_low": r[1], "ci_high": r[2],
                            "n": r[3]})
    if pts:
        from common import COL_W, DARK, MID_W, PALETTE, save_fig, setup_mpl
        setup_mpl()
        import matplotlib.pyplot as plt
        pdf = pd.DataFrame(pts)
        pdf.to_csv(out("fig_validation_agreement.csv"), index=False)
        order = [NAMES[f] for f in FIELDS if NAMES[f] in set(pdf["field"])]
        fig, ax = plt.subplots(figsize=(MID_W, 0.45 + 0.32 * len(order)))
        for k, comp in enumerate(["Coder 1 vs coder 2", "Consensus vs automated label"]):
            s = pdf[pdf["comparison"] == comp].set_index("field").reindex(order)
            y = [len(order) - 1 - order.index(fl) + (0.14 if k == 0 else -0.14) for fl in s.index]
            ax.errorbar(s["kappa"], y, xerr=[s["kappa"] - s["ci_low"], s["ci_high"] - s["kappa"]], fmt="o", ms=4,
                        color=PALETTE[k], ecolor=PALETTE[k], elinewidth=1, capsize=2, label=comp)
        for x0, lab in ((0.4, "0.40"), (0.6, "0.60"), (0.8, "0.80")):
            ax.axvline(x0, color="#DDDDDD", lw=0.6, zorder=0)
        ax.set_yticks(range(len(order)), order[::-1])
        ax.set_xlim(min(0, pdf["ci_low"].min() - 0.05), 1)
        ax.set_xlabel("Cohen's kappa (95% bootstrap confidence interval)")
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
        save_fig(fig, "fig_validation_agreement")
        plt.close(fig)

    print(res.to_string())
    print("unresolved disagreements:", unresolved)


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


def step_background():
    """Check the enabling-technology background flag against the 65 era milestones, which the authors placed by hand.

    A milestone on the Computing and internet lane should be flagged as background; one on the AI in education or
    Education lane should not. Writes validation/validation_milestones_background.csv and
    text/para_enabling_background.tex.
    """
    import pandas as pd

    from common import DATA, REV, enabling_background, load_included, out

    inc = load_included()
    inc["bg"] = enabling_background(inc)
    flag = inc[inc["bg"]]
    ms = pd.read_csv(DATA / "milestones_65.csv")
    rows = []
    for i, m in ms.iterrows():
        expected = "background" if m["lane"] == "Computing & internet" else "education"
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
    path = out("validation_milestones_background.csv")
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
    n_comp = int((hit["lane"] == "Computing & internet").sum())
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
        "Computing and internet, AI in education or Education lane. "
        f"Of these, {len(hit)} are themselves included studies ({n_comp} on the Computing and internet lane, "
        f"{n_edu} on the two education lanes); the rest are books, conference papers, software releases or reports. "
        f"The flag matched the lane for {len(ok)} of the {len(hit)}"
        + ((". The other one, which its lane places in education, was flagged as background: " if len(miss) == 1 else
            f". The other {['', '', 'two', 'three', 'four'][len(miss)] if len(miss) < 5 else len(miss)}, which their lanes place in "
            "education, were flagged as background: ") + miss_txt + "." if len(miss) else ".")
    )
    (REV / "text" / "para_enabling_background.tex").write_text(para + "\n", encoding="utf-8")
    print("text/para_enabling_background.tex written")


STEPS = {"sample": step_sample, "check": step_check, "background": step_background}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

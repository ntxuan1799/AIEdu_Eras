"""Section 4: descriptive results (trend, geography, sector, targets by era, gaps, citations, milestones)."""
import textwrap

import numpy as np
import pandas as pd

from common import out
from common import (draw_era_key, COL_W, DARK, DATA, ERA_FULL, ERA_ORDER, ERA_TICK, ERA_YEARS, ERAS, GREY, MID_W, PAGE_W,
                    PALETTE, REV, TRACKS, booktabs, era_of, flush_numbers, fmt_int, load_included, pct, record,
                    save_fig, setup_mpl, tex_escape, write)

setup_mpl()
import matplotlib.pyplot as plt

inc = load_included()
N = len(inc)
SRC = "data/aied_papers.csv (Q1/Q2, not Off-topic)"

# ---------------------------------------------------------------- publication trend
yr = pd.crosstab(inc["year_i"].astype(int), inc["category"]).reindex(columns=TRACKS).fillna(0).astype(int)
yr = yr.reindex(range(int(yr.index.min()), int(yr.index.max()) + 1), fill_value=0)
yr["Total"] = yr[TRACKS].sum(axis=1)
yr.to_csv(out("fig_trend.csv"))
first50 = int(yr.index[yr["Total"] >= 50][0])
first100 = int(yr.index[yr["Total"] >= 100][0])
n_ge2022 = int((inc["year_i"] >= 2022).sum())
n_gt2022 = int((inc["year_i"] > 2022).sum())
max_year = int(inc["year_i"].max())
record("4", "first year with >= 50 included studies", first50, SRC)
record("4", "first year with >= 100 included studies", first100, SRC)
record("4", "studies published 2022 or later (n, %)", f"{n_ge2022} ({pct(n_ge2022, N)}%)", SRC)
record("4", "studies published after 2022 (n, %)", f"{n_gt2022} ({pct(n_gt2022, N)}%)", SRC)
record("4", f"studies in most recent year {max_year}", int(yr.loc[max_year, "Total"]), SRC)

fig, ax = plt.subplots(figsize=(PAGE_W, 3.0))
for k, t in enumerate(TRACKS):
    ax.plot(yr.index, yr[t], color=PALETTE[k], lw=1.6, label=t)
for _, short, a, b in ERAS[1:]:
    ax.axvline(a, color=GREY, lw=0.6, zorder=0)
ymax = yr[TRACKS].to_numpy().max()
for i, (_, short, a, b) in enumerate(ERAS):
    b2 = min(b, max_year + 1)
    ax.text((a + b2) / 2, ymax * 1.06, "F1234567"[i], ha="center", va="center", fontsize=7.5, color=DARK,
            weight="bold")
ax.set_xlim(1950, max_year + 0.5)
ax.set_ylim(0, ymax * 1.12)
ax.set_xlabel("Publication year")
ax.set_ylabel("Number of studies")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.55))
draw_era_key(fig, inc["era"].value_counts())
save_fig(fig, "fig_trend")
plt.close(fig)

# ---------------------------------------------------------------- geography
fa = inc["first_author_country_name"].str.strip()
has_fa = fa != ""
n_fa = int(has_fa.sum())
top = fa[has_fa].value_counts()
full = inc["all_countries_names"].str.split(";").explode().str.strip()
full = full[full != ""]
# full counting: a country counts once per study in which any author is affiliated to it
full_ct = inc.assign(c=inc["all_countries_names"].str.split(";")).explode("c")
full_ct["c"] = full_ct["c"].str.strip()
full_ct = full_ct[full_ct["c"] != ""].drop_duplicates(["key", "c"])["c"].value_counts()
n_any = int((inc["all_countries_names"].str.strip() != "").sum())
record("4", "distinct first-author countries", int(top.size), SRC)
record("4", "distinct countries, any author", int(full_ct.size), SRC)
record("4", "studies with first-author country", n_fa, SRC)
record("4", "studies with any author country", n_any, SRC)

t10 = top.head(10)
tc = pd.DataFrame({"Country": t10.index, "First author, n": t10.values,
                   "% of studies with country": [pct(v, n_fa) for v in t10.values],
                   "Any author, n": [int(full_ct.get(c, 0)) for c in t10.index],
                   "% (any author)": [pct(full_ct.get(c, 0), n_any) for c in t10.index]})
tc.insert(0, "Rank", range(1, 11))
tc.to_csv(out("tab_countries.csv"), index=False)
top.rename_axis("country").rename("first_author_n").to_csv(out("countries_first_author_all.csv"))
full_ct.rename_axis("country").rename("any_author_n").to_csv(out("countries_any_author_all.csv"))
tcl = tc.copy()
tcl.columns = ["Rank", "Country", "$n$ (first author)", "\\% (first author)", "$n$ (any author)",
               "\\% (any author)"]
tcl["Country"] = tcl["Country"].map(tex_escape)
write("tab_countries.tex", booktabs(
    tcl, "The ten most frequent countries of author affiliation", "tab:countries", "rlrrrr", escape=False,
    notes=f"First-author counting assigns each study to the country of its first author's affiliation "
          f"({fmt_int(n_fa)} of {fmt_int(N)} studies have one). Full counting credits every country among the "
          f"authors' affiliations once per study ({fmt_int(n_any)} studies have at least one). Countries come "
          f"from OpenAlex institution records. Percentages use the studies with a known country as denominator."))

ce = []
for e in ERA_ORDER:
    s = inc[(inc["era"] == e) & has_fa]
    vc = s["first_author_country_name"].value_counts()
    row = {"era": ERA_FULL[e], "years": ERA_YEARS[e], "studies_with_country": len(s)}
    for k in range(3):
        row[f"rank{k + 1}"] = f"{vc.index[k]} ({vc.iloc[k]}, {pct(vc.iloc[k], len(s), 0)}%)" if len(vc) > k else ""
    ce.append(row)
ced = pd.DataFrame(ce)
ced.to_csv(out("countries_by_era.csv"), index=False)
cel = ced.copy()
cel.columns = ["Era", "Years", "$n$ with country", "First", "Second", "Third"]
cel = cel.map(lambda v: tex_escape(v).replace("–", "--") if isinstance(v, str) else v)
write("tab_countries_era.tex", booktabs(
    cel, "Leading first-author countries in each era", "tab:countries_era", "p{3.4cm}lrp{2.8cm}p{2.8cm}p{2.8cm}",
    wide=True, escape=False, size="footnotesize",
    notes="Cells give the country, the number of studies and the share of the era's studies with a known "
          "first-author country."))

# ---------------------------------------------------------------- sector (from the LLM pass, when available)
pc_path = out("purpose_coding_results.csv")
pc = pd.read_csv(pc_path, dtype=str, keep_default_na=False) if pc_path.exists() else None
SECTORS = ["K-12", "Higher education", "Vocational", "Workplace or lifelong", "Not specified"]
if pc is not None and "sector" in pc:
    ok = pc[pc["status"] == "ok"]
    sec = pd.crosstab(ok["sector"], ok["era"]).reindex(index=SECTORS, columns=ERA_ORDER).fillna(0).astype(int)
    sec["All eras"] = sec.sum(axis=1)
    sec.to_csv(out("sector_by_era.csv"))
    secp = (100 * sec / sec.sum()).round(1)
    secp.to_csv(out("sector_by_era_pct.csv"))
    sector_note = f"coded for {len(ok)} studies"
else:
    pd.DataFrame({"status": ["[TODO: sector is produced by purpose_coding.py; run it, then re-run this script]"]}) \
        .to_csv(out("sector_by_era.csv"), index=False)
    sector_note = "[TODO]"

# ---------------------------------------------------------------- application targets by era
TGT = ["Personalised & Individual Learning", "Assessment & Feedback", "Teaching & Instructor Support",
       "Collaborative & Peer Learning", "Institutional & Administrative Management", "Curriculum & Content Design",
       "Special & Inclusive Education", "General / Unspecified"]
te = pd.crosstab(inc["target"], inc["era"]).reindex(index=TGT, columns=ERA_ORDER).fillna(0).astype(int)
tep = 100 * te / te.sum()
# source data with the full era names, as in the cluster files
te.rename(columns=ERA_FULL).to_csv(out("fig_targets_era_counts.csv"))
tep.round(1).rename(columns=ERA_FULL).to_csv(out("fig_targets_era_share.csv"))
# 4 x 2 panels so every target name fits on one line at full page width
fig, axes = plt.subplots(4, 2, figsize=(PAGE_W, 5.6), sharey=True)
xs = np.arange(len(ERA_ORDER))
for ax, t in zip(axes.ravel(), TGT):
    ax.bar(xs, tep.loc[t], color=PALETTE[0] if t != "General / Unspecified" else "#9A9A9A", width=0.72)
    ax.set_title(t, fontsize=7.5, loc="left")
    ax.set_xticks(xs, ["F1234567"[i] for i in xs])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#E5E5E5", lw=0.5)
    ax.set_axisbelow(True)
fig.tight_layout(rect=(0.03, 0, 1, 1), h_pad=1.2, w_pad=2.0)
fig.supylabel("Share of era's studies (%)", fontsize=8, x=0.005)
draw_era_key(fig, te.sum())
save_fig(fig, "fig_targets_era")
plt.close(fig)

# ---------------------------------------------------------------- citations
med_track = inc.groupby("category")["cites"].median().reindex(TRACKS)
med_era = inc.groupby("era")["cites"].median().reindex(ERA_ORDER)
cit = pd.concat([
    pd.DataFrame({"group": "track", "level": med_track.index, "n": inc["category"].value_counts().reindex(TRACKS).values,
                  "median_citations": med_track.values}),
    pd.DataFrame({"group": "era", "level": [ERA_FULL[e] for e in ERA_ORDER],
                  "n": inc["era"].value_counts().reindex(ERA_ORDER).values, "median_citations": med_era.values})])
cit.to_csv(out("citations_median.csv"), index=False)
for _, r in cit.iterrows():
    record("4", f"median citations {r['group']} {r['level']}", r["median_citations"], SRC + " cited_by_count")
top10 = inc.sort_values("cites", ascending=False).head(10)
tt = pd.DataFrame({"Rank": range(1, 11), "Study": [
    f"{(a.split() or ['?'])[-1]} ({int(y)}). {t}" for a, y, t in zip(top10["first_author"], top10["year_i"], top10["title"])],
    "Track": top10["category"].values, "Citations": top10["cites"].map(lambda v: f"{v:,}").values})
tt.to_csv(out("tab_top_cited.csv"), index=False)
top10[["openalex_id", "doi", "title", "year", "first_author", "category", "cites"]].to_csv(
    out("tab_top_cited_full.csv"), index=False)
ttl = tt.copy()
ttl["Study"] = ttl["Study"].map(tex_escape)
write("tab_top_cited.tex", booktabs(
    ttl, "The ten most-cited studies in the included corpus", "tab:top_cited", "rp{10.5cm}lr", wide=True,
    escape=False, size="footnotesize",
    notes="Citation counts are OpenAlex citation counts at retrieval (July 2026)."))

# ---------------------------------------------------------------- milestone timeline (three lanes x seven eras)
ms = pd.read_csv(DATA / "milestones_65.csv")
ms["era"] = ms["year"].map(era_of)
LANES = [("Advancement in Computing & the Internet", "Computing & Internet"),
         ("Integration of AI into Education", "AI in Education"), ("Impact of AI on Education", "Education Theory & Pedagogy")]
ms.to_csv(out("fig_milestones.csv"), index=False)
# rows = eras (top to bottom in time), columns = the three lanes; each era row is as tall as its fullest lane
heights = [max(1, ms[ms["era"] == e].groupby("lane").size().max() if (ms["era"] == e).any() else 1) for e in ERA_ORDER]
HEAD, GAP = 1.15, 0.45  # era header row and space after each era, in row units
total = sum(HEAD + h + GAP for h in heights)
fig, ax = plt.subplots(figsize=(PAGE_W, 0.35 + 0.15 * total))
y = total
for i, (e, h) in enumerate(zip(ERA_ORDER, heights)):
    etop, bot = y, y - (HEAD + h + GAP)
    if i % 2 == 0:
        ax.axhspan(bot, etop, color="#F2F2F2", zorder=0, lw=0)
    # one-line era header: number, full name, years
    ax.text(0.012, etop - 0.6, f"{i + 1}   {ERA_FULL[e]}  ({ERA_YEARS[e]})", ha="left", va="center", fontsize=7.5,
            weight="bold", color=DARK)
    for li, (lane, _) in enumerate(LANES):
        items = ms[(ms["lane"] == lane) & (ms["era"] == e)].sort_values("year")
        for k, (_, r) in enumerate(items.iterrows()):
            yy = etop - HEAD - 0.45 - k
            ax.plot(li + 0.035, yy, "o", ms=3.2, color=PALETTE[li], zorder=3)
            ax.text(li + 0.07, yy, f"{r['year']}  {r['milestone']}", va="center", fontsize=7, color=DARK)
    y = bot
for li, (_, lab) in enumerate(LANES):
    ax.plot(li + 0.035, total + 0.6, "o", ms=4, color=PALETTE[li])
    ax.text(li + 0.07, total + 0.6, lab, ha="left", va="center", fontsize=7.5, weight="bold", color=DARK)
ax.axhline(total + 0.05, color=DARK, lw=0.5)
ax.set_xlim(0, len(LANES))
ax.set_ylim(0, total + 1.2)
ax.set_xticks([]), ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
save_fig(fig, "fig_milestones")
plt.close(fig)
mct = pd.crosstab(ms["lane"], ms["era"]).reindex(columns=ERA_ORDER).fillna(0).astype(int)
mct.to_csv(out("fig_milestones_counts.csv"))

# ---------------------------------------------------------------- paragraph
lead = ced.iloc[-1]
para = (
    f"Fig.~\\ref{{fig:trend}} shows the number of included studies per year by track. Annual output first "
    f"reached 50 studies in {first50} and 100 in {first100}. {fmt_int(n_ge2022)} studies "
    f"({pct(n_ge2022, N)}\\%) were published in 2022 or later, and {fmt_int(n_gt2022)} ({pct(n_gt2022, N)}\\%) "
    f"after 2022. The most recent year in the corpus is {max_year} ({int(yr.loc[max_year, 'Total'])} studies, "
    f"against {int(yr.loc[max_year - 1, 'Total'])} in {max_year - 1}).\n\n"
    f"First authors were affiliated with {top.size} countries ({fmt_int(n_fa)} studies with a known "
    f"first-author country); counting every author, {full_ct.size} countries appear "
    f"(Table~\\ref{{tab:countries}}). The {tex_escape(t10.index[0])} ({t10.iloc[0]}, {pct(t10.iloc[0], n_fa)}\\%) "
    f"and {tex_escape(t10.index[1])} ({t10.iloc[1]}, {pct(t10.iloc[1], n_fa)}\\%) were the most frequent "
    f"first-author countries. Table~\\ref{{tab:countries_era}} lists the leading countries in each era.\n\n"
    f"Fig.~\\ref{{fig:targets_era}} shows the share of each era's studies by application target. "
    f"Fig.~\\ref{{fig:milestones}} places the 65 milestone studies on three lanes against the seven eras. "
    f"Median citation counts by track were {med_track.iloc[0]:.0f} (AI in Education), {med_track.iloc[1]:.0f} "
    f"(Education) and {med_track.iloc[2]:.0f} (Technology in Education); Table~\\ref{{tab:top_cited}} lists "
    f"the ten most-cited studies.\n")
write("para_descriptives.tex", para)
flush_numbers("descriptives.py")
print(yr.tail(8).to_string())
print(tc.to_string())
print(ced.to_string())
print(tep.round(1).to_string())
print(cit.to_string())
print(tt.to_string())
print(mct.to_string())

"""Section 1: topic-model parameters, cluster quality, robustness, profiles and figures.

Reference solution = the labels stored in semantic_map_data.json (`topic`), i.e. Table III of the paper:
11 topic labels + Unclustered (HDBSCAN clusters 1, 2, 8 merged into "Foundational AI/ML").
Raw HDBSCAN ids are recovered by re-running HDBSCAN(45, 8) on the stored 2-D UMAP coordinates.
"""
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import out
from common import (draw_era_key, CLUSTER_FULL, ERA_FULL, ERA_TICK, ERA_TICK3, ERA_YEARS, MID_W, CLUSTER_ORDER, COL_W, DARK, ERA_ORDER, ERAS, GREY, PAGE_W, PALETTE, REV, SCR, SEED,
                    TRACK_SHORT, TRACKS, booktabs, fmt_int, flush_numbers, load_included, pct, record,
                    save_fig, setup_mpl, tex_escape, write)

SRC_MAP = "semantic_map_data.json (x, y, topic); cluster_topics.py; build_semantic_map.py"
MAIN = ["LA/EDM", "GenAI in HE", "CAI & Outcomes", "ITS", "Chatbots"]

inc = load_included()
X = inc[["x", "y"]].to_numpy()
ref = inc["cluster"].to_numpy()
N = len(inc)

# ---------------------------------------------------------------- parameters (read from code)
params = [
    ("Embedding", "Model", "all-MiniLM-L6-v2 (sentence-transformers), L2-normalised"),
    ("Embedding", "Input text", "title + first 600 characters of abstract"),
    ("UMAP", "n_neighbors", "15"),
    ("UMAP", "n_components", "2 (library default)"),
    ("UMAP", "min_dist", "0.1"),
    ("UMAP", "metric", "cosine"),
    ("UMAP", "random_state", "42"),
    ("HDBSCAN", "Implementation", "scikit-learn HDBSCAN, fitted on the 2-D UMAP coordinates"),
    ("HDBSCAN", "min_cluster_size", "45"),
    ("HDBSCAN", "min_samples", "8"),
    ("HDBSCAN", "metric", "euclidean (default)"),
    ("HDBSCAN", "cluster_selection_method", "eom (default)"),
    ("Topic terms", "Weighting", "mean TF-IDF of member documents per cluster"),
    ("Topic terms", "Vectoriser", "TfidfVectorizer: English stop words, 1-2-grams, min_df = 3, max_features = 6,000"),
    ("Topic terms", "Fitted on", "title + full abstract of all clustered and noise documents"),
    ("Labelling", "Merge", "HDBSCAN clusters 1, 2 and 8 merged by hand into Foundational AI/ML"),
    ("Labelling", "Names", "Candidate names suggested by GPT-4o (OpenAI) from each cluster's top terms and most-cited studies; checked and finalised by the authors"),
]
pt = pd.DataFrame(params, columns=["Stage", "Parameter", "Value"])
pt.to_csv(out("tab_topic_params.csv"), index=False)
write("tab_topic_params.tex", booktabs(
    pt, "Topic-modelling parameters", "tab:topic_params", "llp{4.6cm}",
    notes="Values read from build\\_semantic\\_map.py and cluster\\_topics.py. Parameters not set in code take "
          "the library default (umap-learn 0.5.12; scikit-learn 1.9.0)."))

# ---------------------------------------------------------------- recover raw HDBSCAN solution
hd = HDBSCAN(min_cluster_size=45, min_samples=8, copy=True).fit(X)
raw = hd.labels_
prob = hd.probabilities_
agree = pd.crosstab(raw, ref)
n_raw = len(set(raw)) - (1 if -1 in raw else 0)
mismatch = int(sum(1 for r, t in zip(raw, ref) if (r == -1) != (t == "Unclustered")))
record("1", "raw HDBSCAN clusters (rerun on stored coords)", n_raw, "topics.py rerun HDBSCAN(45,8)")
record("1", "records whose noise status differs between rerun and stored labels", mismatch, "topics.py")

# ---------------------------------------------------------------- DBCV (Moulavi et al., 2014)
def dbcv(Xa, lab):
    d = Xa.shape[1]
    cl = [c for c in np.unique(lab) if c != -1]
    info = {}
    for c in cl:
        P = Xa[lab == c]
        n = len(P)
        D = cdist(P, P)
        Dz = np.where(D > 0, D, np.nan)
        apcd = (np.nansum((1.0 / Dz) ** d, axis=1) / (n - 1)) ** (-1.0 / d)
        MR = np.maximum(np.maximum(apcd[:, None], apcd[None, :]), D)
        np.fill_diagonal(MR, 0)
        mst = minimum_spanning_tree(np.where(MR > 0, MR, 1e-12)).tocoo()
        deg = np.bincount(np.r_[mst.row, mst.col], minlength=n)
        internal = deg > 1
        if internal.sum() < 2:
            internal = np.ones(n, bool)
        mask = internal[mst.row] & internal[mst.col]
        dsc = mst.data[mask].max() if mask.any() else mst.data.max()
        info[c] = (P[internal], apcd[internal], dsc, n)
    total = 0.0
    for c in cl:
        Pi, ai, dsc, n = info[c]
        dspc = np.inf
        for o in cl:
            if o == c:
                continue
            Pj, aj, _, _ = info[o]
            mr = np.maximum(np.maximum(ai[:, None], aj[None, :]), cdist(Pi, Pj))
            dspc = min(dspc, mr.min())
        v = (dspc - dsc) / max(dspc, dsc)
        total += n / len(lab) * v
    return total


ref_codes = pd.Series(ref).map({c: i for i, c in enumerate(CLUSTER_ORDER)}).to_numpy()
ref_codes = np.where(ref == "Unclustered", -1, ref_codes)
mask = ref != "Unclustered"
q = {
    "clusters_raw": n_raw,
    "clusters_labelled": len(set(ref[mask])),
    "noise_n": int((~mask).sum()),
    "noise_pct": float(100 * (~mask).mean()),
    "silhouette_labelled": float(silhouette_score(X[mask], ref[mask])),
    "silhouette_raw": float(silhouette_score(X[raw != -1], raw[raw != -1])),
    "dbcv_raw": float(dbcv(X, raw)),
    "dbcv_labelled": float(dbcv(X, ref_codes)),
}

# ---------------------------------------------------------------- coherence and diversity
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

texts = (inc["title"] + " " + inc["abstract"]).tolist()
uni = TfidfVectorizer(max_features=6000, stop_words="english", ngram_range=(1, 1), min_df=3)
uni.fit(texts)
analyzer = uni.build_analyzer()
vocab_u = set(uni.get_feature_names_out())
toks = [[t for t in analyzer(s) if t in vocab_u] for s in texts]
vu = uni.get_feature_names_out()


def top_terms(vec, vocab, k, groups):
    out = {}
    for g in groups:
        idx = np.where(ref == g)[0]
        s = np.asarray(vec.transform([texts[i] for i in idx]).mean(axis=0)).ravel()
        out[g] = [vocab[i] for i in s.argsort()[::-1][:k]]
    return out


labelled = [c for c in CLUSTER_ORDER if c != "Unclustered"]
top10u = top_terms(uni, vu, 10, labelled)
top25u = top_terms(uni, vu, 25, labelled)
dct = Dictionary(toks)
cv = CoherenceModel(topics=list(top10u.values()), texts=toks, dictionary=dct, coherence="c_v", processes=1)
npmi = CoherenceModel(topics=list(top10u.values()), texts=toks, dictionary=dct, coherence="c_npmi", processes=1)
cv_per = cv.get_coherence_per_topic()
npmi_per = npmi.get_coherence_per_topic()
q["coherence_cv"] = float(np.mean(cv_per))
q["coherence_npmi"] = float(np.mean(npmi_per))
allw = [w for ws in top25u.values() for w in ws]
q["topic_diversity_top25"] = len(set(allw)) / len(allw)
for k, v in q.items():
    record("1", k, round(v, 4) if isinstance(v, float) else v, SRC_MAP + "; topics.py")

# per-cluster quality
rows = []
for c in labelled:
    idx = ref == c
    rows.append({"cluster": c, "n": int(idx.sum()),
                 "mean_membership_prob": round(float(prob[idx].mean()), 3),
                 "c_v": round(cv_per[labelled.index(c)], 3),
                 "npmi": round(npmi_per[labelled.index(c)], 3)})
qc = pd.DataFrame(rows)
qc.to_csv(out("cluster_quality_per_cluster.csv"), index=False)
pd.DataFrame([q]).T.rename(columns={0: "value"}).to_csv(out("cluster_quality_overall.csv"))

# ---------------------------------------------------------------- terms: original method + c-TF-IDF
orig = TfidfVectorizer(max_features=6000, stop_words="english", ngram_range=(1, 2), min_df=3)
orig.fit(texts)
vo = orig.get_feature_names_out()
top8_orig = top_terms(orig, vo, 8, labelled)

cvz = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=6000)
C = cvz.fit_transform(texts)
vc = cvz.get_feature_names_out()
classes = labelled
M = np.vstack([np.asarray(C[np.where(ref == g)[0]].sum(axis=0)).ravel() for g in classes]).astype(float)
tf = M / M.sum(axis=1, keepdims=True)
A = M.sum() / len(classes)
idf = np.log(1 + A / M.sum(axis=0).clip(min=1))
ctfidf = tf * idf
top8_ctf = {g: [vc[i] for i in ctfidf[k].argsort()[::-1][:8]] for k, g in enumerate(classes)}

# ---------------------------------------------------------------- cluster profile
def cite_label(r):
    au = (r["first_author"] or "").split()
    sur = au[-1] if au else "?"
    return f"{sur} ({int(r['year_i'])}; {r['cites']:,})"


prof = []
for c in CLUSTER_ORDER:
    sub = inc[inc["cluster"] == c]
    tr = sub["category"].value_counts()
    top2 = sub.sort_values("cites", ascending=False).head(2)
    prof.append({
        "Cluster": CLUSTER_FULL[c], "n": len(sub),
        "Top terms (mean TF-IDF)": ", ".join(top8_orig.get(c, [])) if c != "Unclustered" else "--",
        "Top terms (c-TF-IDF)": ", ".join(top8_ctf.get(c, [])) if c != "Unclustered" else "--",
        "Median year": int(sub["year_i"].median()),
        "Year range": f"{int(sub['year_i'].min())}--{int(sub['year_i'].max())}",
        "% AIEd": pct(tr.get(TRACKS[0], 0), len(sub), 0),
        "% Edu": pct(tr.get(TRACKS[1], 0), len(sub), 0),
        "% Tech": pct(tr.get(TRACKS[2], 0), len(sub), 0),
        "Most cited (year; citations)": "; ".join(cite_label(r) for _, r in top2.iterrows()),
        "most_cited_titles": " || ".join(top2["title"].tolist()),
        "most_cited_ids": " || ".join(top2["openalex_id"].tolist()),
    })
pf = pd.DataFrame(prof)
pf.to_csv(out("tab_cluster_profile.csv"), index=False)
tex_cols = ["Cluster", "n", "Top terms (mean TF-IDF)", "Median year", "Year range", "% AIEd", "% Edu", "% Tech",
            "Most cited (year; citations)"]
tdf = pf[tex_cols].copy()
tdf = tdf.map(lambda v: tex_escape(v).replace(r"\-\-", "--"))
tdf["Year range"] = pf["Year range"]
tdf.columns = ["Topic cluster", "$n$", "Eight highest-weighted terms", "Median year", "Year range",
               "\\makecell{\\% AI in\\\\Education}", "\\makecell{\\%\\\\Education}",
               "\\makecell{\\% Technology\\\\in Education}", "Two most-cited studies (first author, year; citations)"]
write("tab_cluster_profile.tex", booktabs(
    tdf, "Profile of the topic clusters", "tab:cluster_profile",
    "p{3.0cm}rp{4.4cm}ccrrrp{3.4cm}", wide=True, escape=False, size="scriptsize",
    notes="Terms are ranked by the mean TF-IDF weight of member documents, the weighting used to label the "
          "clusters; class-based TF-IDF (c-TF-IDF) terms are given in the supplementary file "
          "tab\\_cluster\\_profile.csv. Track shares are row percentages. Citation counts are OpenAlex "
          "citation counts at retrieval. Requires \\texttt{\\textbackslash usepackage\\{makecell\\}}."))

# ---------------------------------------------------------------- robustness: HDBSCAN grid on stored coords
def best_match(lab_new, target):
    tgt = ref == target
    best = 0.0
    for c in set(lab_new) - {-1}:
        s = lab_new == c
        j = (tgt & s).sum() / (tgt | s).sum()
        best = max(best, j)
    return best


def summarise(lab_new, setting):
    nc = len(set(lab_new)) - (1 if -1 in lab_new else 0)
    both = (lab_new != -1) & mask
    row = {"setting": setting, "clusters": nc, "noise_pct": round(100 * (lab_new == -1).mean(), 1),
           "ARI_all": round(adjusted_rand_score(ref_codes, lab_new), 3),
           "ARI_clustered": round(adjusted_rand_score(ref_codes[both], lab_new[both]), 3)}
    for t in MAIN:
        row[f"J_{t}"] = round(best_match(lab_new, t), 2)
    row["main_recovered"] = sum(row[f"J_{t}"] >= 0.5 for t in MAIN)
    return row


rob = []
for mcs in (30, 45, 60):
    for ms in (4, 8, 16):
        lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True).fit_predict(X)
        rob.append(summarise(lab, f"grid mcs={mcs}, ms={ms}"))

# ---------------------------------------------------------------- robustness: UMAP seeds (recomputed embeddings)
emb_path = out("embeddings_minilm.npy")
if emb_path.exists():
    E = np.load(emb_path)
else:
    from sentence_transformers import SentenceTransformer
    t_in = [((t or "").strip() + ". " + (a or "").strip()[:600]).strip(". ")
            for t, a in zip(inc["title"], inc["abstract"])]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    E = model.encode(t_in, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    np.save(emb_path, E)

import umap

seed_coords = {}
for s in (42, 43, 44, 45, 46):
    cp = out(f"umap_seed{s}.npy")
    if cp.exists():
        Y = np.load(cp)
    else:
        Y = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=s).fit_transform(E)
        np.save(cp, Y)
    seed_coords[s] = Y
    lab = HDBSCAN(min_cluster_size=45, min_samples=8, copy=True).fit_predict(Y)
    rob.append(summarise(lab, f"UMAP seed {s} (re-embedded)"))

# does the seed-42 recomputation reproduce the stored map? (Procrustes disparity, 0 = identical)
from scipy.spatial import procrustes
_, _, disp42 = procrustes(X, seed_coords[42])
record("1", "Procrustes disparity stored map vs recomputed UMAP seed 42", round(disp42, 4), "topics.py")

rb = pd.DataFrame(rob)
rb.to_csv(out("tab_cluster_robustness.csv"), index=False)
tb = rb.copy()
tb["setting"] = tb["setting"].str.replace("grid mcs=", "HDBSCAN: minimum cluster size ", regex=False) \
    .str.replace(", ms=", ", minimum samples ", regex=False) \
    .str.replace(" (re-embedded)", "", regex=False)
tb["Recovered"] = tb["main_recovered"].astype(str) + " of 5"
tb["noise_pct"] = tb["noise_pct"].map(lambda v: f"{v:.1f}")
for c in ["ARI_all", "ARI_clustered"] + [f"J_{t}" for t in MAIN]:
    tb[c] = tb[c].map(lambda v: f"{v:.2f}")
tb = tb[["setting", "clusters", "noise_pct", "ARI_all", "ARI_clustered"] + [f"J_{t}" for t in MAIN] + ["Recovered"]]
tb.columns = (["Setting", "Clusters", "Noise (\\%)", "ARI (all records)", "ARI (clustered records)"] +
              [f"\\makecell{{{CLUSTER_FULL[t].replace(' & ', ' \\& \\\\ ', 1)}}}" for t in MAIN] +
              ["Clusters recovered"])
tb["Setting"] = tb["Setting"].map(tex_escape)
write("tab_cluster_robustness.tex", booktabs(
    tb, "Robustness of the topic-cluster solution to HDBSCAN parameters and UMAP random seed",
    "tab:cluster_robustness", "p{4.2cm}rrrrrrrrrr", wide=True, escape=False, size="scriptsize",
    notes="Clusters: number of clusters excluding noise. ARI: adjusted Rand index against the reported "
          "solution in Table III (noise treated as one label); the clustered-records ARI uses only records "
          "assigned to a cluster in both solutions. The five cluster columns give the highest Jaccard overlap "
          "between the reported cluster and any cluster in the re-run; a cluster counts as recovered at "
          "Jaccard $\\geq 0.5$. HDBSCAN rows re-run clustering on the stored two-dimensional UMAP coordinates. "
          "UMAP seed rows re-embed the corpus with all-MiniLM-L6-v2, re-run UMAP with the stated random seed "
          "and apply HDBSCAN with minimum cluster size 45 and minimum samples 8. Requires "
          "\\texttt{\\textbackslash usepackage\\{makecell\\}}."))

# ---------------------------------------------------------------- clusters x era (heatmap)
setup_mpl()
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ce = pd.crosstab(inc["cluster"], inc["era"]).reindex(index=CLUSTER_ORDER, columns=ERA_ORDER).fillna(0).astype(int)
ce_share = 100 * ce / ce.sum(axis=0)
ce.rename(index=CLUSTER_FULL, columns=ERA_FULL).to_csv(out("fig_cluster_era_counts.csv"))
ce_share.round(1).rename(index=CLUSTER_FULL, columns=ERA_FULL).to_csv(out("fig_cluster_era_share.csv"))
blues = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#0072B2"])
fig, ax = plt.subplots(figsize=(PAGE_W, 3.6))
vmax = ce_share.to_numpy().max()
ax.imshow(ce_share.to_numpy(), cmap=blues, vmin=0, vmax=vmax, aspect="auto")
for i in range(ce_share.shape[0]):
    for j in range(ce_share.shape[1]):
        v = ce_share.iat[i, j]
        if ce.iat[i, j]:
            ax.text(j, i, f"{v:.0f}" if v >= 0.5 else "<1", ha="center", va="center", fontsize=7,
                    color="white" if v > vmax * 0.55 else DARK)
# era numbers as column headers, names in the aligned key below; every label stays on one line
ax.set_xticks(range(len(ERA_ORDER)), ["F1234567"[i] for i in range(len(ERA_ORDER))], fontweight="bold")
ax.set_yticks(range(len(CLUSTER_ORDER)), [CLUSTER_FULL[c] for c in CLUSTER_ORDER])
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Era", fontweight="bold", labelpad=4)
fig.tight_layout()
ax.text(0, -0.02, "Cell values: percentage of the era's studies in each topic cluster (each column sums to 100).",
        transform=ax.transAxes, ha="left", va="top", fontsize=7, color=DARK)
draw_era_key(fig, ce.sum(), gap=0.30)
save_fig(fig, "fig_cluster_era")
plt.close(fig)

# ---------------------------------------------------------------- clusters x track (stacked bar)
ct = pd.crosstab(inc["cluster"], inc["category"]).reindex(index=CLUSTER_ORDER, columns=TRACKS).fillna(0).astype(int)
ct.rename(index=CLUSTER_FULL).to_csv(out("fig_cluster_track_counts.csv"))
ctp = 100 * ct.div(ct.sum(axis=1), axis=0)
ctp.round(1).rename(index=CLUSTER_FULL).to_csv(out("fig_cluster_track_share.csv"))
fig, ax = plt.subplots(figsize=(PAGE_W, 3.6))
left = np.zeros(len(ctp))
yy = np.arange(len(ctp))[::-1]
for k, t in enumerate(TRACKS):
    ax.barh(yy, ctp[t], left=left, color=PALETTE[k], height=0.7, edgecolor="white", linewidth=1, label=t)
    left += ctp[t].to_numpy()
ax.set_yticks(yy, [f"{CLUSTER_FULL[c]} (n = {ct.loc[c].sum():,})" for c in ctp.index])
ax.set_xlim(0, 100)
ax.set_xlabel("Share of the cluster's studies (%)")
ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))
ax.tick_params(axis="y", length=0)
save_fig(fig, "fig_cluster_track")
plt.close(fig)

# ---------------------------------------------------------------- static semantic map
COLOURED = ["General Education", "LA/EDM", "GenAI in HE", "CAI & Outcomes", "ITS", "Chatbots"]
fig, ax = plt.subplots(figsize=(PAGE_W, 6.0))
size = 1.5 + 22 * np.log1p(inc["cites"]) / np.log1p(inc["cites"].max())
order = [("Unclustered", "#E3E3E3")] + [(c, "#9A9A9A") for c in CLUSTER_ORDER
                                          if c not in COLOURED and c != "Unclustered"]
order += [(c, PALETTE[i]) for i, c in enumerate(COLOURED)]
for c, col in order:
    s = inc["cluster"] == c
    ax.scatter(inc.loc[s, "x"], inc.loc[s, "y"], s=size[s], c=col, linewidths=0.2, edgecolors="white",
               alpha=0.85 if c != "Unclustered" else 0.7, rasterized=True,
               label=CLUSTER_FULL[c] if c in COLOURED else None)
WRAP = {"General Education": "General Education,\nInnovation & Pedagogy",
        "LA/EDM": "Learning Analytics &\nEducational Data Mining",
        "AIEd Reviews & Literacy": "AI in Education: Reviews,\nLiteracy & Foundations",
        "GenAI in HE": "Generative AI in\nHigher Education",
        "CAI & Outcomes": "Computer-Assisted Instruction\n& Learning Outcomes",
        "Chatbots": "Chatbots & Conversational\nAgents in Education",
        "LLMs in Health Ed": "LLMs & ChatGPT in\nMedical/Health Education",
        "AI in Health Ed": "AI in Medical &\nHealth Education",
        "Foundational AI/ML": "Foundational\nAI/ML Methods"}
for c in CLUSTER_ORDER:
    if c == "Unclustered":
        continue
    s = inc["cluster"] == c
    cx, cy = inc.loc[s, "x"].median(), inc.loc[s, "y"].median()
    # manual nudges (fractions of the axis range) where neighbouring labels would overlap
    dx, dy = {"Chatbots": (-0.07, -0.025), "LLMs in Health Ed": (0.06, -0.01)}.get(c, (0, 0))
    cx += dx * np.ptp(inc["x"])
    cy += dy * np.ptp(inc["y"])
    ax.text(cx, cy, WRAP.get(c, CLUSTER_FULL[c]), fontsize=7, ha="center", va="center", color=DARK,
            weight="bold", linespacing=1.0,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
ax.scatter([], [], s=12, c="#9A9A9A", label="Other topic clusters")
ax.scatter([], [], s=12, c="#E3E3E3", label="Unclustered / Miscellaneous")
# x and y axes with UMAP coordinates (left and bottom lines from the shared style); the values have no units
ax.set_xlabel("UMAP dimension 1"), ax.set_ylabel("UMAP dimension 2")
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), markerscale=1.5)
ax.text(1.0, -0.075, "Point area scales with log(citations + 1)", transform=ax.transAxes, ha="right", va="top",
        fontsize=7, color=DARK)
save_fig(fig, "fig_semantic_map")
plt.close(fig)
smap = inc[["openalex_id", "title", "year", "category", "cites", "x", "y", "cluster"]].copy()
smap["cluster"] = smap["cluster"].map(CLUSTER_FULL)
smap.to_csv(out("fig_semantic_map.csv"), index=False)

# ---------------------------------------------------------------- era check
ERA_WIN = {"CAI & Outcomes": ("CAI", 1965, 1975), "ITS": ("ITS", 1975, 1995),
           "LA/EDM": ("LA/EDM", 2010, 2015), "GenAI in HE": ("GenAI", 2022, 2100),
           "Chatbots": ("GenAI", 2022, 2100), "LLMs in Health Ed": ("GenAI", 2022, 2100)}
ec = []
for c, (era, a, b) in ERA_WIN.items():
    yv = inc.loc[inc["cluster"] == c, "year_i"]
    ec.append({"cluster": CLUSTER_FULL[c], "a_priori_era": ERA_FULL[era], "window": ERA_YEARS[era], "n": len(yv),
               "median": int(yv.median()), "q1": int(yv.quantile(.25)), "q3": int(yv.quantile(.75)),
               "min": int(yv.min()), "max": int(yv.max()),
               "pct_in_window": round(100 * ((yv >= a) & (yv < b)).mean(), 1),
               "pct_before": round(100 * (yv < a).mean(), 1), "pct_after": round(100 * (yv >= b).mean(), 1)})
ec.append({"cluster": "(no matching cluster)", "a_priori_era": ERA_FULL["Adaptive/Web"],
           "window": ERA_YEARS["Adaptive/Web"], "n": 0})
ecd = pd.DataFrame(ec)
ecd.to_csv(out("era_check.csv"), index=False)
for _, r in ecd.dropna(subset=["median"]).iterrows():
    record("1", f"era check {r['cluster']}: median / IQR / % in window",
           f"{int(r['median'])} / {int(r['q1'])}-{int(r['q3'])} / {r['pct_in_window']}", "era_check.csv")

# ---------------------------------------------------------------- paragraphs
grid = rb[rb["setting"].str.startswith("grid")]
seeds = rb[rb["setting"].str.startswith("UMAP")]
qq = q
main_names = ", ".join(tex_escape(CLUSTER_FULL[t]) for t in MAIN[:-1]) + " and " + tex_escape(CLUSTER_FULL[MAIN[-1]])
lab_names = {t: CLUSTER_FULL[t] for t in MAIN}
fragile = [tex_escape(CLUSTER_FULL[t]) for t in MAIN if (rb[f"J_{t}"] < 0.5).any()]
para = (
    f"HDBSCAN applied to the two-dimensional UMAP projection produced {qq['clusters_raw']} clusters, which were "
    f"reduced to {qq['clusters_labelled']} labelled topics by merging three clusters of general-purpose AI and "
    f"machine-learning methods (Table~\\ref{{tab:topic_params}}). {fmt_int(qq['noise_n'])} records "
    f"({qq['noise_pct']:.1f}\\%) were not assigned to any cluster. On the UMAP space, the silhouette score of "
    f"the labelled solution was {qq['silhouette_labelled']:.2f} (unclustered records excluded) and the "
    f"density-based clustering validation (DBCV) index was {qq['dbcv_labelled']:.2f} "
    f"({qq['dbcv_raw']:.2f} for the {qq['clusters_raw']} unmerged clusters). Mean HDBSCAN membership probability "
    f"ranged from {qc['mean_membership_prob'].min():.2f} to {qc['mean_membership_prob'].max():.2f} across "
    f"clusters. Mean topic coherence over the ten highest-weighted single words per cluster was "
    f"$C_V = {qq['coherence_cv']:.2f}$ (normalised pointwise mutual information {qq['coherence_npmi']:.2f}), "
    f"and topic diversity over the 25 highest-weighted words was {qq['topic_diversity_top25']:.2f}.\n\n"
    f"Across nine HDBSCAN settings (minimum cluster size 30, 45 or 60 crossed with minimum samples 4, 8 or 16), "
    f"the number of clusters ranged from {grid['clusters'].min()} to {grid['clusters'].max()}, the unclustered "
    f"share from {grid['noise_pct'].min():.1f}\\% to {grid['noise_pct'].max():.1f}\\%, and the adjusted Rand "
    f"index (ARI) against the reported solution from {grid['ARI_all'].min():.2f} to {grid['ARI_all'].max():.2f} "
    f"(Table~\\ref{{tab:cluster_robustness}}). The five era-defining clusters ({main_names}) were all recovered "
    f"(Jaccard overlap $\\geq 0.5$) in {int((grid['main_recovered'] == 5).sum())} of 9 settings. "
    f"Re-embedding the corpus and re-running UMAP with five random seeds gave "
    f"{seeds['clusters'].min()}--{seeds['clusters'].max()} clusters, "
    f"{seeds['noise_pct'].min():.1f}--{seeds['noise_pct'].max():.1f}\\% unclustered records and ARI "
    f"{seeds['ARI_all'].min():.2f}--{seeds['ARI_all'].max():.2f}; all five clusters were recovered with "
    f"{int((seeds['main_recovered'] == 5).sum())} of 5 seeds. "
    + (f"The clusters that fell below the recovery threshold in at least one run were {' and '.join(fragile)}. "
       if fragile else "") + "\n"
)
write("para_cluster_quality_robustness.tex", para)

era_lines = []
for _, r in ecd.dropna(subset=["median"]).iterrows():
    era_lines.append(f"{tex_escape(r['cluster'])} (median {int(r['median'])}, interquartile range "
                     f"{int(r['q1'])}--{int(r['q3'])}; {r['pct_in_window']:.0f}\\% inside the "
                     f"{tex_escape(r['a_priori_era'])} era, {r['window'].replace('–', '--')})")
para2 = ("Fig.~\\ref{fig:cluster_era} shows the share of each era's studies falling in each topic cluster, and "
         "Fig.~\\ref{fig:cluster_track} shows the track composition of each cluster. The publication years of "
         "the era-defining clusters were: " + "; ".join(era_lines) + ". No cluster corresponds to the "
         f"{ERA_FULL['Adaptive/Web']} era ({ERA_YEARS['Adaptive/Web'].replace('–', '--')}).\n")
write("para_cluster_era.tex", para2)

flush_numbers("topics.py")
print(json.dumps(q, indent=1))
print(qc.to_string())
print(rb.to_string())
print(ecd.to_string())
print("procrustes", disp42)


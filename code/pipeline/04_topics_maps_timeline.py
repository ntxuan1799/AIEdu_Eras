"""Stage 4: embeddings, UMAP, HDBSCAN topics, semantic map, citation network, timeline data.

One file, one function per step. Run a step by name:
  python 04_topics_maps_timeline.py <step> [arguments of that step]

Steps:
  cluster_topics               Topic discovery: cluster the existing 2D UMAP layout (already computed for
  assign_topic_labels          Apply human-readable topic labels to the HDBSCAN clusters (read from
  build_semantic_map           Build a 2D semantic map of high-quality (Q1/Q2) AI/Tech/Education research:
  build_citation_network       Build the node+edge data for a citation-network visualization: which papers
  check_citation_density       Feasibility check: fetch referenced_works for the high-quality (Q1/Q2,
  build_timeline_data          Count records per year and track (timeline_data.json).
  build_artifact               Build the interactive semantic map page from figures/semantic_map_template.html.
"""
import os
import sys


# ============================================================================================================
# STEP: cluster_topics   (was cluster_topics.py)
# ============================================================================================================
def step_cluster_topics():
    """
Topic discovery: cluster the existing 2D UMAP layout (already computed for
the semantic map) with HDBSCAN, then extract per-cluster c-TF-IDF-style
keywords + representative (most-cited) papers so the clusters can be read
and labeled with human-readable topic names.
"""
    import csv
    import json
    import sys
    from collections import Counter
    from pathlib import Path

    import numpy as np
    from sklearn.cluster import HDBSCAN
    from sklearn.feature_extraction.text import TfidfVectorizer

    sys.stdout.reconfigure(encoding="utf-8")

    HERE = (Path(__file__).resolve().parents[1] / "data")
    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"

    map_data = json.loads((HERE / "semantic_map_data.json").read_text(encoding="utf-8"))
    rows = {r["openalex_id"]: r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8", newline=""))}

    X = np.array([[d["x"], d["y"]] for d in map_data])
    clusterer = HDBSCAN(min_cluster_size=45, min_samples=8)
    labels = clusterer.fit_predict(X)

    for d, lab in zip(map_data, labels):
        d["cluster"] = int(lab)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"clusters found: {n_clusters}, noise points: {sum(1 for l in labels if l == -1)}/{len(labels)}")
    print(Counter(labels).most_common(30))

    # text per cluster for TF-IDF
    texts_by_cluster = {}
    for d in map_data:
        r = rows.get(d["id"])
        if not r:
            continue
        text = (r.get("title", "") + " " + r.get("abstract", ""))
        texts_by_cluster.setdefault(d["cluster"], []).append(text)

    all_texts = [t for lst in texts_by_cluster.values() for t in lst]
    vectorizer = TfidfVectorizer(max_features=6000, stop_words="english", ngram_range=(1, 2), min_df=3)
    vectorizer.fit(all_texts)
    vocab = vectorizer.get_feature_names_out()

    print("\n=== Cluster summaries ===")
    for cid in sorted(texts_by_cluster.keys()):
        if cid == -1:
            continue
        texts = texts_by_cluster[cid]
        tfidf = vectorizer.transform(texts)
        mean_scores = np.asarray(tfidf.mean(axis=0)).ravel()
        top_idx = mean_scores.argsort()[::-1][:12]
        top_terms = [vocab[i] for i in top_idx]

        members = [d for d in map_data if d["cluster"] == cid]
        top_papers = sorted(members, key=lambda d: -d["cited_by_count"])[:5]

        print(f"\n--- cluster {cid} (n={len(members)}) ---")
        print("  top terms:", ", ".join(top_terms))
        print("  representative papers:")
        for p in top_papers:
            print(f"    [{p['year']}] ({p['cited_by_count']} cites) {p['title'][:85]}")

    with open(HERE / "semantic_map_data_clustered.json", "w", encoding="utf-8") as f:
        json.dump(map_data, f, ensure_ascii=False)
    print(f"\nwritten cluster assignments to semantic_map_data_clustered.json")


# ============================================================================================================
# STEP: assign_topic_labels   (was assign_topic_labels.py)
# ============================================================================================================
def step_assign_topic_labels():
    """
Apply human-readable topic labels to the HDBSCAN clusters (read from
cluster_topics.py output: top TF-IDF terms + representative papers per
cluster). Candidate names were suggested by GPT-4o (OpenAI) from these terms and
papers, then checked against the studies and finalised by the authors; the
labels below are the final ones. Clusters 1, 2, 8 turned out to be mostly generic ML/control-theory
papers that leaked in via keyword overlap (e.g. "reinforcement learning" as
an ML term, not an education one) -- same noise pattern seen earlier in this
corpus, so they're merged into one honestly-labeled bucket rather than
invented as distinct education topics.
"""
    import json
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")

    CLUSTER_TOPIC = {
        0: "Intelligent Tutoring Systems",
        1: "Foundational AI/ML Methods (general-purpose, weak education link)",
        2: "Foundational AI/ML Methods (general-purpose, weak education link)",
        3: "Computer-Assisted Instruction & Learning Outcomes",
        4: "Learning Analytics & Educational Data Mining",
        5: "Language Learning & Teaching",
        6: "General Education, Innovation & Pedagogy",
        7: "AI in Medical & Health Education",
        8: "Foundational AI/ML Methods (general-purpose, weak education link)",
        9: "AI in Education: Reviews, Literacy & Foundations",
        10: "LLMs & ChatGPT in Medical/Health Education",
        11: "Generative AI in Higher Education",
        12: "Chatbots & Conversational Agents in Education",
        -1: "Unclustered / Miscellaneous",
    }

    data = json.loads((HERE / "semantic_map_data_clustered.json").read_text(encoding="utf-8"))
    topic_by_id = {}
    for d in data:
        topic = CLUSTER_TOPIC[d["cluster"]]
        d["topic"] = topic
        topic_by_id[d["id"]] = topic
        del d["cluster"]

    with open(HERE / "semantic_map_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    # join topic onto the citation network data (same papers, keyed by id)
    net = json.loads((HERE / "citation_network_data.json").read_text(encoding="utf-8"))
    missing = 0
    for n in net["nodes"]:
        t = topic_by_id.get(n["id"])
        if t is None:
            missing += 1
            t = "Unclustered / Miscellaneous"
        n["topic"] = t
    with open(HERE / "citation_network_data.json", "w", encoding="utf-8") as f:
        json.dump(net, f, ensure_ascii=False)

    from collections import Counter
    print("Final topic distribution (semantic map):")
    for t, n in Counter(d["topic"] for d in data).most_common():
        print(f"  {n:5d}  {t}")
    print(f"\ncitation network nodes missing a topic match: {missing}")


# ============================================================================================================
# STEP: build_semantic_map   (was build_semantic_map.py)
# ============================================================================================================
def step_build_semantic_map():
    """
Build a 2D semantic map of high-quality (Q1/Q2) AI/Tech/Education research:
  1. Filter to sjr_quartile in {Q1,Q2}, category != Off-topic
  2. Embed title+abstract with a sentence-transformer (all-MiniLM-L6-v2)
  3. Reduce to 2D with UMAP (cosine metric, tuned for a readable scatter)
  4. Write a compact JSON for the artifact to render (id, title, year,
     category, quartile, citations, venue, country, x, y)
"""
    import csv
    import json
    import sys
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    OUT_JSON = HERE / "semantic_map_data.json"


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        hq = [r for r in rows if r.get("sjr_quartile") in ("Q1", "Q2") and r.get("category") != "Off-topic"]
        print(f"embedding {len(hq)} rows...")

        texts = []
        for r in hq:
            t = (r.get("title") or "").strip()
            a = (r.get("abstract") or "").strip()[:600]  # cap length, title matters more for short map labels
            texts.append((t + ". " + a).strip(". "))

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        print("embeddings shape:", embeddings.shape)

        import umap
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
        coords = reducer.fit_transform(embeddings)
        print("UMAP done:", coords.shape)

        out = []
        for r, (x, y) in zip(hq, coords):
            out.append({
                "id": r.get("openalex_id", ""),
                "title": r.get("title", ""),
                "year": int(r["year"]) if (r.get("year") or "").strip().isdigit() else None,
                "category": r.get("category", ""),
                "quartile": r.get("sjr_quartile", ""),
                "cited_by_count": int(r["cited_by_count"]) if (r.get("cited_by_count") or "").strip().isdigit() else 0,
                "venue": r.get("venue", ""),
                "first_author": r.get("first_author", ""),
                "country": r.get("first_author_country_name", ""),
                "x": round(float(x), 4),
                "y": round(float(y), 4),
            })

        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print(f"written {len(out)} points to {OUT_JSON}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: build_citation_network   (was build_citation_network.py)
# ============================================================================================================
def step_build_citation_network():
    """
Build the node+edge data for a citation-network visualization: which papers
in this corpus cite which OTHER papers in this corpus (both ends must be in
our own Q1/Q2, non-off-topic set -- citations to outside works are dropped,
since we can't render a node we didn't scrape).

Reuses referenced_works_raw.json from the feasibility check (no re-fetch).
"""
    import csv
    import json
    from pathlib import Path

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")

    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
    hq = [r for r in rows if r.get("sjr_quartile") in ("Q1", "Q2") and r.get("category") != "Off-topic" and r.get("openalex_id")]
    corpus_ids = set(r["openalex_id"] for r in hq)

    ref_map = json.loads((HERE / "referenced_works_raw.json").read_text(encoding="utf-8"))

    edges = []
    for citing_id, refs in ref_map.items():
        if citing_id not in corpus_ids:
            continue
        for cited_id in refs:
            if cited_id in corpus_ids and cited_id != citing_id:
                edges.append([citing_id, cited_id])

    # in/out internal degree per paper (for node sizing)
    degree = {pid: 0 for pid in corpus_ids}
    for a, b in edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1

    nodes = []
    for r in hq:
        pid = r["openalex_id"]
        nodes.append({
            "id": pid,
            "title": r.get("title", ""),
            "year": int(r["year"]) if (r.get("year") or "").isdigit() else None,
            "category": r.get("category", ""),
            "quartile": r.get("sjr_quartile", ""),
            "cited_by_count": int(r["cited_by_count"]) if (r.get("cited_by_count") or "").isdigit() else 0,
            "venue": r.get("venue", ""),
            "first_author": r.get("first_author", ""),
            "degree": degree.get(pid, 0),
        })

    out = {"nodes": nodes, "edges": edges}
    with open(HERE / "citation_network_data.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"nodes: {len(nodes)}, edges: {len(edges)}")
    top = sorted(nodes, key=lambda n: -n["degree"])[:10]
    for n in top:
        print(f"  degree={n['degree']:3d}  [{n['year']}] {n['title'][:70]}")


# ============================================================================================================
# STEP: check_citation_density   (was check_citation_density.py)
# ============================================================================================================
def step_check_citation_density():
    """
Feasibility check: fetch referenced_works for the high-quality (Q1/Q2,
non-off-topic) subset and see how many citation links actually stay INSIDE
our own corpus (paper A cites paper B, both in our 3,268-row set) vs point
outside it (citing a paper we never scraped). This determines whether an
internal citation network is worth building.
"""
    import csv
    import json
    import sys
    import time
    from pathlib import Path

    import requests

    sys.stdout.reconfigure(encoding="utf-8")

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    MAILTO = os.environ.get("OPENALEX_MAILTO", "")
    BASE_URL = "https://api.openalex.org/works"
    BATCH_SIZE = 50

    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
    hq = [r for r in rows if r.get("sjr_quartile") in ("Q1", "Q2") and r.get("category") != "Off-topic" and r.get("openalex_id")]
    corpus_ids = set(r["openalex_id"] for r in hq)
    print(f"corpus size: {len(hq)}")

    ids = [r["openalex_id"] for r in hq]
    ref_map = {}
    for start in range(0, len(ids), BATCH_SIZE):
        batch = ids[start:start + BATCH_SIZE]
        filter_val = "openalex_id:" + "|".join(batch)
        try:
            resp = requests.get(BASE_URL, params={"filter": filter_val, "per-page": len(batch), "mailto": MAILTO}, timeout=40)
        except requests.RequestException as e:
            print("  [warn]", e)
            continue
        if resp.status_code != 200:
            print("  [warn] HTTP", resp.status_code)
            time.sleep(2)
            continue
        for w in resp.json().get("results", []):
            ref_map[w.get("id")] = w.get("referenced_works", []) or []
        if (start // BATCH_SIZE) % 10 == 0:
            print(f"  ...batch {start//BATCH_SIZE + 1}/{(len(ids)-1)//BATCH_SIZE + 1}")
        time.sleep(0.15)

    with open(HERE / "referenced_works_raw.json", "w", encoding="utf-8") as f:
        json.dump(ref_map, f)

    internal_edges = 0
    papers_with_internal_edge = 0
    total_refs = 0
    for pid, refs in ref_map.items():
        total_refs += len(refs)
        hits = sum(1 for r in refs if r in corpus_ids)
        internal_edges += hits
        if hits > 0:
            papers_with_internal_edge += 1

    print(f"\npapers with referenced_works fetched: {len(ref_map)}")
    print(f"total references across corpus: {total_refs}")
    print(f"internal edges (both ends in our corpus): {internal_edges}")
    print(f"papers with >=1 internal edge: {papers_with_internal_edge} ({papers_with_internal_edge/len(ref_map)*100:.1f}%)")
    print(f"avg internal edges per paper: {internal_edges/len(ref_map):.2f}")


# ============================================================================================================
# STEP: build_timeline_data   (was build_timeline_data.py)
# ============================================================================================================
def step_build_timeline_data():
    import csv
    import json
    from collections import defaultdict
    from pathlib import Path

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")

    CATS = ["Education", "Technology in Education", "AI in Education"]

    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
    by_year = defaultdict(lambda: {c: 0 for c in CATS})
    for r in rows:
        if r.get("category") not in CATS:
            continue
        try:
            y = int(r["year"])
        except (ValueError, TypeError):
            continue
        if y < 1950 or y > 2025:
            continue
        by_year[y][r["category"]] += 1

    years = list(range(1950, 2026))
    series = {c: [by_year[y][c] for y in years] for c in CATS}

    out = {"years": years, "series": series}
    with open(HERE / "timeline_data.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("years:", years[0], "-", years[-1])
    for c in CATS:
        print(c, "total:", sum(series[c]), "max/year:", max(series[c]))


# ============================================================================================================
# STEP: build_artifact   (was build_artifact.py)
# ============================================================================================================
def step_build_artifact():
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")
    template = (HERE.parent / "figures" / "semantic_map_template.html").read_text(encoding="utf-8")
    data = (HERE / "semantic_map_data.json").read_text(encoding="utf-8")
    timeline_data = (HERE / "timeline_data.json").read_text(encoding="utf-8")
    network_data = (HERE / "citation_network_data.json").read_text(encoding="utf-8")

    # JSON is safe to drop into a <script type="application/json"> as-is, except
    # a literal "</script" substring would prematurely close the tag.
    data_safe = data.replace("</script", "<\\/script")
    timeline_safe = timeline_data.replace("</script", "<\\/script")
    network_safe = network_data.replace("</script", "<\\/script")

    out = (template
           .replace("__DATA_JSON__", data_safe)
           .replace("__TIMELINE_JSON__", timeline_safe)
           .replace("__NETWORK_JSON__", network_safe))
    out_path = HERE.parent / "figures" / "aied_semantic_map.html"
    out_path.write_text(out, encoding="utf-8")
    print("written", out_path, len(out), "bytes")


STEPS = {"cluster_topics": step_cluster_topics, "assign_topic_labels": step_assign_topic_labels, "build_semantic_map": step_build_semantic_map, "build_citation_network": step_build_citation_network, "check_citation_density": step_check_citation_density, "build_timeline_data": step_build_timeline_data, "build_artifact": step_build_artifact}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

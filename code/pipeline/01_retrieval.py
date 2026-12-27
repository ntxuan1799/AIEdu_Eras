"""Stage 1: OpenAlex retrieval (round 1, round 2, foundational works). Do NOT re-run: it re-queries OpenAlex and overwrites data/aied_papers.csv.

One file, one function per step. Run a step by name:
  python 01_retrieval.py <step> [arguments of that step]

Steps:
  scrape_aied                  Scrape AI-in-Education literature from OpenAlex (1950-2025) across several keyword queries.
  filter                       Exploratory first filter on OpenAlex concepts and title words (superseded by 03 classify_rule_based).
  concepts                     Diagnostic: count OpenAlex concepts in the output of filter.
  inspect_corpus               Diagnostic: print year and venue distributions of the retrieved records.
  scrape_foundational          Scrape the 1945-1964 conceptual-foundations period separately: these predate the term
  inspect_foundational         Diagnostic: list the foundational-period candidates by year.
  add_foundational             Append the 13 curated foundational works (1950-1964) to aied_papers.csv.
  fetch_foundational_refs      Fetch the reference lists of the foundational works for the citation network.
  backfill_foundational_ids    Backfill openalex_id for 7 confidently-matched foundational papers that were
  patch_turing_id              One-off fix: give Turing (1950) its OpenAlex ID in the derived map files.
  add_education_innovation     Extend aied_papers.csv with:
"""
import os
import sys


# ============================================================================================================
# STEP: scrape_aied   (was scrape_aied.py)
# ============================================================================================================
def step_scrape_aied():
    """
Scrape AI-in-Education literature from OpenAlex (1950-2025) across several keyword queries.
Output: aied_papers.csv in the same directory.
"""
    import requests
    import time
    import csv
    import json
    from pathlib import Path

    OUT_DIR = (Path(__file__).resolve().parents[1] / "data")
    OUT_CSV = OUT_DIR / "aied_papers.csv"
    OUT_JSON = OUT_DIR / "aied_papers.json"

    BASE_URL = "https://api.openalex.org/works"
    MAILTO = os.environ.get("OPENALEX_MAILTO", "")  # polite pool -> higher rate limits

    KEYWORDS = [
        "artificial intelligence in education",
        "AI in education",
        "machine learning in education",
        "intelligent tutoring system",
        "adaptive learning system",
        "educational data mining",
        "learning analytics",
        "generative AI education",
        "large language model education",
        "chatbot education learning",
        "innovation in education artificial intelligence",
        "deep learning education",
        "natural language processing education",
        "computer assisted instruction",
        "AI teaching",
    ]

    YEAR_FROM = 1950
    YEAR_TO = 2025  # the review's period; the original run used 2026, which added one record (excluded: unranked venue)
    PER_PAGE = 100          # OpenAlex max per page
    MAX_PAGES_PER_KEYWORD = 3   # cap ~300 results/keyword to keep total manageable
    SLEEP_SEC = 0.25

    def reconstruct_abstract(inv_index):
        if not inv_index:
            return ""
        positions = {}
        for word, idxs in inv_index.items():
            for i in idxs:
                positions[i] = word
        if not positions:
            return ""
        max_pos = max(positions.keys())
        return " ".join(positions.get(i, "") for i in range(max_pos + 1))

    def fetch_keyword(keyword):
        results = []
        cursor = "*"
        pages = 0
        while cursor and pages < MAX_PAGES_PER_KEYWORD:
            params = {
                "search": keyword,
                "filter": f"publication_year:{YEAR_FROM}-{YEAR_TO}",
                "per-page": PER_PAGE,
                "cursor": cursor,
                "mailto": MAILTO,
            }
            try:
                resp = requests.get(BASE_URL, params=params, timeout=30)
            except requests.RequestException as e:
                print(f"  [warn] request failed for '{keyword}': {e}")
                break
            if resp.status_code != 200:
                print(f"  [warn] HTTP {resp.status_code} for '{keyword}' (page {pages})")
                break
            data = resp.json()
            batch = data.get("results", [])
            if not batch:
                break
            results.extend(batch)
            cursor = data.get("meta", {}).get("next_cursor")
            pages += 1
            time.sleep(SLEEP_SEC)
        return results

    def main():
        seen_ids = set()
        combined = []

        for kw in KEYWORDS:
            print(f"Querying: {kw!r} ...")
            batch = fetch_keyword(kw)
            new_count = 0
            for work in batch:
                wid = work.get("id")
                if not wid or wid in seen_ids:
                    continue
                seen_ids.add(wid)
                new_count += 1

                authorships = work.get("authorships", []) or []
                first_author = ""
                all_authors = []
                for a in authorships:
                    name = (a.get("author") or {}).get("display_name", "")
                    if name:
                        all_authors.append(name)
                if all_authors:
                    first_author = all_authors[0]

                primary_loc = work.get("primary_location") or {}
                source = (primary_loc.get("source") or {}) if primary_loc else {}
                venue = source.get("display_name", "") if source else ""

                concepts = work.get("concepts", []) or []
                concept_names = [c.get("display_name", "") for c in concepts if c.get("score", 0) >= 0.3]

                combined.append({
                    "openalex_id": wid,
                    "doi": work.get("doi") or "",
                    "title": work.get("title") or work.get("display_name") or "",
                    "year": work.get("publication_year"),
                    "first_author": first_author,
                    "all_authors": "; ".join(all_authors),
                    "venue": venue,
                    "type": work.get("type", ""),
                    "cited_by_count": work.get("cited_by_count", 0),
                    "concepts": "; ".join(concept_names),
                    "matched_keyword": kw,
                    "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
                })
            print(f"  -> {len(batch)} results, {new_count} new (total so far: {len(combined)})")

        combined.sort(key=lambda r: (r["year"] or 0))

        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)

        fieldnames = ["openalex_id","doi","title","year","first_author","all_authors",
                      "venue","type","cited_by_count","concepts","matched_keyword","abstract"]
        with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined)

        print(f"\nDone. {len(combined)} unique papers written to:\n  {OUT_CSV}\n  {OUT_JSON}")

    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: filter   (was filter.py)
# ============================================================================================================
def step_filter():
    import json
    import re
    import sys
    import io
    from pathlib import Path

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    SRC = (Path(__file__).resolve().parents[1] / "data") / "aied_papers.json"
    OUT = (Path(__file__).resolve().parents[1] / "data") / "aied_papers_filtered.json"

    papers = json.loads(SRC.read_text(encoding="utf-8"))

    # OpenAlex concepts that reliably indicate the paper is about education/teaching/learning
    EDU_CONCEPTS = {
        "mathematics education", "pedagogy", "learning analytics", "medical education",
        "educational technology", "educational data mining", "higher education",
        "computer-assisted instruction", "curriculum", "intelligent tutoring system",
        "adaptive learning", "teaching method", "e-learning", "vocational education",
        "distance education", "science education", "special education", "moocs",
        "instructional design", "student engagement", "academic achievement",
        "nursing education", "engineering education", "k-12", "self-regulated learning",
        "collaborative learning", "blended learning", "student assessment", "tutoring",
    }

    def normalize_hyphens(s):
        return re.sub(r"[‐‑‒–—−]", "-", s)

    # Title/abstract must contain education-signal words if concepts are inconclusive
    EDU_TEXT_SIGNALS = [
        "education", "student", "learner", "classroom", "curriculum", "pedagog",
        "teaching", "teacher", "school", "tutor", "university course", "instructor",
        "academic performance", "e-learning", "mooc", "instruction",
    ]

    # Obvious noise: generic ML/infra/unrelated-domain papers that slipped through
    NOISE_TITLE_SIGNALS = [
        "crystallograph", "protein structure", "numpy", "scipy", "gradient boosting machine",
        "prisma 2020", "stochastic optimization", "document recognition", "supplement content",
        "trustworthy health supplement",
    ]

    def is_relevant(p):
        title_l = normalize_hyphens((p["title"] or "").lower())
        abstract_l = normalize_hyphens((p["abstract"] or "").lower())
        concepts_l = {normalize_hyphens(c.strip().lower()) for c in p["concepts"].split(";") if c.strip()}

        if any(sig in title_l for sig in NOISE_TITLE_SIGNALS):
            return False

        if concepts_l & EDU_CONCEPTS:
            return True

        text = title_l + " " + abstract_l
        if any(sig in text for sig in EDU_TEXT_SIGNALS):
            return True

        return False

    kept = [p for p in papers if is_relevant(p)]
    dropped = [p for p in papers if not is_relevant(p)]

    print(f"Kept: {len(kept)} / {len(papers)}  (dropped {len(dropped)} as off-topic)")

    OUT.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nSample of dropped (to sanity-check the filter isn't too aggressive):")
    for p in dropped[:15]:
        print(f"  {p['year']} | {p['title'][:90]}")

    print("\nMost-cited 15 AFTER filtering:")
    for p in sorted(kept, key=lambda p: -(p["cited_by_count"] or 0))[:15]:
        print(f"  {p['cited_by_count']:6d} | {p['year']} | {p['title'][:90]}")


# ============================================================================================================
# STEP: concepts   (was concepts.py)
# ============================================================================================================
def step_concepts():
    import json, sys, io
    from collections import Counter
    from pathlib import Path

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    papers = json.loads(((Path(__file__).resolve().parents[1] / "data") / "aied_papers_filtered.json").read_text(encoding="utf-8"))

    concept_counter = Counter()
    for p in papers:
        for c in p["concepts"].split(";"):
            c = c.strip()
            if c:
                concept_counter[c] += 1

    print(f"Total filtered papers: {len(papers)}\n")
    print("Top 80 concepts:")
    for c, n in concept_counter.most_common(80):
        print(f"  {n:5d}  {c}")


# ============================================================================================================
# STEP: inspect_corpus   (was inspect_corpus.py)
# ============================================================================================================
def step_inspect_corpus():
    import json
    from collections import Counter
    from pathlib import Path

    DATA = (Path(__file__).resolve().parents[1] / "data") / "aied_papers.json"
    papers = json.loads(DATA.read_text(encoding="utf-8"))

    print(f"Total papers: {len(papers)}")

    years = Counter(p["year"] for p in papers if p["year"])
    print("\nYear distribution (5-year buckets):")
    buckets = Counter()
    for y, c in years.items():
        b = (y // 5) * 5
        buckets[b] += c
    for b in sorted(buckets):
        print(f"  {b}-{b+4}: {buckets[b]}")

    has_abstract = sum(1 for p in papers if p["abstract"] and len(p["abstract"]) > 20)
    print(f"\nWith usable abstract: {has_abstract} ({has_abstract/len(papers)*100:.1f}%)")

    no_year = sum(1 for p in papers if not p["year"])
    print(f"Missing year: {no_year}")

    types = Counter(p["type"] for p in papers)
    print("\nDoc types:")
    for t, c in types.most_common():
        print(f"  {t}: {c}")

    concept_counter = Counter()
    for p in papers:
        for c in p["concepts"].split("; "):
            c = c.strip()
            if c:
                concept_counter[c] += 1
    print(f"\nTop 40 OpenAlex concepts across corpus:")
    for c, n in concept_counter.most_common(40):
        print(f"  {n:5d}  {c}")

    print("\nEarliest 10 papers by year:")
    for p in sorted(papers, key=lambda p: p["year"] or 9999)[:10]:
        print(f"  {p['year']} | {p['title'][:90]}")

    print("\nMost-cited 15 papers overall:")
    for p in sorted(papers, key=lambda p: -(p["cited_by_count"] or 0))[:15]:
        print(f"  {p['cited_by_count']:6d} | {p['year']} | {p['title'][:90]}")


# ============================================================================================================
# STEP: scrape_foundational   (was scrape_foundational.py)
# ============================================================================================================
def step_scrape_foundational():
    """
Scrape the 1945-1964 conceptual-foundations period separately: these predate the term
"AI in education" but are the roots the field grew from (Turing, Skinner, Bloom,
Dartmouth-era AI, teaching machines, programmed instruction, Logic Theory Machine).
"""
    import requests
    import time
    import json
    from pathlib import Path

    OUT_DIR = (Path(__file__).resolve().parents[1] / "data")
    OUT_JSON = OUT_DIR / "aied_foundational.json"

    BASE_URL = "https://api.openalex.org/works"
    MAILTO = os.environ.get("OPENALEX_MAILTO", "")

    KEYWORDS = [
        "machine intelligence",
        "computing machinery and intelligence",
        "programmed instruction teaching machine",
        "teaching machine",
        "taxonomy of educational objectives",
        "logic theory machine",
        "artificial intelligence",
        "cybernetics learning",
        "automated instruction",
        "intrinsic programming branching",
        "computer assisted instruction",
        "PLATO teaching system",
    ]

    YEAR_FROM = 1945
    YEAR_TO = 1964
    PER_PAGE = 100
    MAX_PAGES_PER_KEYWORD = 2
    SLEEP_SEC = 0.25

    def reconstruct_abstract(inv_index):
        if not inv_index:
            return ""
        positions = {}
        for word, idxs in inv_index.items():
            for i in idxs:
                positions[i] = word
        if not positions:
            return ""
        max_pos = max(positions.keys())
        return " ".join(positions.get(i, "") for i in range(max_pos + 1))

    def fetch_keyword(keyword):
        results = []
        cursor = "*"
        pages = 0
        while cursor and pages < MAX_PAGES_PER_KEYWORD:
            params = {
                "search": keyword,
                "filter": f"publication_year:{YEAR_FROM}-{YEAR_TO}",
                "per-page": PER_PAGE,
                "cursor": cursor,
                "mailto": MAILTO,
            }
            try:
                resp = requests.get(BASE_URL, params=params, timeout=30)
            except requests.RequestException as e:
                print(f"  [warn] request failed for '{keyword}': {e}")
                break
            if resp.status_code != 200:
                print(f"  [warn] HTTP {resp.status_code} for '{keyword}' (page {pages})")
                break
            data = resp.json()
            batch = data.get("results", [])
            if not batch:
                break
            results.extend(batch)
            cursor = data.get("meta", {}).get("next_cursor")
            pages += 1
            time.sleep(SLEEP_SEC)
        return results

    def main():
        seen_ids = set()
        combined = []

        for kw in KEYWORDS:
            print(f"Querying (1945-1964): {kw!r} ...")
            batch = fetch_keyword(kw)
            new_count = 0
            for work in batch:
                wid = work.get("id")
                if not wid or wid in seen_ids:
                    continue
                seen_ids.add(wid)
                new_count += 1

                authorships = work.get("authorships", []) or []
                all_authors = [ (a.get("author") or {}).get("display_name", "") for a in authorships ]
                all_authors = [a for a in all_authors if a]

                primary_loc = work.get("primary_location") or {}
                source = (primary_loc.get("source") or {}) if primary_loc else {}
                venue = source.get("display_name", "") if source else ""

                concepts = work.get("concepts", []) or []
                concept_names = [c.get("display_name", "") for c in concepts if c.get("score", 0) >= 0.25]

                combined.append({
                    "openalex_id": wid,
                    "doi": work.get("doi") or "",
                    "title": work.get("title") or work.get("display_name") or "",
                    "year": work.get("publication_year"),
                    "first_author": all_authors[0] if all_authors else "",
                    "all_authors": "; ".join(all_authors),
                    "venue": venue,
                    "type": work.get("type", ""),
                    "cited_by_count": work.get("cited_by_count", 0),
                    "concepts": "; ".join(concept_names),
                    "matched_keyword": kw,
                    "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
                    "era_tag": "foundational_1945_1964",
                })
            print(f"  -> {len(batch)} results, {new_count} new (total so far: {len(combined)})")

        combined.sort(key=lambda r: (r["year"] or 0, -(r["cited_by_count"] or 0)))
        OUT_JSON.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nDone. {len(combined)} unique foundational-era papers written to {OUT_JSON}")

    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: inspect_foundational   (was inspect_foundational.py)
# ============================================================================================================
def step_inspect_foundational():
    import json, sys, io
    from pathlib import Path

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    papers = json.loads(((Path(__file__).resolve().parents[1] / "data") / "aied_foundational.json").read_text(encoding="utf-8"))
    print(f"Total foundational-era candidates: {len(papers)}\n")

    by_year = {}
    for p in papers:
        by_year.setdefault(p["year"], []).append(p)

    for y in sorted(by_year):
        group = sorted(by_year[y], key=lambda p: -(p["cited_by_count"] or 0))[:8]
        print(f"--- {y} ({len(by_year[y])} candidates, showing top {len(group)} by citations) ---")
        for p in group:
            print(f"  {p['cited_by_count']:6d} | {p['title'][:100]} | {p['first_author']}")
        print()


# ============================================================================================================
# STEP: add_foundational   (was add_foundational.py)
# ============================================================================================================
def step_add_foundational():
    import csv
    from pathlib import Path

    CSV_PATH = (Path(__file__).resolve().parents[1] / "data") / "aied_papers.csv"
    FIELDNAMES = ["openalex_id","doi","title","year","first_author","all_authors",
                  "venue","type","cited_by_count","concepts","matched_keyword","abstract","tag"]

    # Curated foundational-era landmarks (1950-1964): the conceptual roots of AI in education,
    # not "AI in education" papers themselves. Verified via OpenAlex where available; two
    # (Dartmouth proposal, Crowder) are well-known historical works not indexed in OpenAlex.
    FOUNDATIONAL = [
        {
            "openalex_id": "", "doi": "10.1093/mind/LIX.236.433",
            "title": "Computing Machinery and Intelligence",
            "year": 1950, "first_author": "Alan Turing", "all_authors": "Alan Turing",
            "venue": "Mind", "type": "article", "cited_by_count": 9750,
            "concepts": "Artificial intelligence; Philosophy of mind",
            "matched_keyword": "computing machinery and intelligence", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "The Organization of Behavior: A Neuropsychological Theory",
            "year": 1950, "first_author": "Donald Hebb", "all_authors": "Donald Hebb",
            "venue": "", "type": "book", "cited_by_count": 4255,
            "concepts": "Neuropsychology; Learning theory",
            "matched_keyword": "machine intelligence", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "The Science of Learning and the Art of Teaching",
            "year": 1954, "first_author": "B. F. Skinner", "all_authors": "B. F. Skinner",
            "venue": "Harvard Educational Review", "type": "article", "cited_by_count": 0,
            "concepts": "Programmed instruction; Behaviorism",
            "matched_keyword": "manual_addition", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence",
            "year": 1955, "first_author": "John McCarthy",
            "all_authors": "John McCarthy; Marvin Minsky; Nathaniel Rochester; Claude Shannon",
            "venue": "", "type": "report", "cited_by_count": 0,
            "concepts": "Artificial intelligence; Founding proposal",
            "matched_keyword": "manual_addition", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Taxonomy of Educational Objectives: The Classification of Educational Goals, Handbook I: Cognitive Domain",
            "year": 1956, "first_author": "Benjamin S. Bloom", "all_authors": "Benjamin S. Bloom",
            "venue": "", "type": "book", "cited_by_count": 9383,
            "concepts": "Pedagogy; Educational objectives",
            "matched_keyword": "taxonomy of educational objectives", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "The Logic Theory Machine--A Complex Information Processing System",
            "year": 1956, "first_author": "Allen Newell", "all_authors": "Allen Newell; Herbert A. Simon",
            "venue": "", "type": "article", "cited_by_count": 815,
            "concepts": "Artificial intelligence; Symbolic reasoning",
            "matched_keyword": "logic theory machine", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "An Introduction to Cybernetics",
            "year": 1956, "first_author": "W. Ross Ashby", "all_authors": "W. Ross Ashby",
            "venue": "", "type": "book", "cited_by_count": 7268,
            "concepts": "Cybernetics; Systems theory",
            "matched_keyword": "cybernetics learning", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Teaching Machines",
            "year": 1958, "first_author": "B. F. Skinner", "all_authors": "B. F. Skinner",
            "venue": "Science", "type": "article", "cited_by_count": 730,
            "concepts": "Programmed instruction; Teaching machine",
            "matched_keyword": "teaching machine", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Automatic Tutoring by Means of Intrinsic Programming",
            "year": 1959, "first_author": "Norman A. Crowder", "all_authors": "Norman A. Crowder",
            "venue": "", "type": "article", "cited_by_count": 0,
            "concepts": "Programmed instruction; Branching instruction",
            "matched_keyword": "manual_addition", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Recursive Functions of Symbolic Expressions and Their Computation by Machine, Part I",
            "year": 1960, "first_author": "John McCarthy", "all_authors": "John McCarthy",
            "venue": "", "type": "article", "cited_by_count": 1372,
            "concepts": "Artificial intelligence; LISP; Symbolic computation",
            "matched_keyword": "artificial intelligence", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Outline for a Logical Theory of Adaptive Systems",
            "year": 1962, "first_author": "John H. Holland", "all_authors": "John H. Holland",
            "venue": "", "type": "article", "cited_by_count": 1094,
            "concepts": "Genetic algorithms; Adaptive systems",
            "matched_keyword": "machine intelligence", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Computers and Thought",
            "year": 1963, "first_author": "Edward A. Feigenbaum", "all_authors": "Edward A. Feigenbaum; Julian Feldman",
            "venue": "", "type": "book", "cited_by_count": 922,
            "concepts": "Artificial intelligence; Cognitive simulation",
            "matched_keyword": "artificial intelligence", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "Computers and Education",
            "year": 1964, "first_author": "Thomas A. Keenan", "all_authors": "Thomas A. Keenan",
            "venue": "", "type": "book", "cited_by_count": 414,
            "concepts": "Computer-Assisted Instruction; Education",
            "matched_keyword": "computer assisted instruction", "abstract": "",
            "tag": "Foundational",
        },
        {
            "openalex_id": "", "doi": "",
            "title": "A Heuristic Program to Solve Geometric-Analogy Problems",
            "year": 1964, "first_author": "Thomas G. Evans", "all_authors": "Thomas G. Evans",
            "venue": "", "type": "article", "cited_by_count": 125,
            "concepts": "Artificial intelligence; Heuristic reasoning",
            "matched_keyword": "artificial intelligence", "abstract": "",
            "tag": "Foundational",
        },
    ]

    # Read existing rows, add empty "tag" column to them, append foundational rows
    existing_rows = []
    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["tag"] = ""
            existing_rows.append(row)

    print(f"Existing rows: {len(existing_rows)}")
    print(f"Foundational rows to add: {len(FOUNDATIONAL)}")

    all_rows = existing_rows + FOUNDATIONAL

    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Total rows now in {CSV_PATH.name}: {len(all_rows)}")


# ============================================================================================================
# STEP: fetch_foundational_refs   (was fetch_foundational_refs.py)
# ============================================================================================================
def step_fetch_foundational_refs():
    import json
    import sys
    from pathlib import Path

    import requests

    sys.stdout.reconfigure(encoding="utf-8")

    HERE = (Path(__file__).resolve().parents[1] / "data")
    NEW_IDS = [
        "https://openalex.org/W2001771035",
        "https://openalex.org/W2994602346",
        "https://openalex.org/W2573894086",
        "https://openalex.org/W2132453167",
        "https://openalex.org/W2111030512",
        "https://openalex.org/W2045255985",
        "https://openalex.org/W2002592134",
    ]

    ref_map = json.loads((HERE / "referenced_works_raw.json").read_text(encoding="utf-8"))

    filter_val = "openalex_id:" + "|".join(NEW_IDS)
    resp = requests.get(
        "https://api.openalex.org/works",
        params={"filter": filter_val, "per-page": len(NEW_IDS), "mailto": os.environ.get("OPENALEX_MAILTO", "")},
        timeout=30,
    )
    for w in resp.json().get("results", []):
        ref_map[w.get("id")] = w.get("referenced_works", []) or []
        print(f"  {w.get('id')}  refs={len(w.get('referenced_works', []) or [])}  {w.get('title')}")

    with open(HERE / "referenced_works_raw.json", "w", encoding="utf-8") as f:
        json.dump(ref_map, f)
    print(f"\nreferenced_works_raw.json now has {len(ref_map)} entries")


# ============================================================================================================
# STEP: backfill_foundational_ids   (was backfill_foundational_ids.py)
# ============================================================================================================
def step_backfill_foundational_ids():
    """
Backfill openalex_id for 7 confidently-matched foundational papers that were
manually curated into the corpus without ever getting a real OpenAlex ID.
Matched by exact title (case-insensitive) + year to avoid any ambiguity.
"""
    import csv
    import sys
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"

    MATCHES = {
        ("computing machinery and intelligence", 1950): "https://openalex.org/W2001771035",
        ("the organization of behavior: a neuropsychological theory", 1950): "https://openalex.org/W2994602346",
        ("taxonomy of educational objectives: the classification of educational goals", 1956): "https://openalex.org/W1580749063",
        ("taxonomy of educational objectives: the classification of educational goals, handbook i: cognitive domain", 1956): "https://openalex.org/W2573894086",
        ("the logic theory machine--a complex information processing system", 1956): "https://openalex.org/W2132453167",
        ("an introduction to cybernetics", 1956): "https://openalex.org/W2111030512",
        ("recursive functions of symbolic expressions and their computation by machine", 1960): "https://openalex.org/W2045255985",
        ("recursive functions of symbolic expressions and their computation by machine, part i", 1960): "https://openalex.org/W2045255985",
        ("outline for a logical theory of adaptive systems", 1962): "https://openalex.org/W2002592134",
    }

    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
    fieldnames = list(rows[0].keys())

    filled = 0
    for r in rows:
        key = (r.get("title", "").strip().lower(), int(r["year"]) if (r.get("year") or "").isdigit() else None)
        new_id = MATCHES.get(key)
        if new_id and not r.get("openalex_id"):
            r["openalex_id"] = new_id
            filled += 1
            print(f"  filled: {r['title'][:70]} -> {new_id}")

    print(f"\nfilled {filled}/{len(MATCHES)} matches")

    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("CSV written.")


# ============================================================================================================
# STEP: patch_turing_id   (was patch_turing_id.py)
# ============================================================================================================
def step_patch_turing_id():
    import json
    import sys
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")
    HERE = (Path(__file__).resolve().parents[1] / "data")

    TURING_ID = "https://openalex.org/W2001771035"
    TURING_TITLE = "Computing Machinery and Intelligence"

    # 1. semantic map: fix the blank id -> real id for this row (title+year match)
    sm_path = HERE / "semantic_map_data.json"
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    fixed = 0
    for d in sm:
        if d.get("title") == TURING_TITLE and d.get("year") == 1950 and not d.get("id"):
            d["id"] = TURING_ID
            fixed += 1
    sm_path.write_text(json.dumps(sm, ensure_ascii=False), encoding="utf-8")
    print(f"semantic_map_data.json: fixed id on {fixed} row(s)")

    # 2. citation network: this specific node fell back to defaults since it wasn't
    # part of the original topic/target clustering (its id was blank at that time).
    # Assign sensible labels directly based on its actual content -- the foundational
    # Turing test paper -- rather than leave it in the generic fallback buckets.
    net_path = HERE / "citation_network_data.json"
    net = json.loads(net_path.read_text(encoding="utf-8"))
    fixed_net = 0
    for n in net["nodes"]:
        if n["id"] == TURING_ID:
            n["topic"] = "AI in Education: Reviews, Literacy & Foundations"
            n["target"] = "General / Unspecified"
            fixed_net += 1
    net_path.write_text(json.dumps(net, ensure_ascii=False), encoding="utf-8")
    print(f"citation_network_data.json: fixed topic/target on {fixed_net} node(s)")

    # also fix the semantic map row's topic (it should match, currently "Unclustered / Miscellaneous")
    fixed_sm_topic = 0
    for d in sm:
        if d.get("id") == TURING_ID:
            d["topic"] = "AI in Education: Reviews, Literacy & Foundations"
            fixed_sm_topic += 1
    sm_path.write_text(json.dumps(sm, ensure_ascii=False), encoding="utf-8")
    print(f"semantic_map_data.json: fixed topic on {fixed_sm_topic} row(s)")


# ============================================================================================================
# STEP: add_education_innovation   (was add_education_innovation.py)
# ============================================================================================================
def step_add_education_innovation():
    """
Extend aied_papers.csv with:
  1) new papers matching "education innovation" themed keyword queries against
     OpenAlex (deduped against openalex_ids already in the file), and
  2) an SJR best-quartile rank (Q1-Q4) for every row -- existing and new --
     looked up by venue name against sjr_quartile_lookup.json (built from the
     ikashnitsky/sjrdata mirror of scimagojr.com).

Run from a directory that does NOT contain a file/module named inspect.py --
this project's scratchpad has one (analysis script) which shadows the stdlib
`inspect` module and breaks numpy/pandas imports. This script itself only
uses the stdlib csv/json/requests, so it's unaffected either way, but it is
kept out of that directory for safety.
"""
    import csv
    import json
    import re
    import time
    from pathlib import Path

    import requests

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    QUARTILE_LOOKUP_PATH = LIT_DIR / "sjr_quartile_lookup.json"

    BASE_URL = "https://api.openalex.org/works"
    MAILTO = os.environ.get("OPENALEX_MAILTO", "")

    KEYWORDS = [
        "educational innovation",
        "innovation in education",
        "pedagogical innovation",
        "disruptive innovation in education",
        "innovative teaching practices",
        "technology-enhanced learning innovation",
        "digital innovation in education",
        "innovation diffusion higher education",
        "innovation in teacher education",
        "STEM education innovation",
    ]

    YEAR_FROM = 1950
    YEAR_TO = 2025  # the review's period; the original run used 2026, which added one record (excluded: unranked venue)
    PER_PAGE = 100
    MAX_PAGES_PER_KEYWORD = 3
    SLEEP_SEC = 0.25

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]


    def normalize_venue(name: str) -> str:
        if not name:
            return ""
        name = name.lower()
        name = re.sub(r"[^a-z0-9 ]", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name


    def reconstruct_abstract(inv_index):
        if not inv_index:
            return ""
        positions = {}
        for word, idxs in inv_index.items():
            for i in idxs:
                positions[i] = word
        if not positions:
            return ""
        max_pos = max(positions.keys())
        return " ".join(positions.get(i, "") for i in range(max_pos + 1))


    def fetch_keyword(keyword):
        results = []
        cursor = "*"
        pages = 0
        while cursor and pages < MAX_PAGES_PER_KEYWORD:
            params = {
                "search": keyword,
                "filter": f"publication_year:{YEAR_FROM}-{YEAR_TO}",
                "per-page": PER_PAGE,
                "cursor": cursor,
                "mailto": MAILTO,
            }
            try:
                resp = requests.get(BASE_URL, params=params, timeout=30)
            except requests.RequestException as e:
                print(f"  [warn] request failed for '{keyword}': {e}")
                break
            if resp.status_code != 200:
                print(f"  [warn] HTTP {resp.status_code} for '{keyword}' (page {pages})")
                break
            data = resp.json()
            batch = data.get("results", [])
            if not batch:
                break
            results.extend(batch)
            cursor = data.get("meta", {}).get("next_cursor")
            pages += 1
            time.sleep(SLEEP_SEC)
        return results


    def work_to_row(work, matched_keyword, quartile_lookup):
        authorships = work.get("authorships", []) or []
        all_authors = [(a.get("author") or {}).get("display_name", "") for a in authorships]
        all_authors = [a for a in all_authors if a]
        first_author = all_authors[0] if all_authors else ""

        primary_loc = work.get("primary_location") or {}
        source = (primary_loc.get("source") or {}) if primary_loc else {}
        venue = source.get("display_name", "") if source else ""

        concepts = work.get("concepts", []) or []
        concept_names = [c.get("display_name", "") for c in concepts if c.get("score", 0) >= 0.3]

        q_entry = quartile_lookup.get(normalize_venue(venue))
        sjr_quartile = q_entry["quartile"] if q_entry else ""
        sjr_quartile_year = q_entry["year"] if q_entry else ""

        return {
            "openalex_id": work.get("id") or "",
            "doi": work.get("doi") or "",
            "title": work.get("title") or work.get("display_name") or "",
            "year": work.get("publication_year"),
            "first_author": first_author,
            "all_authors": "; ".join(all_authors),
            "venue": venue,
            "type": work.get("type", ""),
            "cited_by_count": work.get("cited_by_count", 0),
            "concepts": "; ".join(concept_names),
            "matched_keyword": matched_keyword,
            "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
            "tag": "",
            "sjr_quartile": sjr_quartile,
            "sjr_quartile_year": sjr_quartile_year,
        }


    def main():
        with open(QUARTILE_LOOKUP_PATH, encoding="utf-8") as f:
            quartile_lookup = json.load(f)

        existing_rows = []
        existing_ids = set()
        with open(CSV_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                if row.get("openalex_id"):
                    existing_ids.add(row["openalex_id"])
        print(f"Existing rows: {len(existing_rows)} ({len(existing_ids)} unique openalex_ids)")

        # backfill quartile onto existing rows (by venue), preserve everything else
        backfilled = 0
        for row in existing_rows:
            row.setdefault("sjr_quartile", "")
            row.setdefault("sjr_quartile_year", "")
            if not row.get("sjr_quartile"):
                q_entry = quartile_lookup.get(normalize_venue(row.get("venue", "")))
                if q_entry:
                    row["sjr_quartile"] = q_entry["quartile"]
                    row["sjr_quartile_year"] = q_entry["year"]
                    backfilled += 1
        print(f"Backfilled quartile on {backfilled} existing rows")

        new_rows = []
        seen_new_ids = set()
        for kw in KEYWORDS:
            print(f"Querying: {kw!r} ...")
            batch = fetch_keyword(kw)
            new_count = 0
            for work in batch:
                wid = work.get("id")
                if not wid or wid in existing_ids or wid in seen_new_ids:
                    continue
                seen_new_ids.add(wid)
                new_count += 1
                new_rows.append(work_to_row(work, kw, quartile_lookup))
            print(f"  -> {len(batch)} results, {new_count} new (total new so far: {len(new_rows)})")

        def sort_year(r):
            try:
                return int(r.get("year") or 0)
            except (TypeError, ValueError):
                return 0

        combined = existing_rows + new_rows
        combined.sort(key=sort_year)

        staging_csv = (Path(__file__).resolve().parents[1] / "data") / "aied_papers.csv"
        staging_json = (Path(__file__).resolve().parents[1] / "data") / "aied_papers.json"
        with open(staging_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(combined)
        with open(staging_json, "w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)
        print(f"Staged merged output at:\n  {staging_csv}\n  {staging_json}")

        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(combined)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(combined, f, ensure_ascii=False, indent=2)
            wrote_final = True
        except PermissionError as e:
            wrote_final = False
            print(f"\n[warn] Could not write final destination (likely open in Excel): {e}")
            print("Merged data is safely staged above -- rerun the copy once the file is closed.")

        from collections import Counter
        if wrote_final:
            print(f"\nDone. {len(combined)} total rows ({len(new_rows)} newly added) written to:\n  {CSV_PATH}\n  {JSON_PATH}")
        print("New rows' quartile distribution:", Counter(r["sjr_quartile"] or "(none)" for r in new_rows))
        print("All rows' quartile distribution:", Counter(r.get("sjr_quartile") or "(none)" for r in combined))


    if __name__ == "__main__":
        main()


STEPS = {"scrape_aied": step_scrape_aied, "filter": step_filter, "concepts": step_concepts, "inspect_corpus": step_inspect_corpus, "scrape_foundational": step_scrape_foundational, "inspect_foundational": step_inspect_foundational, "add_foundational": step_add_foundational, "fetch_foundational_refs": step_fetch_foundational_refs, "backfill_foundational_ids": step_backfill_foundational_ids, "patch_turing_id": step_patch_turing_id, "add_education_innovation": step_add_education_innovation}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

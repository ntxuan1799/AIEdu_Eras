"""Stage 2: de-duplication, text cleaning, country and SJR enrichment.

One file, one function per step. Run a step by name:
  python 02_cleaning_enrichment.py <step> [arguments of that step]

Steps:
  check_duplicates             Duplicate-detection pass over aied_papers.csv. Checks, from strictest/safest  (was check_duplicates.py)
  apply_dedup_and_cleanup      Apply the two decisions confirmed with the user:  (was apply_dedup_and_cleanup.py)
  strip_html_tags              Strip literal HTML markup (<i>, <sup>, <h3>, etc.) from title/abstract,  (was strip_html_tags.py)
  clean_text_and_format        Preprocessing pass on aied_papers.csv ahead of downstream LLM/classification/  (was clean_text_and_format.py)
  enrich_fields                Backfill missing doi / first_author / all_authors / abstract in aied_papers.csv  (was enrich_fields.py)
  enrich_country               Add country-of-research columns to aied_papers.csv using OpenAlex's per-  (was enrich_country.py)
  retry_missing_country          (was retry_missing_country.py)
  add_country_names            Add human-readable country name columns alongside the existing ISO  (was add_country_names.py)
  build_quartile_lookup        Build a venue-name -> SJR best-quartile lookup from the SCImago Journal Rank  (was build_quartile_lookup.py)
"""
import os
import sys


# ============================================================================================================
# STEP: check_duplicates   (was check_duplicates.py)
# ============================================================================================================
def step_check_duplicates():
    """
Duplicate-detection pass over aied_papers.csv. Checks, from strictest/safest
to loosest signal:

  1. Fully identical rows (every column matches) -- always safe to drop, it's
     the literal same record twice.
  2. Duplicate openalex_id -- should never happen (that's the primary key from
     the source), so any hit here is worth investigating directly.
  3. Duplicate DOI (normalized: strip "https://doi.org/", lowercase) -- same
     published work indexed twice, almost always a real duplicate.
  4. Duplicate normalized title (lowercase, punctuation stripped, whitespace
     collapsed) -- catches near-duplicates beyond pure casing (the 36 casing
     groups found earlier, plus any with extra punctuation/whitespace
     differences). Weakest signal of the four -- two different papers can
     legitimately share a title (e.g. a thesis and its published-article
     version, or common titles like "Educational innovation"), so this is
     reported for manual review, not auto-removed.

Nothing is deleted by this script -- it only reports. For groups (2)-(4) it
also prints a suggested "row to keep" using a simple completeness score
(fewest blank fields, tie-broken by higher cited_by_count) so you can decide
whether to act on it.
"""
    import csv
    import json
    import re
    import sys
    from collections import defaultdict
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]


    def blank(v):
        return not (v or "").strip()


    def completeness(r):
        filled = sum(1 for f in FIELDNAMES if not blank(r.get(f)))
        try:
            cited = int(r.get("cited_by_count") or 0)
        except ValueError:
            cited = 0
        return (filled, cited)


    def normalize_doi(d):
        d = (d or "").strip().lower()
        d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
        return d


    def normalize_title(t):
        t = (t or "").lower()
        t = re.sub(r"[^a-z0-9 ]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t


    def report_group(label, groups, max_groups=15, max_members=6):
        dupe_groups = {k: v for k, v in groups.items() if k and len(v) > 1}
        total_extra_rows = sum(len(v) - 1 for v in dupe_groups.values())
        print(f"\n=== {label}: {len(dupe_groups)} groups, {total_extra_rows} redundant rows ===")
        for i, (k, members) in enumerate(dupe_groups.items()):
            if i >= max_groups:
                print(f"  ... and {len(dupe_groups) - max_groups} more groups")
                break
            members_sorted = sorted(members, key=completeness, reverse=True)
            keep = members_sorted[0]
            print(f"  key={k!r}")
            for m in members_sorted[:max_members]:
                flag = "KEEP" if m is keep else "drop?"
                print(f"    [{flag:6s}] id={m.get('openalex_id','')[-15:]:>15s} year={m.get('year','')} "
                      f"doi={'Y' if not blank(m.get('doi')) else '-'} cited={m.get('cited_by_count','0')} "
                      f"title={m.get('title','')[:70]!r}")
        return dupe_groups


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        print(f"total rows: {len(rows)}")

        # 1. fully identical rows
        exact_groups = defaultdict(list)
        for r in rows:
            key = tuple(r.get(f, "") for f in FIELDNAMES)
            exact_groups[key].append(r)
        exact_dupes = {k: v for k, v in exact_groups.items() if len(v) > 1}
        total_exact_extra = sum(len(v) - 1 for v in exact_dupes.values())
        print(f"\n=== Fully identical rows: {len(exact_dupes)} groups, {total_exact_extra} redundant rows ===")
        for k, v in list(exact_dupes.items())[:10]:
            print(f"  {len(v)}x  {v[0].get('title','')[:80]!r}")

        # 2. duplicate openalex_id
        id_groups = defaultdict(list)
        for r in rows:
            id_groups[(r.get("openalex_id") or "").strip()].append(r)
        id_dupes = report_group("Duplicate openalex_id", id_groups)

        # 3. duplicate doi
        doi_groups = defaultdict(list)
        for r in rows:
            norm = normalize_doi(r.get("doi"))
            if norm:
                doi_groups[norm].append(r)
        doi_dupes = report_group("Duplicate DOI", doi_groups)

        # 4. duplicate normalized title (weak signal alone -- common titles get reused
        #    across genuinely different works over decades, e.g. "Educational
        #    Innovations" shows up in both 1964 and 2019)
        title_groups = defaultdict(list)
        for r in rows:
            norm = normalize_title(r.get("title"))
            if norm:
                title_groups[norm].append(r)
        title_dupes = report_group("Duplicate normalized title (any year -- weak signal)", title_groups, max_groups=10)

        # 4b. same normalized title AND same year -- much stronger signal, this is
        # the one worth acting on
        title_year_groups = defaultdict(list)
        for r in rows:
            norm = normalize_title(r.get("title"))
            yr = (r.get("year") or "").strip()
            if norm and yr:
                title_year_groups[(norm, yr)].append(r)
        title_year_dupes = report_group("Duplicate normalized title + same year (strong signal)", title_year_groups, max_groups=20)

        # write full detail for review
        out = {
            "exact_row_duplicates": [[m for m in v] for v in exact_dupes.values()],
            "duplicate_openalex_id": [[m for m in v] for v in id_dupes.values()],
            "duplicate_doi": [[m for m in v] for v in doi_dupes.values()],
            "duplicate_normalized_title_any_year": [[m for m in v] for v in title_dupes.values()],
            "duplicate_normalized_title_same_year": [[m for m in v] for v in title_year_dupes.values()],
        }
        out_path = (Path(__file__).resolve().parents[1] / "data") / "duplicate_report.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nFull detail written to {out_path}")

        total_unique_after_all = len(rows) - total_exact_extra - sum(len(v) - 1 for v in doi_dupes.values())
        print(f"\nIf you dropped exact-row duplicates + DOI duplicates only (safest two categories), "
              f"you'd go from {len(rows)} -> ~{total_unique_after_all} rows.")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: apply_dedup_and_cleanup   (was apply_dedup_and_cleanup.py)
# ============================================================================================================
def step_apply_dedup_and_cleanup():
    """
Apply the two decisions confirmed with the user:
  1. Remove high-confidence duplicate rows (same DOI, OR same normalized title
     + same year), keeping the most complete record per cluster. Uses a
     union-find over both signals so a row connected to a cluster via either
     signal is only counted/kept once (avoids double-counting if a row
     happens to match on both criteria).
  2. Blank out placeholder/junk abstracts (< 40 chars -- verified by manual
     review to be filler like "No abstract available.", "peerReviewed",
     "111 Páginas.", not real short abstracts) so they read as missing rather
     than as real (but meaningless) content to any downstream embedding/
     clustering step.
"""
    import csv
    import json
    import re
    from pathlib import Path

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]

    JUNK_ABSTRACT_MAX_LEN = 40


    def blank(v):
        return not (v or "").strip()


    def normalize_doi(d):
        d = (d or "").strip().lower()
        return re.sub(r"^https?://(dx\.)?doi\.org/", "", d)


    def normalize_title(t):
        t = (t or "").lower()
        t = re.sub(r"[^a-z0-9 ]", " ", t)
        return re.sub(r"\s+", " ", t).strip()


    def completeness(r):
        filled = sum(1 for f in FIELDNAMES if not blank(r.get(f)))
        try:
            cited = int(r.get("cited_by_count") or 0)
        except ValueError:
            cited = 0
        return (filled, cited)


    class UnionFind:
        def __init__(self, n):
            self.parent = list(range(n))

        def find(self, x):
            while self.parent[x] != x:
                self.parent[x] = self.parent[self.parent[x]]
                x = self.parent[x]
            return x

        def union(self, a, b):
            ra, rb = self.find(a), self.find(b)
            if ra != rb:
                self.parent[ra] = rb


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        n = len(rows)
        uf = UnionFind(n)

        doi_groups = {}
        for i, r in enumerate(rows):
            d = normalize_doi(r.get("doi"))
            if d:
                doi_groups.setdefault(d, []).append(i)
        for idxs in doi_groups.values():
            for j in idxs[1:]:
                uf.union(idxs[0], j)

        title_year_groups = {}
        for i, r in enumerate(rows):
            t = normalize_title(r.get("title"))
            y = (r.get("year") or "").strip()
            if t and y:
                title_year_groups.setdefault((t, y), []).append(i)
        for idxs in title_year_groups.values():
            for j in idxs[1:]:
                uf.union(idxs[0], j)

        clusters = {}
        for i in range(n):
            clusters.setdefault(uf.find(i), []).append(i)

        keep_mask = [True] * n
        removed = 0
        for idxs in clusters.values():
            if len(idxs) <= 1:
                continue
            best = max(idxs, key=lambda i: completeness(rows[i]))
            for i in idxs:
                if i != best:
                    keep_mask[i] = False
                    removed += 1

        deduped_rows = [r for i, r in enumerate(rows) if keep_mask[i]]
        print(f"Dedup: {n} -> {len(deduped_rows)} rows ({removed} removed)")

        junk_blanked = 0
        for r in deduped_rows:
            ab = r.get("abstract", "")
            if ab and len(ab.strip()) < JUNK_ABSTRACT_MAX_LEN:
                r["abstract"] = ""
                junk_blanked += 1
        print(f"Junk abstracts blanked: {junk_blanked}")

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(deduped_rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(deduped_rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(deduped_rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("wrote_final:", wrote_final)


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: strip_html_tags   (was strip_html_tags.py)
# ============================================================================================================
def step_strip_html_tags():
    """Strip literal HTML markup (<i>, <sup>, <h3>, etc.) from title/abstract,
keeping the inner text. This is an unambiguous scraping artifact (OpenAlex
sometimes preserves publisher HTML in these fields), not a judgment call."""
    import csv
    import json
    import re
    from pathlib import Path

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]

    TAG_PAT = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*\s*/?>")


    def strip_tags(v):
        if not v or "<" not in v:
            return v
        return re.sub(r"\s+", " ", TAG_PAT.sub("", v)).strip()


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        changed = {"title": 0, "abstract": 0}
        for r in rows:
            for col in ("title", "abstract"):
                old = r.get(col, "")
                new = strip_tags(old)
                if new != old:
                    changed[col] += 1
                    r[col] = new

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("rows changed:", changed)
        print("wrote_final:", wrote_final)


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: clean_text_and_format   (was clean_text_and_format.py)
# ============================================================================================================
def step_clean_text_and_format():
    """
Preprocessing pass on aied_papers.csv ahead of downstream LLM/classification/
clustering work:
  1. Fix genuine text-encoding corruption:
     - reversible mojibake (e.g. "Ã©", "â€™") via ftfy, applied to all free-text
       columns. ftfy leaves already-correct UTF-8 text untouched, so this is
       safe to run broadly.
     - the one irreversible case found in this corpus: "Jo�ão" (an
       unrecoverable byte lost upstream in OpenAlex/publisher metadata) is
       fixed with a single targeted replacement to "João", since that is the
       only plausible original spelling -- NOT a generic "replace any U+FFFD"
       heuristic, which would be guessing.
  2. Normalize categorical-ish text formatting: matched_keyword and type are
     lower-cased and whitespace-collapsed so identical categories can't get
     silently split by casing when used for grouping/classification later.
     NOTE: proper-noun fields (title, venue, first_author, all_authors,
     abstract, concepts) are NOT case-normalized -- lower-casing a title or a
     person's name would destroy real information, not clean it.
  3. Re-confirms missing-value counts are unchanged by this pass (no data
     should be dropped, only repaired in place).

Also reports near-duplicate TITLE groups (same paper indexed under different
casing) for you to review manually -- these look like possible duplicate rows
(different openalex_id per casing variant), which is a dedup decision, not a
formatting fix, so nothing is auto-merged/deleted here.
"""
    import csv
    import json
    import re
    from collections import Counter, defaultdict
    from pathlib import Path

    import ftfy

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]

    FREE_TEXT_COLS = ["title", "first_author", "all_authors", "venue", "concepts", "abstract"]
    CATEGORICAL_COLS = ["matched_keyword", "type"]


    def blank(v):
        return not (v or "").strip()


    def fix_text_column(value: str) -> str:
        if not value:
            return value
        value = value.replace("Jo�ão", "João")  # "Jo<FFFD>ão" -> "João" (only plausible original)
        fixed = ftfy.fix_text(value)
        return fixed


    def normalize_categorical(value: str) -> str:
        value = (value or "").strip().lower()
        value = re.sub(r"\s+", " ", value)
        return value


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))

        before_missing = {c: sum(1 for r in rows if blank(r.get(c))) for c in FIELDNAMES}

        text_changed = Counter()
        for r in rows:
            for col in FREE_TEXT_COLS:
                old = r.get(col, "")
                new = fix_text_column(old)
                if new != old:
                    text_changed[col] += 1
                    r[col] = new
            for col in CATEGORICAL_COLS:
                old = r.get(col, "")
                new = normalize_categorical(old)
                if new != old:
                    text_changed[col] += 1
                    r[col] = new

        after_missing = {c: sum(1 for r in rows if blank(r.get(c))) for c in FIELDNAMES}

        # near-duplicate title groups (informational only -- not auto-merged)
        groups = defaultdict(list)
        for r in rows:
            t = (r.get("title") or "").strip()
            if t:
                groups[t.lower()].append(r)
        dup_title_groups = {k: v for k, v in groups.items() if len({x["title"] for x in v}) > 1}

        with open(HERE / "near_duplicate_titles.json", "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "titles": sorted({x["title"] for x in v}),
                        "openalex_ids": [x.get("openalex_id") for x in v],
                        "years": [x.get("year") for x in v],
                    }
                    for v in dup_title_groups.values()
                ],
                f, ensure_ascii=False, indent=2,
            )

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("=== Text/encoding fixes applied (rows changed per column) ===")
        for col, n in text_changed.most_common():
            print(f"  {col}: {n}")

        print("\n=== Missing-value counts (should be unchanged -- only content was repaired) ===")
        for c in FIELDNAMES:
            mark = "" if before_missing[c] == after_missing[c] else "  <-- CHANGED, investigate"
            print(f"  {c}: {before_missing[c]} -> {after_missing[c]}{mark}")

        print(f"\nNear-duplicate title groups (same title, different casing, likely duplicate rows): {len(dup_title_groups)}")
        print(f"  Written to {HERE / 'near_duplicate_titles.json'} for manual review")
        print("wrote_final:", wrote_final)


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: enrich_fields   (was enrich_fields.py)
# ============================================================================================================
def step_enrich_fields():
    """
Backfill missing doi / first_author / all_authors / abstract in aied_papers.csv
using Crossref (DOI + authors) and Semantic Scholar (abstracts by DOI).

Stages, in order (each only touches rows where the target field is still blank):
  A. first_author/all_authors for rows that already HAVE a doi -> Crossref /works/{doi} (exact, safe)
  C. doi (+ authors if still missing) for rows with NO doi -> Crossref bibliographic title
     search, accepted only if normalized-title similarity >= 0.90 AND (no year on our side,
     or |candidate_year - our_year| <= 1). Anything below threshold is left blank rather
     than guessed.
  B. abstract for rows that now HAVE a doi -> Semantic Scholar batch API by DOI (exact, safe)

Writes progress checkpoints so a crash/rate-limit doesn't lose work.
"""
    import csv
    import difflib
    import json
    import re
    import time
    from pathlib import Path

    import requests

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year"]

    MAILTO = os.environ.get("OPENALEX_MAILTO", "")
    CROSSREF_HEADERS = {"User-Agent": f"aied-lit-review-enrichment/1.0 (mailto:{MAILTO})"}
    TITLE_SIM_THRESHOLD = 0.90
    AMBIGUITY_MARGIN = 0.05  # top match must beat runner-up by this much
    # Books/reports/dissertations/etc. frequently have NO real DOI, and Crossref
    # title search on them tends to return citing articles/reviews *about* the
    # work (same title, different DOI) rather than the work itself -- e.g. three
    # different DOIs all score >=0.96 similarity against Hebb (1949)'s book title.
    # Restrict automatic DOI recovery to types where a single canonical DOI
    # reliably exists.
    SAFE_TYPES_FOR_DOI_RECOVERY = {"article", "conference-paper", "review", "preprint"}


    def blank(v):
        return not (v or "").strip()


    def normalize_title(t):
        t = (t or "").lower()
        t = re.sub(r"[^a-z0-9 ]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t


    def title_similarity(a, b):
        return difflib.SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


    def crossref_authors_from_item(item):
        authors = []
        for a in item.get("author", []) or []:
            name = " ".join(x for x in [a.get("given"), a.get("family")] if x)
            if name:
                authors.append(name)
        return authors


    def stage_a_authors_by_doi(rows):
        targets = [r for r in rows if blank(r.get("first_author")) and not blank(r.get("doi"))]
        print(f"[Stage A] {len(targets)} rows missing author but have a doi")
        filled = 0
        for i, r in enumerate(targets):
            doi = r["doi"].replace("https://doi.org/", "").strip()
            try:
                resp = requests.get(f"https://api.crossref.org/works/{doi}",
                                     headers=CROSSREF_HEADERS, timeout=20)
                if resp.status_code == 200:
                    item = resp.json().get("message", {})
                    authors = crossref_authors_from_item(item)
                    if authors:
                        r["first_author"] = authors[0]
                        r["all_authors"] = "; ".join(authors)
                        filled += 1
            except requests.RequestException:
                pass
            time.sleep(0.1)
            if (i + 1) % 20 == 0:
                print(f"  ...{i+1}/{len(targets)} processed, {filled} filled")
        print(f"[Stage A] filled {filled}/{len(targets)}")


    def stage_c_doi_by_title(rows):
        all_no_doi = [r for r in rows if blank(r.get("doi"))]
        skipped_type = sum(1 for r in all_no_doi if r.get("type") not in SAFE_TYPES_FOR_DOI_RECOVERY)
        targets = [r for r in all_no_doi if r.get("type") in SAFE_TYPES_FOR_DOI_RECOVERY]
        print(f"[Stage C] {len(all_no_doi)} rows missing doi; {skipped_type} skipped (type not in "
              f"{sorted(SAFE_TYPES_FOR_DOI_RECOVERY)} -- too ambiguous to auto-match by title), "
              f"{len(targets)} attempted")
        filled = 0
        author_filled = 0
        ambiguous_skipped = 0
        for i, r in enumerate(targets):
            title = r.get("title", "")
            if not title or len(title) < 8:
                continue
            try:
                resp = requests.get(
                    "https://api.crossref.org/works",
                    params={"query.bibliographic": title, "rows": 3, "mailto": MAILTO},
                    headers=CROSSREF_HEADERS, timeout=20,
                )
            except requests.RequestException:
                continue
            if resp.status_code != 200:
                continue
            items = resp.json().get("message", {}).get("items", [])
            sims = []
            for item in items:
                cand_titles = item.get("title") or []
                if not cand_titles:
                    continue
                sims.append((title_similarity(title, cand_titles[0]), item))
            sims.sort(key=lambda x: -x[0])
            best = None
            best_sim = 0.0
            if sims:
                best_sim, best = sims[0]
                if best_sim >= TITLE_SIM_THRESHOLD and len(sims) > 1:
                    second_sim = sims[1][0]
                    if best_sim - second_sim < AMBIGUITY_MARGIN:
                        ambiguous_skipped += 1
                        best = None  # two candidates too close in similarity -> ambiguous, skip
            if best is not None and best_sim >= TITLE_SIM_THRESHOLD:
                our_year = r.get("year")
                cand_year = None
                for key in ("published-print", "published-online", "issued", "created"):
                    dp = best.get(key, {}).get("date-parts")
                    if dp and dp[0]:
                        cand_year = dp[0][0]
                        break
                year_ok = True
                if our_year and cand_year:
                    try:
                        year_ok = abs(int(our_year) - int(cand_year)) <= 1
                    except (TypeError, ValueError):
                        year_ok = True
                if year_ok:
                    doi = best.get("DOI")
                    if doi:
                        r["doi"] = f"https://doi.org/{doi}"
                        filled += 1
                        if blank(r.get("first_author")):
                            authors = crossref_authors_from_item(best)
                            if authors:
                                r["first_author"] = authors[0]
                                r["all_authors"] = "; ".join(authors)
                                author_filled += 1
            time.sleep(0.15)
            if (i + 1) % 50 == 0:
                print(f"  ...{i+1}/{len(targets)} processed, {filled} doi filled so far")
        print(f"[Stage C] filled doi for {filled}/{len(targets)} (also filled authors for {author_filled} of those); "
              f"{ambiguous_skipped} skipped as ambiguous (top-2 candidates too similar)")


    def stage_b_abstracts_and_authors_by_doi(rows):
        targets = [r for r in rows
                   if not blank(r.get("doi"))
                   and (blank(r.get("abstract")) or blank(r.get("first_author")))]
        print(f"[Stage B] {len(targets)} rows missing abstract and/or author but have a doi")
        abstract_filled = 0
        author_filled = 0
        BATCH = 400
        for start in range(0, len(targets), BATCH):
            batch_rows = targets[start:start + BATCH]
            ids = []
            for r in batch_rows:
                doi = r["doi"].replace("https://doi.org/", "").strip()
                ids.append(f"DOI:{doi}")
            try:
                resp = requests.post(
                    "https://api.semanticscholar.org/graph/v1/paper/batch",
                    params={"fields": "abstract,authors"},
                    json={"ids": ids},
                    timeout=60,
                )
            except requests.RequestException as e:
                print(f"  [warn] S2 batch failed: {e}")
                continue
            if resp.status_code != 200:
                print(f"  [warn] S2 HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(2)
                continue
            results = resp.json()
            for r, res in zip(batch_rows, results):
                if not res:
                    continue
                if blank(r.get("abstract")) and res.get("abstract"):
                    r["abstract"] = res["abstract"]
                    abstract_filled += 1
                if blank(r.get("first_author")) and res.get("authors"):
                    names = [a.get("name") for a in res["authors"] if a.get("name")]
                    if names:
                        r["first_author"] = names[0]
                        r["all_authors"] = "; ".join(names)
                        author_filled += 1
            print(f"  ...batch {start//BATCH + 1}: {abstract_filled} abstracts, {author_filled} authors filled so far")
            time.sleep(1.0)
        print(f"[Stage B] filled {abstract_filled} abstracts, {author_filled} authors out of {len(targets)} candidates")


    def write_all(rows):
        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
            return True
        except PermissionError as e:
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")
            return False


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))

        before = {
            "doi": sum(1 for r in rows if blank(r.get("doi"))),
            "first_author": sum(1 for r in rows if blank(r.get("first_author"))),
            "abstract": sum(1 for r in rows if blank(r.get("abstract"))),
        }

        stage_a_authors_by_doi(rows)
        write_all(rows)  # checkpoint

        stage_c_doi_by_title(rows)
        write_all(rows)  # checkpoint

        stage_a_authors_by_doi(rows)  # re-run: some rows just got a doi from stage C
        write_all(rows)  # checkpoint

        stage_b_abstracts_by_doi(rows)
        wrote_final = write_all(rows)

        after = {
            "doi": sum(1 for r in rows if blank(r.get("doi"))),
            "first_author": sum(1 for r in rows if blank(r.get("first_author"))),
            "abstract": sum(1 for r in rows if blank(r.get("abstract"))),
        }

        print("\n=== Summary (missing counts) ===")
        for k in before:
            print(f"  {k}: {before[k]} -> {after[k]} (recovered {before[k]-after[k]})")
        print("wrote_final:", wrote_final)


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: enrich_country   (was enrich_country.py)
# ============================================================================================================
def step_enrich_country():
    """
Add country-of-research columns to aied_papers.csv using OpenAlex's per-
authorship affiliation data (authorships[].countries, ISO alpha-2 codes),
which our original scrape never captured.

Batched via OpenAlex's OR-filter (openalex_id:id1|id2|...) to avoid one
HTTP request per row -- ~50 ids per request instead of 6000+ individual calls.

Adds:
  - first_author_country : ISO alpha-2 of the first listed author's first
    institution (blank if OpenAlex has no affiliation on record for them)
  - all_countries        : semicolon-joined, de-duplicated, sorted ISO codes
    across every author on the paper (captures international co-authorship)

ISO alpha-2 codes (not full names) are used deliberately -- that's the format
Power BI/Excel map visuals expect natively for country-based charts.
"""
    import csv
    import json
    import time
    from pathlib import Path

    import requests

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    MAILTO = os.environ.get("OPENALEX_MAILTO", "")
    BASE_URL = "https://api.openalex.org/works"
    BATCH_SIZE = 50

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year",
                  "category", "category_reason", "detected_language",
                  "is_secondary_type", "text_for_embedding",
                  "first_author_country", "all_countries"]


    def fetch_batch(ids):
        filter_val = "openalex_id:" + "|".join(ids)
        try:
            resp = requests.get(
                BASE_URL,
                params={"filter": filter_val, "per-page": len(ids), "mailto": MAILTO},
                timeout=30,
            )
        except requests.RequestException as e:
            print(f"  [warn] batch request failed: {e}")
            return {}
        if resp.status_code != 200:
            print(f"  [warn] HTTP {resp.status_code}: {resp.text[:200]}")
            return {}
        out = {}
        for work in resp.json().get("results", []):
            wid = work.get("id")
            authorships = work.get("authorships", []) or []
            all_countries = []
            first_author_country = ""
            for i, a in enumerate(authorships):
                countries = a.get("countries") or []
                for c in countries:
                    if c not in all_countries:
                        all_countries.append(c)
                if i == 0 and countries:
                    first_author_country = countries[0]
            out[wid] = {
                "first_author_country": first_author_country,
                "all_countries": "; ".join(sorted(all_countries)),
            }
        return out


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        ids = [r["openalex_id"] for r in rows if (r.get("openalex_id") or "").strip()]
        print(f"total rows: {len(rows)}, rows with openalex_id: {len(ids)}")

        country_map = {}
        for start in range(0, len(ids), BATCH_SIZE):
            batch_ids = ids[start:start + BATCH_SIZE]
            result = fetch_batch(batch_ids)
            country_map.update(result)
            if (start // BATCH_SIZE) % 10 == 0:
                print(f"  ...batch {start // BATCH_SIZE + 1}/{(len(ids) - 1) // BATCH_SIZE + 1}, "
                      f"{len(country_map)} resolved so far")
            time.sleep(0.15)

        print(f"\nresolved country data for {len(country_map)}/{len(ids)} ids")

        filled_first = 0
        filled_all = 0
        for r in rows:
            info = country_map.get(r.get("openalex_id", ""), {})
            r["first_author_country"] = info.get("first_author_country", "")
            r["all_countries"] = info.get("all_countries", "")
            if r["first_author_country"]:
                filled_first += 1
            if r["all_countries"]:
                filled_all += 1

        print(f"rows with first_author_country: {filled_first}")
        print(f"rows with all_countries: {filled_all}")

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("wrote_final:", wrote_final)


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: retry_missing_country   (was retry_missing_country.py)
# ============================================================================================================
def step_retry_missing_country():
    import csv
    import json
    import time
    from pathlib import Path

    import requests

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    MAILTO = os.environ.get("OPENALEX_MAILTO", "")
    BASE_URL = "https://api.openalex.org/works"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year",
                  "category", "category_reason", "detected_language",
                  "is_secondary_type", "text_for_embedding",
                  "first_author_country", "all_countries"]


    def fetch_batch(ids, batch_size):
        out = {}
        for start in range(0, len(ids), batch_size):
            chunk = ids[start:start + batch_size]
            filter_val = "openalex_id:" + "|".join(chunk)
            try:
                resp = requests.get(BASE_URL, params={"filter": filter_val, "per-page": len(chunk), "mailto": MAILTO}, timeout=40)
            except requests.RequestException as e:
                print("  [warn] failed:", e)
                continue
            if resp.status_code != 200:
                print("  [warn] HTTP", resp.status_code, resp.text[:200])
                continue
            for work in resp.json().get("results", []):
                wid = work.get("id")
                authorships = work.get("authorships", []) or []
                all_countries = []
                first_author_country = ""
                for i, a in enumerate(authorships):
                    countries = a.get("countries") or []
                    for c in countries:
                        if c not in all_countries:
                            all_countries.append(c)
                    if i == 0 and countries:
                        first_author_country = countries[0]
                out[wid] = {
                    "first_author_country": first_author_country,
                    "all_countries": "; ".join(sorted(all_countries)),
                }
            time.sleep(0.3)
        return out


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        missing = [r["openalex_id"] for r in rows
                   if (r.get("openalex_id") or "").strip()
                   and not r.get("first_author_country") and not r.get("all_countries")]
        print(f"rows still missing country data (have openalex_id, no country resolved): {len(missing)}")

        result = fetch_batch(missing, batch_size=10)  # smaller batches this time, less likely to time out
        print(f"resolved on retry: {len(result)}/{len(missing)}")

        filled = 0
        for r in rows:
            info = result.get(r.get("openalex_id", ""))
            if info:
                r["first_author_country"] = info.get("first_author_country", "")
                r["all_countries"] = info.get("all_countries", "")
                filled += 1
        print(f"rows updated: {filled}")

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("wrote_final:", wrote_final)

        total_with_first = sum(1 for r in rows if r.get("first_author_country"))
        total_with_all = sum(1 for r in rows if r.get("all_countries"))
        print(f"\nFinal: first_author_country populated on {total_with_first}/{len(rows)}, all_countries on {total_with_all}/{len(rows)}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: add_country_names   (was add_country_names.py)
# ============================================================================================================
def step_add_country_names():
    """Add human-readable country name columns alongside the existing ISO
alpha-2 codes (first_author_country, all_countries) -- keeping the ISO
codes themselves since Power BI/map visuals expect them natively, and
adding *_name companion columns for readability in Excel."""
    import csv
    import json
    import sys
    from pathlib import Path

    import pycountry

    sys.stdout.reconfigure(encoding="utf-8")

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year",
                  "category", "category_reason", "detected_language",
                  "is_secondary_type", "text_for_embedding",
                  "first_author_country", "all_countries",
                  "first_author_country_name", "all_countries_names"]

    # a few OpenAlex codes that aren't in the standard pycountry ISO-3166 table
    MANUAL_OVERRIDES = {
        "XK": "Kosovo",
    }


    def code_to_name(code):
        if not code:
            return ""
        code = code.strip().upper()
        if code in MANUAL_OVERRIDES:
            return MANUAL_OVERRIDES[code]
        c = pycountry.countries.get(alpha_2=code)
        return c.name if c else code  # fall back to the raw code if unrecognized


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))

        unresolved = set()
        for r in rows:
            fac = (r.get("first_author_country") or "").strip()
            r["first_author_country_name"] = code_to_name(fac)
            if fac and r["first_author_country_name"] == fac:
                unresolved.add(fac)

            all_codes = [c.strip() for c in (r.get("all_countries") or "").split(";") if c.strip()]
            names = [code_to_name(c) for c in all_codes]
            for c, n in zip(all_codes, names):
                if n == c:
                    unresolved.add(c)
            r["all_countries_names"] = "; ".join(names)

        if unresolved:
            print("Codes that didn't resolve to a name (left as raw code):", sorted(unresolved))

        with open(STAGING_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        wrote_final = True
        try:
            with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        except PermissionError as e:
            wrote_final = False
            print(f"[warn] could not write final destination: {e}")
            print(f"Staged at: {STAGING_CSV}")

        print("wrote_final:", wrote_final)
        print("sample:")
        for r in rows[:3]:
            print(" ", r["first_author_country"], "->", r["first_author_country_name"],
                  "|", r["all_countries"], "->", r["all_countries_names"])


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: build_quartile_lookup   (was build_quartile_lookup.py)
# ============================================================================================================
def step_build_quartile_lookup():
    """
Build a venue-name -> SJR best-quartile lookup from the SCImago Journal Rank
mirror published by ikashnitsky/sjrdata on GitHub (a public re-publication of
scimagojr.com data; the site itself blocks direct scraping via Cloudflare).

Source parquet: data-raw/sjr-journal/sjr_journals-2026.parquet
(one row per journal per year, 1999-2025ish, columns include title, year,
sjr_best_quartile, categories).

For each journal we keep the MOST RECENT year's quartile as its "current" rank.
Output: sjr_quartile_lookup.json  { normalized_title: {"quartile": "Q1", "year": 2024, "title": "..."} }
"""
    import json
    import re
    from pathlib import Path
    import pyarrow.parquet as pq

    HERE = (Path(__file__).resolve().parents[1] / "data")
    LIT_REVIEW_DIR = Path(__file__).resolve().parents[1] / "data"
    PARQUET = HERE / "sjr2026.parquet"
    OUT = LIT_REVIEW_DIR / "sjr_quartile_lookup.json"

    def normalize(name: str) -> str:
        name = name.lower()
        name = re.sub(r"[^a-z0-9 ]", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name

    def main():
        table = pq.read_table(PARQUET, columns=["title", "year", "sjr_best_quartile"])
        titles = table.column("title").to_pylist()
        years = table.column("year").to_pylist()
        quarts = table.column("sjr_best_quartile").to_pylist()

        best = {}  # normalized -> (year, quartile, original_title)
        for t, y, q in zip(titles, years, quarts):
            if not t or not q or y is None:
                continue
            key = normalize(t)
            if not key:
                continue
            prev = best.get(key)
            if prev is None or y > prev[0]:
                best[key] = (y, q, t)

        lookup = {k: {"quartile": v[1], "year": int(v[0]), "title": v[2]} for k, v in best.items()}
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(lookup, f, ensure_ascii=False)

        print(f"Unique journals in lookup: {len(lookup)}")
        from collections import Counter
        print(Counter(v["quartile"] for v in lookup.values()))
        print(f"Written to {OUT}")

    if __name__ == "__main__":
        main()


STEPS = {"check_duplicates": step_check_duplicates, "apply_dedup_and_cleanup": step_apply_dedup_and_cleanup, "strip_html_tags": step_strip_html_tags, "clean_text_and_format": step_clean_text_and_format, "enrich_fields": step_enrich_fields, "enrich_country": step_enrich_country, "retry_missing_country": step_retry_missing_country, "add_country_names": step_add_country_names, "build_quartile_lookup": step_build_quartile_lookup}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

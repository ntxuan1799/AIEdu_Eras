"""Stage 3: rule-based track classifier and application-target classifier.

One file, one function per step. Run a step by name:
  python 03_classification.py <step> [arguments of that step]

Steps:
  classify_rule_based          Rule-based first pass for the 3-way classification, using OpenAlex's own  (was classify_rule_based.py)
  finalize_classification      Final consolidation pass:  (was finalize_classification.py)
  classify_target              Classify each paper's "target object" (who/what the proposed system or  (was classify_target.py)
  assign_target_labels           (was assign_target_labels.py)
"""
import sys


# ============================================================================================================
# STEP: classify_rule_based   (was classify_rule_based.py)
# ============================================================================================================
def step_classify_rule_based():
    """
Rule-based first pass for the 3-way classification, using OpenAlex's own
curated `concepts` taxonomy (100% populated across the corpus) as the primary
signal, with a raw-text keyword check as a cross-check to catch cases the
concept tagger may have missed.

Categories (as confirmed with the user):
  - "AI in Education"          -- ML/AI methods applied to teaching/learning
  - "Technology in Education"  -- non-AI edtech (multimedia, internet-based
                                   learning, LMS, VR/AR, etc.)
  - "Education"                -- pedagogy/curriculum/policy, no notable tech angle
  - "Off-topic"                -- doesn't look education-related at all (this
    is the 485-row false-positive-keyword-search group found earlier; forcing
    these into one of the 3 real categories would misrepresent them)

Priority when multiple signals fire: AI > Technology > Education, since an
AI-in-education paper is *also* inherently a technology-in-education paper,
but the more specific label is more informative.

Any row where the concept-based signal and the raw-text signal disagree, or
where too little signal exists to be confident, is marked NEEDS_LLM_REVIEW
instead of being force-assigned -- those get a manual/LLM read rather than a
guessed label.
"""
    import csv
    import re
    import sys
    from collections import Counter
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")

    # Split out "deep learning" and bare "intelligent" as ambiguous/homonym-risk:
    # in an *educational* context "deep learning" very often means the pedagogical
    # deep-vs-surface-learning approach (Marton & Saljo), not the ML technique --
    # confirmed by manual sampling of the corpus (e.g. "Is there deep learning on
    # Mars? STEAM education..." has zero AI/ML concepts, it's about inquiry-based
    # pedagogy). Only trust "deep learning" as an AI signal when corroborated by
    # an actual AI/ML concept tag from OpenAlex.
    STRONG_AI_PAT = re.compile(
        r"artificial intelligen|machine learning|\bml\b|neural network|"
        r"natural language process|computer vision|chatbot|chatgpt|intelligent tutor|"
        r"reinforcement learning|genetic algorithm|fuzzy (logic|inference)|"
        r"expert system|generative ai|\bgenai\b|large language model|\bllms?\b|"
        r"computational intelligence|support vector machine|convolutional|"
        r"recurrent neural|adversarial network|knowledge tracing|automated essay",
        re.I,
    )
    AMBIGUOUS_AI_PAT = re.compile(r"deep learning", re.I)
    # concept tags are curated by OpenAlex's own classifier and don't share the
    # text homonym problem -- "Deep learning" as a *concept* reliably means the
    # ML technique, so it's safe to trust directly from concepts.
    AI_PAT = re.compile(STRONG_AI_PAT.pattern + r"|deep learning", re.I)
    TECH_PAT = re.compile(
        r"educational technology|e-learning|\be-learning\b|multimedia|"
        r"human.computer interaction|world wide web|\binternet\b|distance educat|"
        r"virtual reality|augmented reality|mobile learning|blended learning|"
        r"learning management system|digital literacy|\bict\b|information technology|"
        r"online learning|\bmooc|instructional technology|educational software|"
        r"learning analytics|serious game|gamification|simulation.based learning",
        re.I,
    )
    EDU_STEMS = ["educat", "learn", "teach", "pedagog", "student", "curricul",
                 "classroom", "school", "tutor", "instruct"]


    def edu_related(blob):
        return any(s in blob for s in EDU_STEMS)


    def classify_row(r):
        concepts = (r.get("concepts") or "")
        title = (r.get("title") or "")
        abstract = (r.get("abstract") or "")
        concept_blob = concepts.lower()
        text_blob = (title + " " + abstract).lower()
        full_blob = concept_blob + " " + text_blob

        # manually-curated foundational papers (Turing, Dartmouth proposal, Bloom's
        # Taxonomy, Skinner's Teaching Machines, etc.) were deliberately added to
        # this corpus and are tagged accordingly -- some (Turing, Dartmouth, Logic
        # Theory Machine) legitimately lack an "educat/learn/teach" stem since they
        # predate "AI in education" as a field, but they're foundational AI lineage,
        # not off-topic keyword-search noise -- so they're exempted from the
        # off-topic rejection. They still fall through to the normal AI/Tech/
        # Education logic below based on actual content, since not all of them
        # (e.g. Bloom's Taxonomy) are actually about AI.
        is_curated_foundational = (r.get("tag") == "Foundational"
                                    or (r.get("matched_keyword") or "").strip() == "manual_addition")

        if not is_curated_foundational and not edu_related(full_blob):
            return "Off-topic", "no education stem in title/abstract/concepts"

        # concept tags don't have the text homonym problem -- trust them fully
        ai_in_concepts = bool(AI_PAT.search(concept_blob))
        tech_in_concepts = bool(TECH_PAT.search(concept_blob))

        # text: unambiguous AI terms are trusted directly; "deep learning" alone
        # in the text is NOT trusted unless corroborated by a concept tag
        strong_ai_in_text = bool(STRONG_AI_PAT.search(text_blob))
        only_ambiguous_ai_in_text = (not strong_ai_in_text
                                      and bool(AMBIGUOUS_AI_PAT.search(text_blob)))
        tech_in_text = bool(TECH_PAT.search(text_blob))

        if ai_in_concepts or strong_ai_in_text:
            return "AI in Education", "unambiguous AI concept or keyword present"

        if only_ambiguous_ai_in_text and not tech_in_concepts and not tech_in_text:
            return "NEEDS_LLM_REVIEW", "'deep learning' in text only, no AI concept/other AI term -- could be the pedagogical (deep vs surface learning) sense, needs a read"

        if tech_in_concepts or tech_in_text:
            return "Technology in Education", "edtech concept or keyword present, no AI signal"
        return "Education", "education-related, no AI/tech signal"


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        results = Counter()
        for r in rows:
            label, reason = classify_row(r)
            r["_rule_category"] = label
            r["_rule_reason"] = reason
            results[label] += 1

        print("=== Rule-based classification counts ===")
        for label, n in results.most_common():
            print(f"  {label}: {n} ({n/len(rows)*100:.1f}%)")

        review = [r for r in rows if r["_rule_category"] == "NEEDS_LLM_REVIEW"]
        print(f"\nRows needing LLM review: {len(review)}")

        with open(HERE / "rule_classified_rows.csv", "w", encoding="utf-8", newline="") as f:
            fieldnames = list(rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWritten (with _rule_category/_rule_reason columns) to {HERE / 'rule_classified_rows.csv'}")

        with open(HERE / "needs_llm_review.csv", "w", encoding="utf-8", newline="") as f:
            fieldnames = ["openalex_id", "title", "abstract", "concepts", "matched_keyword"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in review:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
        print(f"Ambiguous rows written to {HERE / 'needs_llm_review.csv'} for manual/LLM read")

        print("\n=== Sample: 8 rows per category ===")
        for label in ["AI in Education", "Technology in Education", "Education", "Off-topic"]:
            print(f"\n--- {label} ---")
            samples = [r for r in rows if r["_rule_category"] == label][:8]
            for r in samples:
                print(f"   {r['title'][:75]}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: finalize_classification   (was finalize_classification.py)
# ============================================================================================================
def step_finalize_classification():
    """
Final consolidation pass:
  1. Apply the 17 manually-reviewed judgments (the "deep learning" pedagogical-
     vs-ML homonym cases) on top of the rule-based pass.
  2. Add supporting preprocessing columns decided from the earlier audit:
       - detected_language (langdetect on abstract, fallback to title) --
         informational flag, nothing removed (only 15/6048 looked non-English)
       - is_secondary_type -- True for book-review/editorial/paratext/other/
         dataset/data-paper (methodology flag for PRISMA-style screening, not
         a deletion)
       - text_for_embedding -- title + ". " + abstract, truncated to 4000
         chars (needed for the classification/clustering step; abstracts
         themselves are left untouched, several are legitimately >8000 chars
         of real narrative-review text, not corruption)
  3. Blanks the one remaining byline/credential-list "abstract"
     (Straker, Howard O. MPH, PA-C; ...).
  4. Writes the final category column as `category`.
"""
    import csv
    import json
    import re
    import sys
    from pathlib import Path

    import langdetect
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0  # deterministic

    sys.stdout.reconfigure(encoding="utf-8")

    LIT_DIR = Path(__file__).resolve().parents[1] / "data"
    CSV_PATH = LIT_DIR / "aied_papers.csv"
    JSON_PATH = LIT_DIR / "aied_papers.json"
    HERE = (Path(__file__).resolve().parents[1] / "data")
    RULE_CLASSIFIED = HERE / "rule_classified_rows.csv"
    STAGING_CSV = HERE / "aied_papers.csv"

    FIELDNAMES = ["openalex_id", "doi", "title", "year", "first_author", "all_authors",
                  "venue", "type", "cited_by_count", "concepts", "matched_keyword",
                  "abstract", "tag", "sjr_quartile", "sjr_quartile_year",
                  "category", "category_reason", "detected_language",
                  "is_secondary_type", "text_for_embedding"]

    SECONDARY_TYPES = {"book-review", "editorial", "paratext", "other", "dataset", "data-paper"}

    # manual review decisions for the 17 NEEDS_LLM_REVIEW rows -- "deep learning"
    # in text only, no AI concept tag. Read title+abstract+concepts for each and
    # judged: is this the ML technique, or the pedagogical deep-vs-surface
    # learning approach (Marton & Saljo)? Only 3 of 17 are genuinely about a real
    # ML/AI system; the rest are education-research papers about learning
    # approaches that happen to use the same English phrase.
    MANUAL_REVIEW_DECISIONS = {
        "https://openalex.org/W2162548274": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1990460756": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1993319826": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1969714245": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1987054541": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W46445832": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2076789208": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1974385014": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W1990520431": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2301955060": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2465776089": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2772887646": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2990410601": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W3087853283": ("Education", "manual review: pedagogical deep-vs-surface learning approach, not ML"),
        "https://openalex.org/W2736800185": ("AI in Education", "manual review: explicitly discusses AI/machine simulation of intelligence (quotes McCarthy & Minsky), automation of education"),
        "https://openalex.org/W4210523015": ("AI in Education", "manual review: real deep-learning-based platform (companion paper to W4205639280 has quantified model accuracy), not the pedagogical term"),
        "https://openalex.org/W4205639280": ("AI in Education", "manual review: explicit 'Deep Learning-Based Innovation Path Optimization Methodology' with quantified model accuracy (98.34%), a real ML system"),
    }

    BYLINE_JUNK_ABSTRACT_PREFIX = "Straker, Howard O. MPH, PA-C"


    def detect_lang(r):
        text = (r.get("abstract") or "").strip() or (r.get("title") or "").strip()
        if len(text) < 20:
            return ""
        try:
            return langdetect.detect(text)
        except Exception:
            return ""


    def main():
        rows = list(csv.DictReader(open(RULE_CLASSIFIED, encoding="utf-8", newline="")))

        review_applied = 0
        for r in rows:
            oid = r.get("openalex_id", "")
            if r.get("_rule_category") == "NEEDS_LLM_REVIEW":
                if oid in MANUAL_REVIEW_DECISIONS:
                    cat, reason = MANUAL_REVIEW_DECISIONS[oid]
                    r["category"] = cat
                    r["category_reason"] = reason
                    review_applied += 1
                else:
                    r["category"] = "Education"
                    r["category_reason"] = "unresolved review case, defaulted to Education"
            else:
                r["category"] = r["_rule_category"]
                r["category_reason"] = r["_rule_reason"]
            del r["_rule_category"]
            del r["_rule_reason"]

        print(f"Manual review decisions applied: {review_applied}/17")

        lang_counts = {}
        for r in rows:
            if r.get("abstract", "").startswith(BYLINE_JUNK_ABSTRACT_PREFIX):
                r["abstract"] = ""
            lang = detect_lang(r)
            r["detected_language"] = lang
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            r["is_secondary_type"] = "True" if r.get("type") in SECONDARY_TYPES else "False"
            title = (r.get("title") or "").strip()
            abstract = (r.get("abstract") or "").strip()
            combined = (title + ". " + abstract).strip(". ").strip()
            r["text_for_embedding"] = combined[:4000]

        print("\ndetected_language distribution:", sorted(lang_counts.items(), key=lambda x: -x[1])[:10])

        from collections import Counter
        print("\nFinal category distribution:")
        for cat, n in Counter(r["category"] for r in rows).most_common():
            print(f"  {cat}: {n} ({n/len(rows)*100:.1f}%)")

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
# STEP: classify_target   (was classify_target.py)
# ============================================================================================================
def step_classify_target():
    """
Classify each paper's "target object" (who/what the proposed system or
research is aimed at) via embedding-similarity zero-shot classification:
embed a short descriptive anchor sentence per candidate target category with
the same sentence-transformer used for the semantic map, embed each paper's
title+abstract the same way, and assign each paper to its nearest anchor by
cosine similarity. A model-based method (not hand-written keyword rules),
with a similarity floor below which a paper falls back to "General /
Unspecified" rather than being forced into a weak match.
"""
    import csv
    import json
    import sys
    from pathlib import Path

    import numpy as np
    from sentence_transformers import SentenceTransformer

    sys.stdout.reconfigure(encoding="utf-8")

    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aied_papers.csv"
    HERE = (Path(__file__).resolve().parents[1] / "data")

    TARGET_ANCHORS = {
        "Personalized & Individual Learning": "Personalized and adaptive learning for an individual student, tailoring content, pace, and recommendations to that learner's own needs, knowledge, and progress.",
        "Teaching & Instructor Support": "Support for teachers and instructors: teacher training, professional development, lesson planning assistance, and tools that help educators teach more effectively.",
        "Assessment & Feedback": "Automated assessment, grading, and feedback on student work, including essay scoring, formative feedback, and evaluation of student performance.",
        "Collaborative & Peer Learning": "Collaborative and peer learning among groups of students, group work, peer assessment, and cooperative or social learning activities.",
        "Curriculum & Content Design": "Curriculum design, instructional content creation, course material generation, and instructional design for a subject or program.",
        "Institutional & Administrative Management": "Institutional and administrative management of schools or universities: policy, academic administration, enrollment, and organizational decision-making.",
        "Special & Inclusive Education": "Special education and inclusive education for students with disabilities, learning difficulties, or diverse accessibility needs.",
        "General / Unspecified": "General discussion of education, technology, or artificial intelligence without focusing on any specific learner, teacher, or institutional target.",
    }

    SIM_FLOOR = 0.20  # below this, even the "best" anchor match is too weak to trust


    def main():
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        hq = [r for r in rows if r.get("sjr_quartile") in ("Q1", "Q2") and r.get("category") != "Off-topic" and r.get("openalex_id")]
        print(f"classifying {len(hq)} papers...")

        model = SentenceTransformer("all-MiniLM-L6-v2")

        anchor_names = list(TARGET_ANCHORS.keys())
        anchor_embs = model.encode(list(TARGET_ANCHORS.values()), normalize_embeddings=True)

        texts = []
        for r in hq:
            t = (r.get("title") or "").strip()
            a = (r.get("abstract") or "").strip()[:600]
            texts.append((t + ". " + a).strip(". "))

        paper_embs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

        sims = paper_embs @ anchor_embs.T  # cosine sim since both normalized
        best_idx = sims.argmax(axis=1)
        best_sim = sims.max(axis=1)

        target_by_id = {}
        counts = {}
        for r, idx, sim in zip(hq, best_idx, best_sim):
            name = anchor_names[idx] if sim >= SIM_FLOOR else "General / Unspecified"
            target_by_id[r["openalex_id"]] = name
            counts[name] = counts.get(name, 0) + 1

        print("\nDistribution:")
        for name, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {n:5d}  {name}")

        # samples per category for verification
        print("\n=== Samples per category (top 6 by similarity) ===")
        for i, name in enumerate(anchor_names + ["General / Unspecified"]):
            idxs = [j for j, (r, idx, sim) in enumerate(zip(hq, best_idx, best_sim))
                    if (anchor_names[idx] if sim >= SIM_FLOOR else "General / Unspecified") == name]
            idxs_sorted = sorted(idxs, key=lambda j: -best_sim[j])[:6]
            print(f"\n--- {name} (n={len(idxs)}) ---")
            for j in idxs_sorted:
                print(f"  sim={best_sim[j]:.3f}  {hq[j]['title'][:80]}")

        with open(HERE / "target_by_id.json", "w", encoding="utf-8") as f:
            json.dump(target_by_id, f, ensure_ascii=False)
        print(f"\nwritten target_by_id.json ({len(target_by_id)} entries)")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: assign_target_labels   (was assign_target_labels.py)
# ============================================================================================================
def step_assign_target_labels():
    import json
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")
    target_by_id = json.loads((HERE / "target_by_id.json").read_text(encoding="utf-8"))

    data = json.loads((HERE / "semantic_map_data.json").read_text(encoding="utf-8"))
    missing_map = 0
    for d in data:
        t = target_by_id.get(d["id"])
        if t is None:
            missing_map += 1
            t = "General / Unspecified"
        d["target"] = t
    with open(HERE / "semantic_map_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    net = json.loads((HERE / "citation_network_data.json").read_text(encoding="utf-8"))
    missing_net = 0
    for n in net["nodes"]:
        t = target_by_id.get(n["id"])
        if t is None:
            missing_net += 1
            t = "General / Unspecified"
        n["target"] = t
    with open(HERE / "citation_network_data.json", "w", encoding="utf-8") as f:
        json.dump(net, f, ensure_ascii=False)

    print(f"semantic map: {len(data)} rows, {missing_map} missing a target match")
    print(f"citation network: {len(net['nodes'])} nodes, {missing_net} missing a target match")


STEPS = {"classify_rule_based": step_classify_rule_based, "finalize_classification": step_finalize_classification, "classify_target": step_classify_target, "assign_target_labels": step_assign_target_labels}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

"""Stage 5: PDF fetching, Docling text extraction, Qwen3-8B structured extraction.

One file, one function per step. Run a step by name:
  python 05_llm_extraction.py <step> [arguments of that step]

Steps:
  select_extraction_batch      Select a batch of papers from aied_papers.json for the proposal/AI-technique  (was select_extraction_batch.py)
  fetch_pdfs                   Resolve an open-access PDF for each paper in extraction_batch.json and download it.  (was fetch_pdfs.py)
  extract_text_docling         Run Docling over each downloaded PDF, detect sections (Abstract, Introduction,  (was extract_text_docling.py)
  extract_llm                  Run two specialized Qwen3-8B (Ollama) calls per paper:  (was extract_llm.py)
  watch_progress               Live progress monitor for the extraction pipeline. Run this in a separate terminal  (was watch_progress.py)
  apply_extraction_results     Merge llm_extractions.json into aied_papers.json / aied_papers.csv, adding the  (was apply_extraction_results.py)
"""
import os
import sys


# ============================================================================================================
# STEP: select_extraction_batch   (was select_extraction_batch.py)
# ============================================================================================================
def step_select_extraction_batch():
    """
Select a batch of papers from aied_papers.json for the proposal/AI-technique
extraction pipeline (see docs/2026-07-28-proposal-ai-extraction-design.md).

Default eligibility: has a doi, sjr_quartile in {Q1, Q2}, tag != "Foundational".
Papers already recorded in extraction_state.json are skipped so reruns pick up
new/unprocessed papers rather than repeating work.

Writes extraction_batch.json: [{openalex_id, doi, title, abstract}, ...]
"""
    import argparse
    import json
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")
    JSON_PATH = HERE / "aied_papers.json"
    STATE_PATH = HERE / "extraction_state.json"
    BATCH_PATH = HERE / "extraction_batch.json"

    DEFAULT_QUARTILES = {"Q1", "Q2"}


    def load_state():
        if STATE_PATH.exists():
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return {}


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--limit", type=int, default=50)
        ap.add_argument("--quartile", action="append", default=None,
                         help="Repeatable, e.g. --quartile Q1 --quartile Q2 (default: Q1,Q2)")
        ap.add_argument("--tag-exclude", default="Foundational")
        ap.add_argument("--category", default=None, help="Filter to an exact category value")
        args = ap.parse_args()

        quartiles = set(args.quartile) if args.quartile else DEFAULT_QUARTILES

        papers = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        state = load_state()

        # The corpus file is roughly chronological; without this, "the first N eligible
        # papers" ends up being the OLDEST papers (pre-AI-era education research), which
        # never mention any AI technique and never exercise that half of the pipeline.
        # Newest first gives a batch that's actually representative of AI-in-education work.
        papers = sorted(papers, key=lambda p: int(p["year"]) if (p.get("year") or "").isdigit() else -1,
                         reverse=True)

        selected = []
        for p in papers:
            oaid = p.get("openalex_id")
            if not oaid or oaid in state:
                continue
            if not (p.get("doi") or "").strip():
                continue
            if (p.get("sjr_quartile") or "").strip() not in quartiles:
                continue
            if args.tag_exclude and p.get("tag") == args.tag_exclude:
                continue
            if args.category and p.get("category") != args.category:
                continue
            selected.append({
                "openalex_id": oaid,
                "doi": p["doi"].strip(),
                "title": p.get("title", ""),
                "abstract": p.get("abstract", ""),
            })
            if len(selected) >= args.limit:
                break

        BATCH_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Selected {len(selected)} papers -> {BATCH_PATH.name}")
        print(f"(eligible pool excludes {len(state)} already-processed papers tracked in {STATE_PATH.name})")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: fetch_pdfs   (was fetch_pdfs.py)
# ============================================================================================================
def step_fetch_pdfs():
    """
Resolve an open-access PDF for each paper in extraction_batch.json and download it.

Tries Unpaywall first (by DOI), falls back to OpenAlex (by openalex_id). Idempotent:
papers already recorded with a pdf_status in extraction_state.json are skipped, and
files already on disk are not re-downloaded.

Writes/updates extraction_state.json (per-paper: pdf_status, pdf_path, pdf_source).
Appends failures to extraction_errors.log.
"""
    import json
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    import requests

    HERE = (Path(__file__).resolve().parents[1] / "data")
    BATCH_PATH = HERE / "extraction_batch.json"
    STATE_PATH = HERE / "extraction_state.json"
    ERROR_LOG = HERE / "extraction_errors.log"
    PDF_DIR = HERE / "pdfs"

    MAILTO = os.environ.get("OPENALEX_MAILTO", "")
    UNPAYWALL_URL = "https://api.unpaywall.org/v2/{doi}"
    OPENALEX_URL = "https://api.openalex.org/works/{oaid}"
    REQUEST_DELAY_SECONDS = 1.0
    TIMEOUT = 30
    MAX_RETRIES = 2


    def load_state():
        if STATE_PATH.exists():
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return {}


    def save_state(state):
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


    def log_error(msg):
        ts = datetime.now(timezone.utc).isoformat()
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")


    def short_id(openalex_id):
        return openalex_id.rstrip("/").rsplit("/", 1)[-1]


    def get_with_retries(url, params=None):
        last_exc = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = requests.get(url, params=params, timeout=TIMEOUT,
                                     headers={"User-Agent": f"aied-lit-review-extraction/1.0 (mailto:{MAILTO})"})
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(2 * (attempt + 1))
        raise last_exc


    def find_pdf_url_unpaywall(doi):
        resp = get_with_retries(UNPAYWALL_URL.format(doi=doi), params={"email": MAILTO})
        if resp.status_code != 200:
            return None
        data = resp.json()
        loc = data.get("best_oa_location") or {}
        return loc.get("url_for_pdf") or loc.get("url")


    def find_pdf_url_openalex(oaid):
        resp = get_with_retries(OPENALEX_URL.format(oaid=short_id(oaid)), params={"mailto": MAILTO})
        if resp.status_code != 200:
            return None
        data = resp.json()
        best = data.get("best_oa_location") or {}
        if best.get("pdf_url"):
            return best["pdf_url"]
        oa = data.get("open_access") or {}
        return oa.get("oa_url")


    def download_pdf(url, dest_path):
        resp = get_with_retries(url)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}"
        content_type = resp.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not resp.content[:5] == b"%PDF-":
            return False, f"not a PDF (Content-Type: {content_type})"
        dest_path.write_bytes(resp.content)
        return True, None


    def main():
        PDF_DIR.mkdir(exist_ok=True)
        batch = json.loads(BATCH_PATH.read_text(encoding="utf-8"))
        state = load_state()

        counts = {"downloaded": 0, "no_oa_pdf": 0, "download_failed": 0, "skipped": 0}

        for paper in batch:
            oaid = paper["openalex_id"]
            entry = state.setdefault(oaid, {})
            if entry.get("pdf_status"):
                counts["skipped"] += 1
                continue

            dest = PDF_DIR / f"{short_id(oaid)}.pdf"
            if dest.exists():
                entry.update({"pdf_status": "downloaded", "pdf_path": str(dest), "pdf_source": "cached"})
                counts["downloaded"] += 1
                save_state(state)
                continue

            pdf_url, source = None, None
            try:
                pdf_url = find_pdf_url_unpaywall(paper["doi"])
                source = "unpaywall" if pdf_url else None
            except Exception as exc:
                log_error(f"{oaid}: unpaywall lookup failed: {exc}")

            if not pdf_url:
                try:
                    pdf_url = find_pdf_url_openalex(oaid)
                    source = "openalex" if pdf_url else None
                except Exception as exc:
                    log_error(f"{oaid}: openalex lookup failed: {exc}")

            if not pdf_url:
                entry.update({"pdf_status": "no_oa_pdf", "pdf_path": None, "pdf_source": None})
                counts["no_oa_pdf"] += 1
                save_state(state)
                time.sleep(REQUEST_DELAY_SECONDS)
                continue

            try:
                ok, err = download_pdf(pdf_url, dest)
            except Exception as exc:
                ok, err = False, str(exc)

            if ok:
                entry.update({"pdf_status": "downloaded", "pdf_path": str(dest), "pdf_source": source})
                counts["downloaded"] += 1
            else:
                entry.update({"pdf_status": "download_failed", "pdf_path": None, "pdf_source": source})
                counts["download_failed"] += 1
                log_error(f"{oaid}: download failed from {pdf_url}: {err}")

            save_state(state)
            time.sleep(REQUEST_DELAY_SECONDS)

        print(f"downloaded={counts['downloaded']} no_oa_pdf={counts['no_oa_pdf']} "
              f"download_failed={counts['download_failed']} skipped(already processed)={counts['skipped']}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: extract_text_docling   (was extract_text_docling.py)
# ============================================================================================================
def step_extract_text_docling():
    """
Run Docling over each downloaded PDF, detect sections (Abstract, Introduction,
Related Work, Methods, Results, Discussion, Conclusion, Limitations, Future Work,
References), and write per-paper markdown + a section->text/page map.

Requires the isolated pipeline venv (.venv) -- run with:
  .venv/Scripts/python.exe -P extract_text_docling.py

Docling's built-in OCR (do_ocr=True) handles scanned pages; no separate
MinerU/Tesseract fallback is used (see design doc).

Writes/updates extraction_state.json (per-paper: docling_status).
Writes docling_output/{id}.md and docling_output/{id}_sections.json.
Appends failures to extraction_errors.log.
"""
    import json
    import re
    from datetime import datetime, timezone
    from pathlib import Path

    import pypdfium2 as pdfium
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling_core.types.doc import DocItemLabel

    HERE = (Path(__file__).resolve().parents[1] / "data")
    STATE_PATH = HERE / "extraction_state.json"
    ERROR_LOG = HERE / "extraction_errors.log"
    OUT_DIR = HERE / "docling_output"

    # A single journal article is never this long. Unpaywall/OpenAlex occasionally
    # resolve to a whole book, proceedings volume, or repository dump instead of the
    # actual paper -- that mismatch can turn CPU-bound OCR/layout processing into a
    # multi-hour job. Skip anything this large rather than block the batch on it.
    MAX_PAGES = 60

    # Cap actual Docling/OCR processing to the first N pages of every paper, not just
    # oversized ones. Abstract/Introduction/Methods/Results are almost always within
    # this range; this bounds per-paper runtime even for legitimately long papers
    # (References/appendices past this point are skipped, and Discussion/Conclusion/
    # Limitations/Future Work will be missed for longer papers -- a speed/coverage
    # trade-off, not a bug).
    MAX_SCAN_PAGES = 10

    # Ordered so first match wins when a heading text matches multiple patterns.
    SECTION_PATTERNS = [
        ("Abstract", r"^abstract$"),
        ("Related Work", r"^(related work|literature review|background)\b"),
        ("Introduction", r"^introduction$"),
        ("Methods", r"^(method(ology)?|materials and methods|approach|proposed (method|approach|model|system))\b"),
        ("Results", r"^results?\b"),
        ("Discussion", r"^discussion\b"),
        ("Limitations", r"^limitations?\b"),
        ("Future Work", r"^future work\b"),
        ("Conclusion", r"^conclusions?\b"),
        ("References", r"^(references|bibliography)$"),
    ]
    DROP_SECTIONS = {"References"}


    def short_id(openalex_id):
        return openalex_id.rstrip("/").rsplit("/", 1)[-1]


    def log_error(msg):
        ts = datetime.now(timezone.utc).isoformat()
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")


    def load_state():
        if STATE_PATH.exists():
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return {}


    def save_state(state):
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


    def classify_heading(text):
        norm = text.strip().lower()
        norm = re.sub(r"^[\divxlc]+[\.\)]\s*", "", norm)  # strip "1.", "IV.", etc.
        norm = re.sub(r"\s+", " ", norm).strip()
        for name, pattern in SECTION_PATTERNS:
            if re.match(pattern, norm):
                return name
        return None


    def make_converter():
        opts = PdfPipelineOptions()
        opts.do_ocr = True
        return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


    def extract_sections(doc):
        """Returns {section_name: {"text": str, "page": int|None}} in document order."""
        sections = {}
        order = []
        current = "Front Matter"

        for item, _level in doc.iterate_items():
            label = getattr(item, "label", None)
            text = (getattr(item, "text", "") or "").strip()
            if not text:
                continue
            page_no = None
            prov = getattr(item, "prov", None)
            if prov:
                page_no = prov[0].page_no

            if label == DocItemLabel.SECTION_HEADER:
                matched = classify_heading(text)
                if matched:
                    current = matched
                    if current not in sections:
                        sections[current] = {"text": "", "page": page_no}
                        order.append(current)
                    continue
                # Unrecognized heading: keep accumulating into current section.

            if label in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM,
                         DocItemLabel.CAPTION, DocItemLabel.FORMULA):
                if current not in sections:
                    sections[current] = {"text": "", "page": page_no}
                    order.append(current)
                sections[current]["text"] += text + "\n"

        return {name: sections[name] for name in order if name not in DROP_SECTIONS}


    def main():
        state = load_state()
        OUT_DIR.mkdir(exist_ok=True)
        converter = make_converter()

        to_process = [oaid for oaid, entry in state.items()
                      if entry.get("pdf_status") == "downloaded" and not entry.get("docling_status")]

        print(f"{len(to_process)} PDFs to process")
        counts = {"success": 0, "failed": 0, "skipped_too_large": 0}

        for oaid in to_process:
            entry = state[oaid]
            pdf_path = Path(entry["pdf_path"])
            sid = short_id(oaid)

            try:
                num_pages = len(pdfium.PdfDocument(str(pdf_path)))
            except Exception as exc:
                entry["docling_status"] = "failed"
                log_error(f"{oaid}: could not read PDF page count: {exc}")
                counts["failed"] += 1
                save_state(state)
                continue

            if num_pages > MAX_PAGES:
                entry["docling_status"] = "skipped_too_large"
                log_error(f"{oaid}: skipped, {num_pages} pages > MAX_PAGES={MAX_PAGES} "
                          f"(likely a mismatched OA link to a book/proceedings, not the article)")
                counts["skipped_too_large"] += 1
                save_state(state)
                continue

            scan_pages = min(num_pages, MAX_SCAN_PAGES)
            try:
                result = converter.convert(str(pdf_path), page_range=(1, scan_pages))
                doc = result.document
                sections = extract_sections(doc)

                md_path = OUT_DIR / f"{sid}.md"
                md_path.write_text(doc.export_to_markdown(), encoding="utf-8")

                sections_path = OUT_DIR / f"{sid}_sections.json"
                sections_path.write_text(json.dumps(sections, indent=2, ensure_ascii=False), encoding="utf-8")

                entry["docling_status"] = "success"
                entry["docling_sections_path"] = str(sections_path)
                counts["success"] += 1
            except Exception as exc:
                entry["docling_status"] = "failed"
                log_error(f"{oaid}: docling extraction failed: {exc}")
                counts["failed"] += 1

            save_state(state)

        print(f"docling: success={counts['success']} failed={counts['failed']} "
              f"skipped_too_large={counts['skipped_too_large']}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: extract_llm   (was extract_llm.py)
# ============================================================================================================
def step_extract_llm():
    """
Run two specialized Qwen3-8B (Ollama) calls per paper:
  Call A -- proposal extraction (context/problem/gap/aim/questions/methodology/
            dataset/results/limitations/future_work + flat summary)
  Call B -- AI-technique extraction (scans the whole available text)

Uses Ollama's JSON-schema-constrained output (format=<pydantic schema>) so responses
are guaranteed schema-valid. Falls back to title+abstract only when no Docling text
is available. Two failed attempts on either call mark that call's result missing and
move on (a Call B failure does not discard a successful Call A result, or vice versa).

Requires the isolated pipeline venv (.venv) -- run with:
  .venv/Scripts/python.exe -P extract_llm.py

Writes/updates extraction_state.json (per-paper: llm_status).
Writes llm_extractions.json keyed by openalex_id.
Appends failures to extraction_errors.log.
"""
    import json
    import re
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
    from datetime import datetime, timezone
    from pathlib import Path
    from typing import Literal, Optional

    import ollama
    from pydantic import BaseModel, ValidationError

    HERE = (Path(__file__).resolve().parents[1] / "data")
    BATCH_PATH = HERE / "extraction_batch.json"
    STATE_PATH = HERE / "extraction_state.json"
    EXTRACTIONS_PATH = HERE / "llm_extractions.json"
    ERROR_LOG = HERE / "extraction_errors.log"

    MODEL = "qwen3:8b"
    NUM_CTX = 8192
    MAX_PROMPT_CHARS = 20000  # leaves headroom for instructions/schema within NUM_CTX tokens
    MAX_ATTEMPTS = 2
    CALL_TIMEOUT_SECONDS = 120  # hard wall-clock deadline per attempt
    CLIENT = ollama.Client()  # httpx's own read-timeout doesn't reliably bound Ollama
                              # calls (the /api/chat response appears to keep the
                              # connection alive during long generations), so the real
                              # cutoff is enforced with a thread + future.result(timeout=)
                              # in call_llm() below instead of relying on this client.
    MIN_TEXT_CHARS = 100  # below this (e.g. no abstract + no PDF text), skip the LLM call
                           # entirely rather than let it hallucinate from the title alone
    JUNK_TECHNIQUE_NAMES = {"", "none", "n/a", "na", "null", "unknown"}
    # Generic statistics/survey-methodology tools that aren't AI techniques, but that
    # qwen3:8b sometimes sweeps in anyway (belt-and-suspenders alongside the prompt
    # instruction to exclude these).
    NON_AI_STATS_TERMS = {
        "spss", "amos", "amos 26.0", "cronbach's alpha", "cronbach alpha",
        "bartlett's test of sphericity", "bartlett's test", "kmo",
        "kaiser-meyer-olkin (kmo) measure", "kaiser-meyer-olkin",
        "confirmatory factor analysis", "exploratory factor analysis",
        "factor loadings", "standard errors", "p-value", "p-values", "z-value",
        "z-values", "t-test", "independent t-test", "anova", "likert scale",
        "5-point likert scale", "google forms", "tam (technology acceptance model)",
        "technology acceptance model", "utaut (unified theory of acceptance and use of technology)",
        "unified theory of acceptance and use of technology",
    }

    PROPOSAL_SECTION_ORDER = [
        "Abstract", "Introduction", "Related Work", "Methods", "Results",
        "Discussion", "Limitations", "Future Work", "Conclusion",
    ]
    FLAT_PROPOSAL_FIELD_NAMES = [
        "context", "problem", "gap", "aim_objectives", "research_questions",
        "methodology", "results", "limitations", "future_work",
    ]


    # ---------------------------------------------------------------- schemas ---

    class FieldEvidence(BaseModel):
        text: str
        section: str
        page: Optional[int] = None
        confidence: float


    class DatasetInfo(BaseModel):
        name: Optional[str] = None
        size: Optional[str] = None
        domain: Optional[str] = None
        source: Optional[str] = None
        is_public: Optional[bool] = None
        description: Optional[str] = None
        section: str
        page: Optional[int] = None
        confidence: float


    class ProposalFields(BaseModel):
        context: Optional[FieldEvidence] = None
        problem: Optional[FieldEvidence] = None
        gap: Optional[FieldEvidence] = None
        aim_objectives: Optional[FieldEvidence] = None
        research_questions: Optional[FieldEvidence] = None
        methodology: Optional[FieldEvidence] = None
        dataset: Optional[DatasetInfo] = None
        results: Optional[FieldEvidence] = None
        limitations: Optional[FieldEvidence] = None
        future_work: Optional[FieldEvidence] = None
        summary: str


    class TechniqueEvidence(BaseModel):
        technique: str
        category: Literal[
            "Artificial Intelligence", "Machine Learning", "Supervised Learning",
            "Unsupervised Learning", "Deep Learning", "NLP", "Computer Vision",
            "Generative AI", "Model", "Evaluation Metric",
        ]
        role: str
        framework: Optional[str] = None
        is_proposed: bool
        section: str
        page: Optional[int] = None
        confidence: float


    class TechniquesResult(BaseModel):
        techniques: list[TechniqueEvidence]


    PROPOSAL_PROMPT = """You are extracting structured information from an education-AI research paper.
Read ONLY the paper text below and extract each field of the research proposal.

Critical rules:
- Base every field strictly on what the text below actually says. The paper title is
  given for context only -- never use it to guess or infer content that is not
  explicitly present in the text.
- If a field is not clearly discussed in the text, you MUST leave it null. A null
  field is the correct, expected output when the information isn't there -- do not
  fabricate plausible-sounding content to fill it in.
- If the text below is very short (e.g. just a one-line abstract) most fields will
  legitimately be null; that is fine.
- For each non-null field, "section" must be the exact section heading it came from
  (e.g. "Introduction", "Methods"), and "confidence" (0-1) must reflect how directly
  the text states it -- use a low confidence (<0.5) for anything paraphrased or
  uncertain.
- "summary" is required: a concise 2-4 sentence synthesis, but only include claims
  that are grounded in the text. If the text is too thin to summarize meaningfully,
  say so plainly (e.g. "Insufficient text available to summarize this paper.").

Paper title: {title}

Paper text:
{text}
"""

    TECHNIQUES_PROMPT = """You are extracting AI/ML technique mentions from an education-AI research paper.
Read ONLY the paper text below and list every distinct AI technique, model, or
evaluation metric it discusses, including: AI/ML/Deep Learning/Supervised/Unsupervised/
NLP/Computer Vision/Generative AI category tags, named models (e.g. LSTM, Random
Forest, SVM, BERT, Transformer), and AI/ML evaluation metrics (e.g. accuracy,
F1-score, RMSE, AUC, precision, recall).

The paper may be one of two kinds -- both are valid sources of techniques:
- An empirical/applied paper that uses or evaluates specific technique(s) itself.
- A survey/review/bibliometric paper whose whole purpose is discussing techniques
  used across the field (e.g. "A survey of Deep Learning in Educational Data
  Mining"). For these, list the specific techniques it names as being surveyed or
  discussed -- do not return an empty list just because the paper itself didn't run
  the experiments. Use role to say e.g. "technique discussed in this survey" and
  is_proposed=false for all of them (a survey does not propose a technique itself).

Critical rules:
- EXCLUDE general statistics, survey-research, and psychometric tools that are not
  themselves AI/ML: e.g. SPSS, AMOS, Cronbach's alpha, Bartlett's test, KMO,
  Confirmatory/Exploratory Factor Analysis, t-test, ANOVA, p-value, z-value,
  regression coefficients, Likert scales, TAM/UTAUT (these are survey-analysis
  methodology, not AI techniques -- do not include them even though they involve
  statistics/models in the general sense).
- If the text does not mention any AI/ML technique, model, or metric by name, return
  an EMPTY list. Do not force an entry for every category just because the schema
  lists them.
- Never include a placeholder entry (technique="None", "N/A", "Unknown", or similar).
  Every entry's "technique" must be a real, specific name actually stated in the text
  (e.g. "Random Forest", "BERT", "F1-score"), not a category name by itself.
- "role" must be a short specific phrase describing what the technique does in this
  paper (e.g. "primary classification model", "baseline compared against the proposed
  method", "metric used to evaluate model accuracy", "technique discussed in this
  survey") -- never restate is_proposed.
- is_proposed: think about this explicitly for every entry. Set true ONLY for the
  technique(s) that ARE this paper's own novel contribution (e.g. the text says
  "we propose...", "our model...", "the DE-FS algorithm introduced in this study").
  Set false for baselines, comparison methods, metrics, prior work, or anything
  discussed in a survey. Most technique mentions are false -- but if the paper does
  introduce its own named method, you MUST mark that one entry true; do not default
  everything to false out of caution.
- "section" must be the exact section heading it came from. Omit framework if not stated.
  "confidence" (0-1) should be low (<0.5) for anything paraphrased or uncertain.

Paper title: {title}

Paper text:
{text}
"""


    # ------------------------------------------------------------------ i/o ---

    def log_error(msg):
        ts = datetime.now(timezone.utc).isoformat()
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")


    def load_json(path, default):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return default


    def save_state(state):
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


    def save_extractions(extractions):
        EXTRACTIONS_PATH.write_text(json.dumps(extractions, indent=2, ensure_ascii=False), encoding="utf-8")


    # ------------------------------------------------------------ text build ---

    def build_text_for_llm(entry, abstract, section_order):
        """Returns (text, mode, sections) where mode is 'docling' or 'abstract_only'.
    sections is the raw {name: {text, page}} dict (for deterministic page backfill),
    or None in abstract_only mode."""
        sections_path = entry.get("docling_sections_path")
        if entry.get("docling_status") == "success" and sections_path and Path(sections_path).exists():
            sections = json.loads(Path(sections_path).read_text(encoding="utf-8"))
            ordered_names = [n for n in section_order if n in sections] + \
                             [n for n in sections if n not in section_order]
            chunks = []
            budget = MAX_PROMPT_CHARS
            for name in ordered_names:
                data = sections[name]
                block = f"\n## {name}\n{data['text'].strip()}\n"
                if len(block) > budget:
                    block = block[:budget]
                chunks.append(block)
                budget -= len(block)
                if budget <= 0:
                    break
            return "".join(chunks), "docling", sections
        return abstract or "", "abstract_only", None


    def backfill_page(evidence, sections):
        """Overwrite evidence['page'] with the deterministic Docling page for its section,
    and normalize 'section' to the canonical heading, when a match is found."""
        if not evidence or not sections:
            return evidence
        name = re.sub(r"\s*\(.*?\)\s*$", "", (evidence.get("section") or "")).strip()
        match = next((s for s in sections if s.lower() == name.lower()), None)
        if match:
            evidence["section"] = match
            evidence["page"] = sections[match].get("page")
        return evidence


    def clean_techniques(techniques, sections):
        cleaned = []
        for t in techniques:
            name = (t.get("technique") or "").strip()
            if name.lower() in JUNK_TECHNIQUE_NAMES:
                continue
            if name.lower() in NON_AI_STATS_TERMS:
                continue
            if (t.get("confidence") or 0) <= 0.05:
                continue
            backfill_page(t, sections)
            cleaned.append(t)
        return cleaned


    # ------------------------------------------------------------ llm calls ---

    def _run_chat(prompt, schema):
        resp = CLIENT.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            think=False,
            options={"num_ctx": NUM_CTX, "temperature": 0.1},
        )
        return resp["message"]["content"]


    def call_llm(prompt, schema_model):
        schema = schema_model.model_json_schema()
        last_error = None
        for _attempt in range(MAX_ATTEMPTS):
            # A fresh single-use executor per attempt: if the call hangs past the
            # deadline, we abandon it (shutdown(wait=False)) and move on immediately
            # rather than block the batch. Reusing one executor across attempts would
            # mean a single stuck call permanently occupies its only worker slot.
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_run_chat, prompt, schema)
            try:
                content = future.result(timeout=CALL_TIMEOUT_SECONDS)
                return schema_model.model_validate_json(content)
            except FutureTimeoutError:
                last_error = f"exceeded hard {CALL_TIMEOUT_SECONDS}s deadline"
            except (ValidationError, ValueError, KeyError) as exc:
                last_error = exc
            except Exception as exc:  # ollama connection/runtime errors
                last_error = exc
            finally:
                executor.shutdown(wait=False)
        raise RuntimeError(f"LLM call failed after {MAX_ATTEMPTS} attempts: {last_error}")


    def extract_paper(paper, entry):
        title = paper["title"]
        abstract = paper["abstract"]

        proposal_text, mode, sections = build_text_for_llm(entry, abstract, PROPOSAL_SECTION_ORDER)
        techniques_text, _mode2, _sections2 = build_text_for_llm(entry, abstract, [])  # doc order

        if len(proposal_text.strip()) < MIN_TEXT_CHARS:
            return {"proposal": None, "ai_techniques": None, "extraction_mode": "insufficient_text"}

        result = {"proposal": None, "ai_techniques": None, "extraction_mode": mode}

        try:
            proposal = call_llm(PROPOSAL_PROMPT.format(title=title, text=proposal_text), ProposalFields)
            proposal_dict = proposal.model_dump()
            for field in FLAT_PROPOSAL_FIELD_NAMES:
                backfill_page(proposal_dict.get(field), sections)
            backfill_page(proposal_dict.get("dataset"), sections)
            result["proposal"] = proposal_dict
        except Exception as exc:
            log_error(f"{paper['openalex_id']}: proposal extraction failed: {exc}")

        try:
            techniques = call_llm(TECHNIQUES_PROMPT.format(title=title, text=techniques_text), TechniquesResult)
            result["ai_techniques"] = clean_techniques([t.model_dump() for t in techniques.techniques], sections)
        except Exception as exc:
            log_error(f"{paper['openalex_id']}: technique extraction failed: {exc}")

        return result


    # ------------------------------------------------------------------ main ---

    def main():
        batch = load_json(BATCH_PATH, [])
        state = load_json(STATE_PATH, {})
        extractions = load_json(EXTRACTIONS_PATH, {})

        counts = {"success": 0, "partial": 0, "failed": 0, "insufficient_text": 0, "skipped": 0}

        for paper in batch:
            oaid = paper["openalex_id"]
            entry = state.setdefault(oaid, {})
            if entry.get("llm_status"):
                counts["skipped"] += 1
                continue

            result = extract_paper(paper, entry)
            extractions[oaid] = result
            save_extractions(extractions)

            if result["extraction_mode"] == "insufficient_text":
                entry["llm_status"] = "insufficient_text"
                counts["insufficient_text"] += 1
            elif result["proposal"] and result["ai_techniques"] is not None:
                entry["llm_status"] = "success"
                counts["success"] += 1
            elif result["proposal"] or result["ai_techniques"] is not None:
                entry["llm_status"] = "partial"
                counts["partial"] += 1
            else:
                entry["llm_status"] = "failed"
                counts["failed"] += 1

            save_state(state)

        print(f"llm extraction: success={counts['success']} partial={counts['partial']} "
              f"failed={counts['failed']} insufficient_text={counts['insufficient_text']} "
              f"skipped(already processed)={counts['skipped']}")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: watch_progress   (was watch_progress.py)
# ============================================================================================================
def step_watch_progress():
    """
Live progress monitor for the extraction pipeline. Run this in a separate terminal
while fetch_pdfs.py / extract_text_docling.py / extract_llm.py are running elsewhere
-- it only reads state files, it doesn't touch the run itself.

Usage (from the scratchpad directory):
  python -P watch_progress.py            # refresh every 15s until the batch is done
  python -P watch_progress.py --once     # print current status once and exit
  python -P watch_progress.py --interval 5

Ctrl+C to stop watching at any time -- this never affects the actual pipeline run.
"""
    import argparse
    import json
    import time
    from collections import Counter
    from datetime import datetime
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")
    BATCH_PATH = HERE / "extraction_batch.json"
    STATE_PATH = HERE / "extraction_state.json"
    EXTRACTIONS_PATH = HERE / "llm_extractions.json"


    def load_json(path, default):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return default


    def print_status():
        batch = load_json(BATCH_PATH, [])
        state = load_json(STATE_PATH, {})
        extractions = load_json(EXTRACTIONS_PATH, {})

        batch_ids = [p["openalex_id"] for p in batch]
        total = len(batch_ids)

        pdf_counts = Counter(state.get(oaid, {}).get("pdf_status") for oaid in batch_ids)
        docling_counts = Counter(state.get(oaid, {}).get("docling_status") for oaid in batch_ids)
        llm_counts = Counter(state.get(oaid, {}).get("llm_status") for oaid in batch_ids)
        llm_done = sum(v for k, v in llm_counts.items() if k is not None)

        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{ts}] batch size: {total}")
        print(f"  pdf fetch:  {dict(pdf_counts)}")
        print(f"  docling:    {dict(docling_counts)}")
        print(f"  llm:        {dict(llm_counts)}  ({llm_done}/{total} done)")
        print(f"  llm_extractions.json entries: {len(extractions)}")

        return llm_done, total


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--interval", type=float, default=15)
        ap.add_argument("--once", action="store_true")
        args = ap.parse_args()

        if args.once:
            print_status()
            return

        print("Watching progress -- Ctrl+C to stop (does not affect the running pipeline).")
        try:
            while True:
                done, total = print_status()
                if total and done >= total:
                    print("\nAll papers in the batch have an llm_status. Run is finished (or all attempts exhausted).")
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped watching.")


    if __name__ == "__main__":
        main()


# ============================================================================================================
# STEP: apply_extraction_results   (was apply_extraction_results.py)
# ============================================================================================================
def step_apply_extraction_results():
    """
Merge llm_extractions.json into aied_papers.json / aied_papers.csv, adding the
proposal/AI-technique columns for processed rows only. Backs up both files first
(timestamped, matching the existing .bak_YYYYMMDD convention).

New columns added (see docs/2026-07-28-proposal-ai-extraction-design.md):
  proposal, proposal_context, proposal_problem, proposal_gap, proposal_aim_objectives,
  proposal_research_questions, proposal_methodology, proposal_results,
  proposal_limitations, proposal_future_work,
  dataset_name, dataset_size, dataset_domain, dataset_source, dataset_is_public,
  dataset_description,
  proposal_detail_json, ai_technology, ai_technology_main, ai_techniques_json,
  extraction_status, extraction_model, extraction_date
"""
    import csv
    import json
    from datetime import date
    from pathlib import Path

    HERE = (Path(__file__).resolve().parents[1] / "data")
    JSON_PATH = HERE / "aied_papers.json"
    CSV_PATH = HERE / "aied_papers.csv"
    EXTRACTIONS_PATH = HERE / "llm_extractions.json"
    MODEL_NAME = "qwen3:8b"

    FLAT_PROPOSAL_FIELDS = [
        "context", "problem", "gap", "aim_objectives", "research_questions",
        "methodology", "results", "limitations", "future_work",
    ]
    NEW_COLUMNS = (
        ["proposal"] + [f"proposal_{f}" for f in FLAT_PROPOSAL_FIELDS] +
        ["dataset_name", "dataset_size", "dataset_domain", "dataset_source",
         "dataset_is_public", "dataset_description"] +
        ["proposal_detail_json", "ai_technology", "ai_technology_main", "ai_techniques_json",
         "extraction_status", "extraction_model", "extraction_date"]
    )


    def field_text(field_evidence):
        return (field_evidence or {}).get("text", "") if field_evidence else ""


    def derive_status(result):
        if result.get("extraction_mode") == "insufficient_text":
            return "insufficient_text"
        if not result.get("proposal") and result.get("ai_techniques") is None:
            return "llm_failed"
        if result.get("extraction_mode") == "abstract_only":
            return "abstract_only"
        if result.get("proposal") and result.get("ai_techniques") is not None:
            return "success"
        return "partial"


    def build_row_updates(result, today):
        proposal = result.get("proposal") or {}
        techniques = result.get("ai_techniques") or []
        dataset = proposal.get("dataset") or {}

        all_names = sorted({t["technique"] for t in techniques})
        main_names = sorted({t["technique"] for t in techniques if t.get("is_proposed")})

        updates = {"proposal": proposal.get("summary", "")}
        for f in FLAT_PROPOSAL_FIELDS:
            updates[f"proposal_{f}"] = field_text(proposal.get(f))

        updates["dataset_name"] = dataset.get("name") or ""
        updates["dataset_size"] = dataset.get("size") or ""
        updates["dataset_domain"] = dataset.get("domain") or ""
        updates["dataset_source"] = dataset.get("source") or ""
        is_public = dataset.get("is_public")
        updates["dataset_is_public"] = "" if is_public is None else str(is_public)
        updates["dataset_description"] = dataset.get("description") or ""

        updates["proposal_detail_json"] = json.dumps(proposal, ensure_ascii=False)
        updates["ai_technology"] = ", ".join(all_names)
        updates["ai_technology_main"] = ", ".join(main_names)
        updates["ai_techniques_json"] = json.dumps(techniques, ensure_ascii=False)
        updates["extraction_status"] = derive_status(result)
        updates["extraction_model"] = MODEL_NAME
        updates["extraction_date"] = today
        return updates


    def backup(path):
        if not path.exists():
            return
        ts = date.today().strftime("%Y%m%d")
        backup_path = path.with_name(f"{path.name}.bak_{ts}")
        if not backup_path.exists():
            backup_path.write_bytes(path.read_bytes())


    def main():
        extractions = json.loads(EXTRACTIONS_PATH.read_text(encoding="utf-8"))
        today = date.today().isoformat()

        backup(JSON_PATH)
        backup(CSV_PATH)

        # --- JSON ---
        papers = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        updated = 0
        for p in papers:
            oaid = p.get("openalex_id")
            if oaid in extractions:
                p.update(build_row_updates(extractions[oaid], today))
                updated += 1
            else:
                for col in NEW_COLUMNS:
                    p.setdefault(col, "")
        JSON_PATH.write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- CSV ---
        rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8", newline="")))
        fieldnames = list(rows[0].keys())
        for col in NEW_COLUMNS:
            if col not in fieldnames:
                fieldnames.append(col)

        for r in rows:
            oaid = r.get("openalex_id")
            if oaid in extractions:
                r.update(build_row_updates(extractions[oaid], today))
            else:
                for col in NEW_COLUMNS:
                    r.setdefault(col, "")

        with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Updated {updated} rows in {JSON_PATH.name} and {CSV_PATH.name}")

        # --- summary ---
        status_counts = {}
        technique_counts = []
        for result in extractions.values():
            status = derive_status(result)
            status_counts[status] = status_counts.get(status, 0) + 1
            technique_counts.append(len(result.get("ai_techniques") or []))

        print("\nExtraction status summary:")
        for status, n in sorted(status_counts.items()):
            print(f"  {status}: {n}")
        if technique_counts:
            avg = sum(technique_counts) / len(technique_counts)
            print(f"\nAverage techniques found per paper: {avg:.1f}")


    if __name__ == "__main__":
        main()


STEPS = {"select_extraction_batch": step_select_extraction_batch, "fetch_pdfs": step_fetch_pdfs, "extract_text_docling": step_extract_text_docling, "extract_llm": step_extract_llm, "watch_progress": step_watch_progress, "apply_extraction_results": step_apply_extraction_results}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit("usage: python " + sys.argv[0] + " <step>\nsteps: " + ", ".join(STEPS))
    step = sys.argv[1]
    sys.argv = [sys.argv[0] + ' ' + step] + sys.argv[2:]
    STEPS[step]()

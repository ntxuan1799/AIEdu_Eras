# Artificial intelligence and the purpose of education: A scoping review from programmed instruction to generative AI (1950–2025)

Code, data and figures for this scoping review of research on artificial intelligence in education from 1950 to 2025. The review divides the field into a Conceptual Foundations period and six eras.

The review retrieved 6,112 records from OpenAlex and added 13 foundational works by hand (6,125 in all). De-duplication left 6,048. Relevance screening then removed 485 records with no education term, leaving 5,563. Keeping only studies in SJR Q1 or Q2 venues gave the 3,268 included studies. `data/prisma_counts.csv` lists each stage.

## Interactive dashboard

The dashboard is a single file, `docs/index.html`. Download it and open it in a browser. You can filter the included studies by era, track, topic cluster, application target and country, explore the semantic map and the citation network, and download the milestones timeline as a PNG. It loads the Plotly charting library from cdn.plot.ly, so it needs an internet connection.

## Eras

| Era | Name | Years |
|---|---|---|
| – | Conceptual Foundations | 1950–1965 |
| 1 | Computer-Assisted Instruction | 1965–1975 |
| 2 | Intelligent Tutoring Systems | 1975–1995 |
| 3 | Adaptive and Web-Based Learning | 1995–2010 |
| 4 | Learning Analytics and Data Mining | 2010–2015 |
| 5 | Deep Learning and Multimodal AI in Education | 2015–2022 |
| 6 | Generative AI and Agentic Learning | 2022–2025 |

Adjacent periods share their boundary year, and a study from a boundary year counts in the era that begins that year: a 1965 study belongs to Era 1. The data files use the names above. The milestones figure shortens two of them ("&" for "and", "AIEd" for "AI in Education") to fit.

## Repository layout

| Path | Contents |
|---|---|
| `docs/index.html` | The interactive dashboard (served by GitHub Pages). |
| `data/search_phrases.csv` | The 35 search phrases of the three searches (34 unique: "computer assisted instruction" is in two), with the years searched and the records each phrase contributed at every stage. For the foundational search it gives the works selected by hand from each phrase's results. |
| `data/included_studies.csv` | The 3,268 included studies (see the data dictionary below). |
| `data/excluded_records.csv` | The 2,780 de-duplicated records that were screened out, with the reason. |
| `data/milestones.csv` | The 65 milestone works that define the eras: lane, year, short name and source. The lanes are the three timelines of Fig. 7: Advancement in Computing & the Internet (16 works), Integration of AI into Education (28) and Impact of AI on Education (21). |
| `data/prisma_counts.csv` | Record counts at each stage of the PRISMA flow. |
| `code/pipeline/` | The pipeline, one file per stage. |
| `code/analysis/` | Analysis scripts for the figures, tables, the milestone check of the background flag, and the dashboard. |
| `code/prompts/` | The prompts for the LLM extraction, and the anchor sentences for the application-target classifier. |
| `outputs/figures/` | The seven figures in the paper as PDF (the files submitted with the paper) and PNG, with the data behind Figs. 3–6 in `source_data/`. Fig. 1 is `fig_purposes_research_questions` (the purposes of education and the research questions), Fig. 2 `prisma_2020_flow_diagram`, Fig. 3 `fig_trend`, Fig. 4 `fig_semantic_map`, Fig. 5 `fig_cluster_era`, Fig. 6 `fig_targets_era` and Fig. 7 `fig_milestones_timeline`. Figs. 1 and 2 also come as `.drawio` sources (open them at app.diagrams.net); Fig. 7 is drawn by the dashboard (`docs/index.html`) from `data/milestones.csv`. |
| `outputs/tables/` | The data behind each table in the paper, as CSV: `tab_track_era` (included studies by era and track), `tab_countries` (most frequent countries), `tab_cluster_profile` (topic clusters, their sizes, keywords and most-cited studies), `tab_application_targets` (application targets), `tab_topic_params` (parameters of the semantic mapping and topic discovery) and `tab_cluster_robustness` (stability of the clusters under other HDBSCAN settings). The search-phrase table is `data/search_phrases.csv`; the era definitions are in the table above. |
| `supplementary/PRISMA-ScR_checklist.pdf` | The completed PRISMA-ScR checklist (Tricco et al., 2018). |

## Data dictionary: `included_studies.csv`

| Column | Meaning |
|---|---|
| `openalex_id`, `doi` | Identifiers. Two foundational works have no OpenAlex ID, and some records have no DOI. DOIs are given as https://doi.org/ links. |
| `title`, `year`, `first_author`, `venue`, `type` | Bibliographic metadata from OpenAlex. One study (Fraser, 1998, https://doi.org/10.1023/a:1009932514731) had no title in OpenAlex when the records were retrieved, so the analysis used it without one; its title here is the one OpenAlex gives now. |
| `track` | AI in Education, Education, or Technology in Education, from the rule-based classifier. |
| `era`, `era_period` | Era and its years (see the table above). |
| `topic_cluster` | Topic cluster from sentence embeddings, UMAP and HDBSCAN. |
| `application_target` | Who or what the work is aimed at, assigned by embedding similarity to the sentences in `code/prompts/application_target_anchors.txt`. |
| `first_author_country`, `all_author_countries` | From OpenAlex author affiliations; blank when OpenAlex has none. |
| `sjr_quartile` | SCImago Journal Rank quartile of the venue. |
| `cited_by_count_openalex` | OpenAlex citation count at the time of retrieval. |
| `enabling_technology_background` | `True` when the title, venue and abstract contain no education term. These studies are kept as background on the technologies that AI in education builds on. |
| `umap_x`, `umap_y` | Coordinates on the semantic map (the axes of Fig. 4). UMAP coordinates have no units; only distances between studies are meaningful. |

## Reproducing the analysis

The released files in `data/` are the records this review used, and you can check every figure and table against them without running any code. Re-running the code needs more care, for two reasons.

First, stage 1 queries OpenAlex. OpenAlex changes daily, so a new run returns a different set of records, and it overwrites the working files. Stage 1 is listed for transparency; re-run it only to build a new corpus, not to reproduce this one.

Second, the scripts read and write their working files in `code/data/`, which is not in the repository because it holds abstracts and full texts. The only way to create it is to run stages 1–4 in order. The analysis scripts in `code/analysis/` read the same folder, so they fail with a file-not-found error until the pipeline has run.

The code was run with Python 3.12.7 on Windows 11, in two environments. `requirements.txt` covers pipeline stages 1–4 and every analysis script:

```
pip install -r requirements.txt
```

Stage 5, the full-text extraction, ran in a separate virtual environment, which has newer versions of numpy and pandas. Install it with `pip install -r requirements-extraction.txt`; it also needs a local Ollama server (0.34.1) with the model `qwen3:8b`.

Set the environment variable `OPENALEX_MAILTO` to your e-mail address so that OpenAlex serves the requests from its polite pool. Each pipeline file holds one stage, and every step is a function. Run a step with:

```
python code/pipeline/01_retrieval.py scrape_aied
```

Running a file without a step name lists its steps.

### Run order

Run the steps in this order. Steps marked *diagnostic* only print reports. Steps marked *one-off* patched a specific problem in the original run, and a fresh run does not need them.

1. `01_retrieval.py`: `scrape_aied` (main AI in education search), then `02_cleaning_enrichment.py build_quartile_lookup`, then `add_education_innovation` (education-innovation search, plus the SJR quartile of every record, which needs that lookup), `scrape_foundational`, `add_foundational`, `fetch_foundational_refs`. One-off: `backfill_foundational_ids`, `patch_turing_id`. Diagnostic: `filter`, `concepts`, `inspect_corpus`, `inspect_foundational`.
2. `02_cleaning_enrichment.py`: `check_duplicates` (writes the duplicate report), `apply_dedup_and_cleanup`, `strip_html_tags`, `clean_text_and_format`, `enrich_fields`, `enrich_country`, `retry_missing_country`, `add_country_names`.
3. `03_classification.py`: `classify_rule_based`, `finalize_classification`, `classify_target`.
4. `04_topics_maps_timeline.py`: `build_semantic_map`, `cluster_topics`, `assign_topic_labels`, then `03_classification.py assign_target_labels`, then `build_citation_network`, `build_timeline_data`, `build_artifact`. Diagnostic: `check_citation_density`.
5. `05_llm_extraction.py` (a pilot on full texts; the analysis does not depend on it): `select_extraction_batch`, `fetch_pdfs`, `extract_text_docling`, `extract_llm`, `apply_extraction_results`. `watch_progress` monitors a running extraction.

After the pipeline, run the analysis scripts from inside `code/analysis/`: `python topics.py`, `python descriptives.py`, `python diagnostics.py`, then `python milestone_check.py`, which checks the background flag against the milestones that are themselves included studies (it agrees for 16 of 18). `dashboard.py` rebuilds `docs/index.html` from the semantic map page that `build_artifact` writes and from the paper's reference list. Neither the page template that `build_artifact` fills in nor the reference list is in this repository, so the dashboard cannot be rebuilt from here; `docs/index.html` is the built copy.

### Search limits

The review covers studies published from 1950 to 2025. The main AI in education search (15 phrases) and the education-innovation search (10 phrases) were run with a publication-year filter of 1950–2026 and kept up to 300 records per phrase (three pages of 100). Together they returned the 6,112 records. One of them was published in 2026; it was excluded at the venue stage because its venue has no SJR ranking, so every included study dates from 1950 to 2025. `data/search_phrases.csv` gives the years as run. The code now sets the upper limit to 2025, the review's period, so a new run would not return that record.

The foundational search was run separately, over 1945–1964, because this early work predates the term "AI in education" and the main phrases miss it. Its 10 phrases kept up to 200 records per phrase (two pages of 100). These candidates did not enter the screening stages. Instead, 8 works were selected from them by hand and 5 more were added by hand; two of these (the Dartmouth proposal and Crowder, 1959) are not indexed in OpenAlex. These 13 works date from 1950 to 1964.

## What is not included

- Full-text PDFs and abstracts of the included studies, which are under the publishers' copyright. Use the DOIs and OpenAlex IDs to retrieve them.
- Large intermediate files (embeddings and caches), which the pipeline regenerates.

## Licences

The code will be released under the MIT licence, and the data, figures and tables under CC BY 4.0; the licence files will be added after peer review. The bibliographic metadata comes from OpenAlex, which releases it under CC0.

## Citation

Citation details for the code, data and paper will be added after peer review.

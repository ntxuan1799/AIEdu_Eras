# Artificial intelligence in education research, 1950–2025: code and data

Code, data and figures for a scoping review of research on artificial intelligence in education from 1950 to 2025. The review divides the field into a Conceptual Foundations period and six eras.

The review retrieved 6,112 records from OpenAlex and added 13 foundational works by hand (6,125 in all). De-duplication left 6,048. Relevance screening then removed 485 records with no education term, leaving 5,563. Keeping only studies in SJR Q1 or Q2 venues gave the 3,268 included studies. `data/prisma_counts.csv` lists each stage.

## Paper

Under review at *Computers and Education: Artificial Intelligence*. The full reference and a BibTeX entry will be added here on acceptance.

## Interactive dashboard

Open https://ntxuan1799.github.io/AIEdu_Eras/ in a browser. You can filter the included studies by era, track, topic cluster, application target and country, explore the semantic map and the citation network, and download the milestones timeline as a PNG.

The dashboard is a single file, `docs/index.html`, so you can also download it and open it locally. It loads the Plotly charting library from cdn.plot.ly, so it needs an internet connection.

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
| `data/search_phrases.csv` | Search phrases by strand, with the records each phrase contributed at every stage. |
| `data/included_studies.csv` | The 3,268 included studies (see the data dictionary below). |
| `data/excluded_records.csv` | The 2,780 de-duplicated records that were screened out, with the reason. |
| `data/milestones.csv` | The 65 milestone works that define the eras: lane, year, short name and source. |
| `data/prisma_counts.csv` | Record counts at each stage of the PRISMA flow. |
| `code/pipeline/` | The pipeline, one file per stage. |
| `code/revision/` | Analysis scripts for the figures, tables, validation sample and dashboard. |
| `code/prompts/` | The prompts for the LLM extraction, and the anchor sentences for the application-target classifier. |
| `code/figures/` | The page template that `04_topics_maps_timeline.py build_artifact` fills in. |
| `validation/validation_sample.csv` | The 654 studies drawn for manual validation (20% of the included studies, stratified by era, random seed 42). |
| `validation/validation_allocation.csv` | Number of studies sampled per era. |
| `outputs/figures/` | Every figure as PDF and PNG, with the data behind each one in `source_data/`. `fig_milestones_timeline` is the milestones timeline. |
| `outputs/tables/` | The data behind each table, as CSV. The search-phrase table is `data/search_phrases.csv`. |

## Data dictionary: `included_studies.csv`

| Column | Meaning |
|---|---|
| `openalex_id`, `doi` | Identifiers. Two foundational works have no OpenAlex ID, and some records have no DOI. |
| `title`, `year`, `first_author`, `venue`, `type` | Bibliographic metadata from OpenAlex. |
| `track` | AI in Education, Education, or Technology in Education, from the rule-based classifier. |
| `era`, `era_period` | Era and its years (see the table above). |
| `topic_cluster` | Topic cluster from sentence embeddings, UMAP and HDBSCAN. |
| `application_target` | Who or what the work is aimed at, assigned by embedding similarity to the sentences in `code/prompts/application_target_anchors.txt`. |
| `first_author_country`, `all_author_countries` | From OpenAlex author affiliations; blank when OpenAlex has none. |
| `sjr_quartile` | SCImago Journal Rank quartile of the venue. |
| `cited_by_count_openalex` | OpenAlex citation count at the time of retrieval. |
| `enabling_technology_background` | `True` when the title, venue and abstract contain no education term. These studies are kept as background on the technologies that AI in education builds on. |
| `umap_x`, `umap_y` | Coordinates on the semantic map. |

## Reproducing the analysis

The released files in `data/` are the records this review used, and you can check every figure and table against them without running any code. Re-running the code needs more care, for two reasons.

First, stage 1 queries OpenAlex. OpenAlex changes daily, so a new run returns a different set of records, and it overwrites the working files. Stage 1 is listed for transparency; re-run it only to build a new corpus, not to reproduce this one.

Second, the scripts read and write their working files in `code/data/`, which is not in the repository because it holds abstracts and full texts. The only way to create it is to run stages 1–4 in order. The analysis scripts in `code/revision/` read the same folder, so they fail with a file-not-found error until the pipeline has run.

The code was run with Python 3.12.7 on Windows 11:

```
pip install -r requirements.txt
```

Set the environment variable `OPENALEX_MAILTO` to your e-mail address so that OpenAlex serves the requests from its polite pool. Each pipeline file holds one stage, and every step is a function. Run a step with:

```
python code/pipeline/01_retrieval.py scrape_aied
```

Running a file without a step name lists its steps.

### Run order

Run the steps in this order. Steps marked *diagnostic* only print reports. Steps marked *one-off* patched a specific problem in the original run, and a fresh run does not need them.

1. `01_retrieval.py`: `scrape_aied` (round 1 phrases), then `02_cleaning_enrichment.py build_quartile_lookup`, then `add_education_innovation` (round 2 phrases, plus the SJR quartile of every record, which needs that lookup), `scrape_foundational`, `add_foundational`, `fetch_foundational_refs`. One-off: `backfill_foundational_ids`, `patch_turing_id`. Diagnostic: `filter`, `concepts`, `inspect_corpus`, `inspect_foundational`.
2. `02_cleaning_enrichment.py`: `check_duplicates` (writes the duplicate report), `apply_dedup_and_cleanup`, `strip_html_tags`, `clean_text_and_format`, `enrich_fields`, `enrich_country`, `retry_missing_country`, `add_country_names`.
3. `03_classification.py`: `classify_rule_based`, `finalize_classification`, `classify_target`.
4. `04_topics_maps_timeline.py`: `build_semantic_map`, `cluster_topics`, `assign_topic_labels`, then `03_classification.py assign_target_labels`, then `build_citation_network`, `build_timeline_data`, `build_artifact`. Diagnostic: `check_citation_density`.
5. `05_llm_extraction.py` (a pilot on full texts; the analysis does not depend on it): `select_extraction_batch`, `fetch_pdfs`, `extract_text_docling`, `extract_llm`, `apply_extraction_results`. `watch_progress` monitors a running extraction.

After the pipeline, run the analysis scripts from inside `code/revision/`: `python s1_topics.py`, `python s4_descriptives.py`, `python s5_diagnostics.py`, then `python validation.py check`. Do not run `validation.py sample`: it drew the fixed validation sample and would draw it again. `dashboard.py` rebuilds `docs/index.html`, and it also needs the paper's reference list, which is not in this repository.

### Year limits

The OpenAlex queries cover 1950–2026. Some 2026 records were retrieved, but none is among the included studies, which run from 1950 to 2025. The foundational works were searched separately, over 1945–1964, because they predate the term "AI in education" and the phrase queries miss them. The 13 works added by hand date from 1950 to 1964.

## What is not included

- Full-text PDFs and abstracts of the included studies, which are under the publishers' copyright. Use the DOIs and OpenAlex IDs to retrieve them.
- The automated labels for the validation sample and the coders' labels. They will be added as `validation/validation_coded.csv` when the manual coding is finished, so that the coders work blind.
- Large intermediate files (embeddings and caches), which the pipeline regenerates.

## Licences

Code is released under the MIT licence (`LICENSE`). Data, figures and tables are released under CC BY 4.0 (`LICENSE-DATA`). The bibliographic metadata comes from OpenAlex, which releases it under CC0.

## Citation

To cite the code and data, use GitHub's "Cite this repository" button, which reads `CITATION.cff`. Please also cite the paper once it is published.

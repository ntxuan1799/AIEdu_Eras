# Artificial intelligence in education research, 1950–2025: code and data

Code, data and figures for a scoping review of research on artificial intelligence in education, from 1950 to 2025. The review retrieved 6,112 records from OpenAlex, added 13 foundational works by hand, and kept 3,268 studies published in SJR Q1 or Q2 venues. These are grouped into seven eras, three tracks (AI in Education, Education, Technology in Education) and topic clusters.

## Interactive dashboard

Open **https://ntxuan1799.github.io/AIEdu_Eras/** in a browser. It shows the included studies by era, track, topic cluster, application target and country. It also has the semantic map, the citation network and the milestones timeline (Fig. 3), with a button that downloads the figure as a PNG. The page is a single self-contained file (`docs/index.html`), so you can also download it and open it offline.

## Repository layout

| Path | Contents |
|---|---|
| `docs/index.html` | The interactive dashboard (served by GitHub Pages). |
| `data/search_phrases.csv` | Search phrases by strand, with the number of records each phrase contributed at every screening stage. |
| `data/included_studies.csv` | The 3,268 included studies (see the data dictionary below). |
| `data/excluded_records.csv` | The 2,780 de-duplicated records that were screened out, with the reason. |
| `data/milestones.csv` | The 65 milestone works used to define the eras: lane, year, short name and source. |
| `data/prisma_counts.csv` | Record counts at each stage of the PRISMA flow. |
| `code/pipeline/` | The original pipeline, one file per stage (see below). |
| `code/revision/` | Analysis scripts for the figures, tables, validation sample and dashboard. |
| `code/prompts/` | The prompts used for LLM extraction, and the anchor sentences for the application-target classifier. |
| `validation/validation_sample.csv` | The 654 studies drawn for manual validation (20% of the included studies, stratified by era, random seed 42). |
| `validation/validation_allocation.csv` | Number of studies sampled per era. |
| `outputs/figures/` | Every figure as PDF and PNG, with the data behind each one in `source_data/`. `fig3_milestones_timeline.png` is the milestones timeline at print resolution. |
| `outputs/tables/` | The data behind each table, as CSV. |

## Data dictionary: `included_studies.csv`

| Column | Meaning |
|---|---|
| `openalex_id`, `doi` | Identifiers. Two foundational works have no OpenAlex ID; some records have no DOI. |
| `title`, `year`, `first_author`, `venue`, `type` | Bibliographic metadata from OpenAlex. |
| `track` | AI in Education, Education, or Technology in Education, assigned by the rule-based classifier (`code/pipeline/03_classification.py`). |
| `era`, `era_period` | Era and its period. A study from a boundary year (for example 1965) is counted in the era that begins that year. |
| `topic_cluster` | Topic cluster from sentence embeddings, UMAP and HDBSCAN. |
| `application_target` | Who or what the work is aimed at, assigned by embedding similarity to the anchor sentences in `code/prompts/application_target_anchors.txt`. |
| `first_author_country`, `all_author_countries` | From OpenAlex author affiliations; blank when OpenAlex has none. |
| `sjr_quartile` | SCImago Journal Rank quartile of the venue. |
| `cited_by_count_openalex` | OpenAlex citation count at the time of retrieval. |
| `enabling_technology_background` | `True` when the title, venue and abstract contain no education term. Such studies are kept as background on the technologies AI in education builds on. |
| `umap_x`, `umap_y` | Coordinates on the semantic map. |

## Reproducing the analysis

The code was run with Python 3.12.7 on Windows 11. Install the packages with:

```
pip install -r requirements.txt
```

The pipeline files hold one stage each. Every step is a function, and running a file without arguments lists its steps. To run one step:

```
python code/pipeline/03_classification.py classify_rule_based
```

| File | Stage |
|---|---|
| `01_retrieval.py` | OpenAlex retrieval (two rounds of search phrases, plus the foundational works). |
| `02_cleaning_enrichment.py` | De-duplication, text cleaning, country and SJR enrichment. |
| `03_classification.py` | Rule-based track classifier and application-target classifier. |
| `04_topics_maps_timeline.py` | Embeddings, UMAP, HDBSCAN topics, semantic map, citation network and timeline data. |
| `05_llm_extraction.py` | Full-text retrieval, text extraction with Docling, and structured extraction with Qwen3-8B (a pilot). |

The steps read and write their working files in `code/data/`, which is not committed because it holds abstracts and full texts. Set the environment variable `OPENALEX_MAILTO` to your e-mail address so that OpenAlex serves the requests from its polite pool. OpenAlex is updated continuously, so a new retrieval will not return exactly the same 6,112 records. The released files in `data/` are the records this review used.

The analysis scripts in `code/revision/` are run from inside that folder (for example `python s1_topics.py`) and also read `code/data/`. `validation.py sample` drew the validation sample; it is listed for transparency and should not be re-run, because the sample is fixed. `dashboard.py` builds `docs/index.html`; it also needs the paper's reference list, which is not part of this repository.

## What is not included

- Full-text PDFs and abstracts of the included studies, which are under the publishers' copyright. Use the DOIs and OpenAlex IDs to retrieve them.
- The automated labels for the validation sample and the coders' labels. These will be added as `validation/validation_coded.csv` when the manual coding is finished, so that coders work blind.
- Large intermediate files (embeddings, caches). The pipeline regenerates them.

## Licences

Code is released under the MIT licence (`LICENSE`). Data, figures and tables are released under CC BY 4.0 (`LICENSE-DATA`). The bibliographic metadata comes from OpenAlex, which releases it under CC0.

## Citation

GitHub shows a "Cite this repository" button generated from `CITATION.cff`.

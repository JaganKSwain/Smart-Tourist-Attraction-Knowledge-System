# Project Report: Smart Tourist Attraction Knowledge System (`AIML-072`)

* **Student Name:** Jagan Kumar Swain
* **Roll Number:** `202456652`
* **Section / Department:** `CSE-F` | `AIML`, Department of Computer Science and Engineering, NIST University

---

## 1. Problem Statement & Objective
Tourists searching for destinations rarely benefit from an isolated list of attraction names. They need connected context—such as **city, state, zone, category, significance, entrance fee, rating, visit duration, DSLR rules, weekly off, and nearby points of interest (POIs)**—grounded strictly in verified records.

This project implements a **Knowledge Graph Question-Answering System** over the Kaggle *Top Indian Places to Visit* dataset that:
1. Answers attraction, nearby-POI, comparison, and multi-constraint queries using consistent graph relationships.
2. Enforces **zero hallucinations** by explicitly labeling missing or unavailable attributes as `"Not available in dataset"`.
3. Tags inferred proximity edges transparently as `is_synthetic=True`.
4. Provides a clean Streamlit desktop/web UI packaged as a standalone Windows executable (`dist/SmartTouristKG.exe`).

---

## 2. Dataset Cleaning & Redundancy Removal
Source file: `data/Top Indian Places to Visit.csv` (`325` raw rows → **`323` unique attractions**).

| Cleaning Action | Details |
| :--- | :--- |
| Dropped unnamed index column | Removed redundant CSV index column `""` |
| Deduplicated `(name, city)` pairs | Removed **2 duplicates**: `Thiksey Monastery` (Leh) and `Ramanathaswamy Temple` (Rameswaram, keeping the more complete `12th century` record) |
| Disambiguated distinct same-name places | `City Palace (Udaipur)` vs. `City Palace (Jaipur)`; `Wonderla Amusement Park (Kochi)` vs. `Wonderla Amusement Park (Bengaluru)` |
| Unified spelling & alias redundancies | `Maharastra` → `Maharashtra` (20 rows), `Bangalore` → `Bengaluru` (5 rows), `New Delhi` → `Delhi` (3 rows), `Anytime` → `All` (1 row) |
| Missing & ambiguous attribute handling | `establishment_year = Unknown` (110 rows) and `Karla Caves` `weekly_off = Yes` (unspecified day, 1 row) mapped to `"Not available in dataset"`. `weekly_off = None` preserved as `"No weekly off (open all week)"`. |

Full audit log: `data/cleaning_report.json`.

---

## 3. Knowledge Graph Schema
Implemented using `networkx.MultiDiGraph` (`src/graph_builder.py`):
* **676 Nodes:** `Attraction` (323), `City` (212), `Category` (78), `State` (32), `Significance` (25), `Zone` (6).
* **2,784 Edges:**
  * **Factual edges (`is_synthetic=False`, 1,213):** `LOCATED_IN` (567), `HAS_CATEGORY` (323), `HAS_SIGNIFICANCE` (323).
  * **Synthetic heuristic edges (`is_synthetic=True`, 1,571):** `NEARBY_TO` (1,042, same-city co-location) and `SAME_STATE_NEARBY` (529, fallback when a city has only 1 listed attraction).

![Dataset and Knowledge Graph Overview](../outputs/dataset_and_graph_overview.png)

---

## 4. Methodology: Baseline vs. Proposed System
* **`BaselineEngine` (Naive Flat Lookup):** Performs direct substring/keyword matching over the flat CSV DataFrame. Does not traverse relationships, resolve city/state aliases, suggest nearby POIs, or systematically report missing attributes.
* **`KnowledgeGraphEngine` (Proposed System):** Combines lightweight rule-based intent/entity extraction, alias normalization, parenthetical name matching (e.g., `"Golden Temple"` → `"Golden Temple (Harmandir Sahib)"`), TF-IDF cosine similarity fallback, and NetworkX subgraph traversal. Returns grounded answers with relationship paths, source record IDs, synthetic edge notices, and explicit missing-attribute badges.

---

## 5. Evaluation Results (25-Query Benchmark)
Run `.venv\Scripts\python.exe -m src.evaluator` to reproduce all numbers and charts.

| Engine | Avg Relevance | Factual Agreement | Unknown-Attr Coverage | Avg Nearby POIs |
| :--- | :---: | :---: | :---: | :---: |
| `BaselineEngine` | `0.480` | `92.00%` | `0.00%` | `0.00` |
| **`KnowledgeGraphEngine`** | **`1.000`** | **`100.00%`** | **`100.00%`** | **`2.48`** |

### By Query Category (Avg Relevance Score)
* **Exact Lookup (6 queries):** Baseline `0.800` vs. KG `1.000`
* **Contextual / Nearby POI (6 queries):** Baseline `0.400` vs. KG `1.000`
* **Multi-Constraint Filter (7 queries):** Baseline `0.343` vs. KG `1.000`
* **Unknown-Attribute Trap (6 queries):** Baseline `0.400` vs. KG `1.000`

![Benchmark Comparison](../outputs/benchmark_comparison.png)

---

## 6. Documented Limitations & Synthetic Constraints
1. **No GPS Coordinates:** Proximity (`NEARBY_TO`) uses city co-location and same-state fallback rather than true Haversine/road distance; all such edges are flagged `is_synthetic=True`.
2. **Unavailable Attributes:** Opening hours, GPS coordinates, phone/website, online ticket URL, parking, wheelchair access, dress code, and road distance in km are absent from the source CSV and are always reported as `"Not available in dataset"`.
3. **Missing Source Data:** 110 attractions lack an establishment year and 1 record (`Karla Caves`) marks `Weekly Off = Yes` without specifying the day.
4. **Rule-Based Parser Scope:** Extremely complex free-form natural language queries may fall back to TF-IDF keyword similarity rather than full LLM reasoning (intentional to guarantee zero hallucinations and fast offline execution).

---

## 7. How to Run
* **Standalone Windows Executable:** Double-click `dist\SmartTouristKG.exe` (opens `http://localhost:8501`).
* **From Source:** `.venv\Scripts\streamlit.exe run app.py`
* **Run Tests:** `.venv\Scripts\python.exe -m pytest -v`
* **Run Benchmark & Charts:** `.venv\Scripts\python.exe -m src.evaluator`

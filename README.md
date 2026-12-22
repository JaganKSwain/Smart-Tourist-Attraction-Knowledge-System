# Smart Tourist Attraction Knowledge System (`AIML-072`)

* **Student Name:** Jagan Kumar Swain
* **Roll Number:** `202456652`
* **Section / Department:** `CSE-F` | `AIML`, Department of Computer Science and Engineering, NIST University

* **Repository:** https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System

A complete, grounded **Knowledge Graph Question-Answering System** built over the Kaggle *Top Indian Places to Visit* dataset (`325` raw rows → **`323` unique attractions**). It replaces isolated name lists with structured, contextual answers—showing location hierarchy, category, significance, entrance fees, ratings, visit duration, DSLR rules, weekly off, and nearby points of interest (POIs)—while enforcing **zero hallucinations** and explicit missing-data reporting.

---

## Quick Start

### Option 1: Run the Standalone Windows Executable (No Python Required)
Because `dist/SmartTouristKG.exe` (~138 MB) exceeds GitHub's 100 MB file limit, it is excluded from Git via `.gitignore`. Build it locally using the command in **Rebuild the Executable** below, then double-click **`dist\SmartTouristKG.exe`** (wait a few seconds on first launch while PyInstaller unpacks). It prints the local URL (`http://localhost:8501`) in the console window and opens your browser automatically. Press `Ctrl+C` (or close the console window) to stop it.

### Option 2: Clone & Run from Source
```powershell
# 0. Clone the repository
git clone https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System.git
cd Smart-Tourist-Attraction-Knowledge-System

# 1. Create a Python 3.11 virtual environment and install dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. (Optional) Re-run data cleaning and export canonical CSV + audit report
.venv\Scripts\python.exe -m src.data_loader

# 3. (Optional) Re-run the 25-query benchmark and regenerate PNG report charts
.venv\Scripts\python.exe -m src.evaluator

# 4. Run automated unit tests
.venv\Scripts\python.exe -m pytest -v

# 5. Launch the interactive Streamlit web app
.venv\Scripts\streamlit.exe run app.py
```

### Rebuild the Executable
```powershell
.venv\Scripts\pyinstaller.exe --noconfirm build_exe.spec
```

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                    # Dark slate + amber Streamlit theme
├── data/
│   ├── Top Indian Places to Visit.csv # Original raw Kaggle CSV (325 rows)
│   ├── attractions.csv                # Cleaned, deduplicated canonical CSV (323 rows)
│   └── cleaning_report.json           # Machine-readable audit log of all cleaning actions
├── docs/
│   ├── antigravity-plan---aiml-072.md # Original project plan
│   └── project-report.md              # Submission-ready academic report draft
├── outputs/
│   ├── benchmark_comparison.png       # High-DPI Baseline vs. KG evaluation chart
│   ├── dataset_and_graph_overview.png # High-DPI zone & KG edge distribution chart
│   ├── evaluation_details.csv         # Per-query results across both engines
│   └── evaluation_summary.json        # Aggregated benchmark metrics
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Deduplication, alias normalization & missing tracking
│   ├── graph_builder.py               # Typed NetworkX MultiDiGraph + synthetic edge tags
│   ├── query_engine.py                # BaselineEngine vs. KnowledgeGraphEngine
│   └── evaluator.py                   # 25-query benchmark + Matplotlib chart exporter
├── tests/
│   └── test_system.py                 # Automated pytest suite (4 tests)
├── dist/
│   └── SmartTouristKG.exe             # Standalone Windows executable (local build; gitignored)
├── .gitignore                         # Excludes .venv/, build/, dist/, *.exe, caches & OS files
├── Smart Tourist Attraction Knowledge System.pptx # Project presentation slides
├── app.py                             # Redesigned 4-tab Streamlit UI
├── launcher.py                        # Frozen-exe Streamlit launcher (uses sys._MEIPASS)
├── build_exe.spec                     # PyInstaller spec bundling app, data, charts & deps
├── requirements.txt                   # Python dependencies
└── README.md                          # This guide
```

---

## Everything We Built & Changed (End-to-End Walkthrough)

### 1. Dataset Audit, Deduplication & Cleaning (`src/data_loader.py`)
We profiled `data/Top Indian Places to Visit.csv` (325 rows, 16 columns) and removed every redundancy before building the graph:
* **Dropped redundant column:** Removed the unnamed CSV row-index column `""` and assigned clean deterministic IDs (`ATT_001`–`ATT_323`).
* **Removed 2 true duplicate `(name, city)` records:**
  * `Thiksey Monastery` (`Leh, Ladakh`) — duplicate rows merged, keeping the earlier canonical row.
  * `Ramanathaswamy Temple` (`Rameswaram, Tamil Nadu`) — kept the more complete record (`Establishment Year = 12th century` over `Unknown`).
* **Disambiguated distinct same-name attractions:**
  * `City Palace (Udaipur)` vs. `City Palace (Jaipur)`
  * `Wonderla Amusement Park (Kochi)` vs. `Wonderla Amusement Park (Bengaluru)`
* **Merged spelling & alias redundancies:**
  * `State`: `Maharastra` → `Maharashtra` (**20 rows** merged)
  * `City`: `Bangalore` → `Bengaluru` (**5 rows** merged), `New Delhi` → `Delhi` (**3 rows** merged)
  * `Best Time to visit`: `Anytime` → `All` (**1 row** merged)
* **Normalized missing & ambiguous values:**
  * `Establishment Year = Unknown` (**110** rows after deduplication) → `"Not available in dataset"`. Qualitative/BCE strings (e.g., `-3500`, `12th century`, `Ancient`) are preserved verbatim.
  * `Weekly Off = None` (**293** rows) → `"No weekly off (open all week)"` (known, *not* missing).
  * `Weekly Off = Yes` (**1** row: `Karla Caves`, Lonavala — unspecified closed day) → `"Not available in dataset"`.

Every action is recorded in `data/cleaning_report.json`.

### 2. Typed Knowledge Graph (`src/graph_builder.py`)
Built a deterministic `networkx.MultiDiGraph` containing:
* **676 Nodes:**
  * `Attraction` (`323`), `City` (`212`), `Category` (`78`), `State` (`32`), `Significance` (`25`), `Zone` (`6`).
* **2,784 Edges:**
  * **Factual edges (`is_synthetic=False`, 1,213 total):** `LOCATED_IN` (`567`), `HAS_CATEGORY` (`323`), `HAS_SIGNIFICANCE` (`323`).
  * **Synthetic proximity edges (`is_synthetic=True`, 1,571 total):**
    * `NEARBY_TO` (`1,042`) — links attractions sharing the same canonical `City`.
    * `SAME_STATE_NEARBY` (`529`) — fallback linking up to 3 top-rated attractions in the same `State` when a city only has 1 listed attraction.

![Dataset and Knowledge Graph Overview](outputs/dataset_and_graph_overview.png)

### 3. Query Engines: Baseline vs. Knowledge Graph (`src/query_engine.py`)
* **`BaselineEngine` (Naive Flat Lookup):** Substring/keyword filter over the flat DataFrame. No graph traversal, no alias resolution, no nearby POIs, and no structured unknown-attribute fallback.
* **`KnowledgeGraphEngine` (Proposed System):**
  * **Intents supported:** `exact_lookup`, `nearby_lookup`, `filter_query`, `comparison_lookup`, `unknown_attribute`, and TF-IDF `fuzzy_lookup`.
  * **Alias & entity handling:** Maps `Bangalore` → `Bengaluru`, `Maharastra` → `Maharashtra`, `New Delhi` → `Delhi`, and matches base/parenthetical attraction names (e.g., `"Golden Temple"` → `"Golden Temple (Harmandir Sahib)"`).
  * **Multi-constraint filtering:** Supports city, state, zone, category, significance, free entry / max fee, minimum rating, DSLR allowed, airport within 50 km, best time of day, and visit duration.
  * **Strict grounding & unknown-attribute fallback:** Detects requested attributes absent from the CSV (opening hours, GPS coordinates, phone/website, online ticket URL, parking, wheelchair access, dress code, road distance in km) as well as missing record values (`establishment_year`, ambiguous `weekly_off`) and explicitly labels them `"Not available in dataset"`.
  * **Provenance:** Every answer returns `relationship_paths`, `source_record_ids`, `missing_attributes`, and `synthetic_edges_used`.

### 4. Evaluation Benchmark & Report Charts (`src/evaluator.py`)
Evaluated both engines across **25 benchmark queries** spanning 4 categories (Exact Lookup: 6, Contextual / Nearby POI: 6, Multi-Constraint Filter: 7, Unknown-Attribute Trap: 6):

| Engine | Avg Relevance | Factual Agreement | Unknown-Attr Coverage | Avg Nearby POIs |
| :--- | :---: | :---: | :---: | :---: |
| `BaselineEngine` | `0.480` | `92.00%` | `0.00%` | `0.00` |
| **`KnowledgeGraphEngine`** | **`1.000`** | **`100.00%`** | **`100.00%`** | **`2.48`** |

**By Category (Avg Relevance Score):**
* Exact Lookup: Baseline `0.800` vs. KG `1.000`
* Contextual / Nearby POI: Baseline `0.400` vs. KG `1.000`
* Multi-Constraint Filter: Baseline `0.343` vs. KG `1.000`
* Unknown-Attribute Trap: Baseline `0.400` vs. KG `1.000`

*Fixes made during benchmark verification:* Added base-name/parenthetical alias matching in `src/query_engine.py` so `"Golden Temple"` resolves to `"Golden Temple (Harmandir Sahib)"`, and replaced `"Waterfalls in Kerala"` (0 matching records in the CSV) with `"Beaches in Kerala"`.

![Benchmark Comparison](outputs/benchmark_comparison.png)

### 5. Automated Tests (`tests/test_system.py`)
4/4 tests passing (`python -m pytest -v`):
1. `test_deduplication_and_alias_cleanup` — confirms `325 → 323` rows, unique `(name, city)` keys, merged aliases, and `Karla Caves` `weekly_off` handling.
2. `test_shared_names_disambiguated` — confirms `City Palace` and `Wonderla Amusement Park` are disambiguated by city.
3. `test_graph_schema_and_synthetic_tagging` — confirms node counts and that every edge explicitly carries `is_synthetic`.
4. `test_kg_engine_grounding_and_unknown_coverage` — confirms nearby POI traversal, synthetic edge flags, unknown-attribute fallback, and alias query handling vs. `BaselineEngine`.

### 6. Redesigned Streamlit UI (`app.py` & `.streamlit/config.toml`)
Replaced default Streamlit styling with a modern **dark slate, warm amber (`#F59E0B`), and sky-blue (`#38BDF8`)** theme using **`Plus Jakarta Sans`**:
* **Hero Banner & KPI Strip:** Live metrics (`323` attractions, `676` nodes, `1,213` factual edges, `212 / 32` cities & states).
* **Academic Sidebar Cards:** Project badge (`AIML-072`), student details, and live KG counts.
* **4 Tabs:**
  1. **Query Assistant** — rich attraction cards with pill badges, dashed rose nearby-POI cards (`is_synthetic=True`), missing-attribute pill warnings, expandable relationship paths & source IDs, side-by-side `BaselineEngine` comparison, and **CSV export**.
  2. **Graph Explorer** — interactive dark-themed Plotly subgraph centered on any Attraction or City, color-coded by node type with solid factual vs. dashed synthetic edges.
  3. **Evaluation Dashboard** — KPI deltas, grouped Plotly comparison bar chart, full results table, re-run button, and embedded cleaning audit & limitations.
  4. **Dataset Browser** — filterable view of all 323 cleaned records by Zone, State, and Category with **CSV export**.

### 7. Standalone Windows Executable (`launcher.py` & `build_exe.spec`)
* **`launcher.py`:** Detects frozen execution (`sys._MEIPASS`), switches into the bundled directory, selects a free local port (starting at `8501`), and launches Streamlit programmatically.
* **`build_exe.spec`:** Bundles `app.py`, `.streamlit/`, `src/`, `data/`, `outputs/` (including both PNG charts), Streamlit, Altair, Plotly, Pandas, NetworkX, and scikit-learn.
* **Fixes applied during packaging:**
  * Explicitly added `collect_submodules("sklearn.feature_extraction")` and `collect_submodules("sklearn.metrics")` (plus `sklearn.preprocessing` and `scipy.sparse.csgraph._validation`) after the first build threw `ModuleNotFoundError: No module named 'sklearn.feature_extraction.text'` (since `app.py` is bundled as a data file).
  * Filtered out `sklearn.*.tests` modules to keep the bundle leaner and faster.

---

## Documented Limitations & Synthetic Constraints
1. **No GPS Coordinates:** The source CSV has no latitude/longitude, so proximity uses city co-location (`NEARBY_TO`) and same-state fallback (`SAME_STATE_NEARBY`), both explicitly tagged `is_synthetic=True`.
2. **Unavailable Attributes:** Exact opening/closing hours, coordinates, contact phone/website, online booking URL, parking, wheelchair access, dress code, and road distance in km are absent from the CSV and always reported as `"Not available in dataset"`.
3. **Missing Record Data:** `110` cleaned rows lack an establishment year; `Karla Caves` specifies `Weekly Off = Yes` without naming the day.
4. **Rule-Based Query Parser:** Uses deterministic rules + TF-IDF similarity rather than an LLM, trading open-ended conversational flexibility for speed, offline execution, and guaranteed zero hallucinations.

---

## Key Submission Artifacts
* **GitHub Repository:** https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System
* **Presentation Slides:** `Smart Tourist Attraction Knowledge System.pptx`
* **Live Executable (local build):** `dist/SmartTouristKG.exe`
* **Report Draft:** `docs/project-report.md`
* **Report Charts:** `outputs/benchmark_comparison.png`, `outputs/dataset_and_graph_overview.png`
* **Evaluation Data:** `outputs/evaluation_summary.json`, `outputs/evaluation_details.csv`
* **Cleaning Audit:** `data/cleaning_report.json`

# AntiGravity Plan: Smart Tourist Attraction Knowledge System (`AIML-072`)

* **Student Name:** Jagan Kumar Swain
* **Roll Number:** `202456652`
* **Section / Department:** `CSE-F` | `AIML` | Department of Computer Science and Engineering, NIST University
* **Submission Window:** Within 5 days of distribution

---

## 1. Project Context & Strict Constraints

* **Problem Statement:** Tourists searching for attractions often need context such as location, category, and nearby points of interest instead of an isolated list of names.
* **Dataset Source:** Kaggle *Tourist Attractions Dataset* (`https://www.kaggle.com/datasets?search=Tourist+Attractions+Dataset`). Recommended fields: attraction names, categories, location, and descriptive attributes.
* **Core Goal:** Answer related attraction and location queries using **consistent relationships** among tourism records.
* **Mandatory Evaluation Evidence:**
  1. **Query-answer relevance:** Responses directly address the user's intent.
  2. **Factual agreement with dataset:** Zero hallucinated facts; every claim must be grounded in the loaded CSV/JSON records.
  3. **Coverage of unknown attributes:** Graceful, explicit fallback when a requested attribute is missing (e.g., `"Unknown in dataset"` rather than guessing).
  4. **Comparisons & Limitations:** Actual test results, baseline comparisons, and clearly labeled fictional constraints (if any are added).

---

## 2. Recommended Tech Stack (Fast, Clean & Verifiable)

To ship a rock-solid system inside the 5-day window without over-engineering:

* **Data & Graph Engine:** Python 3.11+, `pandas`, `networkx` (for modeling the Knowledge Graph of `Attraction`, `Location`, `Category`, and `Nearby_POI` nodes/edges).
* **Retrieval & Comparison Baselines:**
  * *Baseline A (Keyword/Exact Match):* Standard Pandas substring/exact filter (to represent a naive isolated-list lookup).
  * *Baseline B (Proposed Knowledge Graph + Hybrid Search):* NetworkX subgraph traversal + TF-IDF / `sentence-transformers` (`all-MiniLM-L6-v2`) semantic matching for fuzzy query handling.
* **Frontend / Demo UI:** `Streamlit` (with `pyvis` or `plotly` for an interactive Knowledge Graph visualizer) — fast to build, clean to screenshot for the report.
* **Evaluation & Logging:** `pytest` or a dedicated `evaluate.py` script that outputs JSON/CSV metrics tables comparing Baseline A vs. Baseline B.

---

## 3. Multi-Phase Execution Roadmap (5-Day Sprint)

| Phase | Timeline | Core Deliverables |
| :--- | :--- | :--- |
| **Phase 1: Data & Schema** | Day 1 | Lock in a Kaggle *Tourist Attractions Dataset*, clean missing values, explicitly flag `unknown` fields, and define the Knowledge Graph schema. |
| **Phase 2: Graph Construction** | Day 2 | Build `src/graph_builder.py` using `networkx` to link attractions, cities/regions, categories, and nearby POIs (via shared location or Haversine distance if lat/lon exists). |
| **Phase 3: Query Engine & Baselines** | Day 3 | Implement Baseline A (flat table lookup) and Baseline B (KG traversal + fuzzy/semantic query parser). Enforce strict grounding and unknown-attribute handling. |
| **Phase 4: Evaluation & Comparisons** | Day 4 | Build a benchmark suite of 20–30 test queries (simple lookup, multi-hop nearby POI, category+location filter, missing-attribute trap). Record relevance, factual agreement, and unknown-coverage metrics. |
| **Phase 5: UI & Final Report** | Day 5 | Wrap in a clean Streamlit app, export screenshots/metrics, document limitations & fictional constraints, and package for submission. |

---

## 4. Ready-to-Paste AntiGravity Master Prompt

Copy and paste this directly into **AntiGravity** to scaffold and build the project cleanly:

```text
Act as a Senior AI/ML Engineer. Build a complete, clean, modular Python project for "Smart Tourist Attraction Knowledge System" (NIST University, AIML-072).

### Core Requirements
1. Problem: Tourists need contextual answers (location, category, descriptive attributes, nearby points of interest) rather than an isolated list of names.
2. Strict Grounding: Answer queries using ONLY consistent relationships from the loaded Kaggle Tourist Attractions CSV dataset. NEVER fabricate missing attributes—explicitly label missing values as "Not available in dataset" and log them for unknown-attribute coverage evaluation.
3. Fictional Constraints Rule: If any synthetic edge/constraint (e.g., distance threshold for "nearby" if coordinates are missing) is used, explicitly document and tag it as `is_synthetic=True` in code and output.

### Architecture & File Structure
Create this structure:
- data/
  - attractions.csv (provide a loader script that accepts any Kaggle Tourist Attractions CSV, plus a small clearly-labeled sample_attractions.csv fallback so tests run immediately)
- src/
  - data_loader.py: Cleans dataset, normalizes column names, tracks missing/unknown attributes per record.
  - graph_builder.py: Builds a NetworkX Knowledge Graph with node types (Attraction, Location, Category) and edge types (LOCATED_IN, HAS_CATEGORY, NEARBY_TO).
  - query_engine.py:
    - BaselineEngine: Simple flat DataFrame keyword filter.
    - KnowledgeGraphEngine: Parses user queries (intent + entity extraction via lightweight rules/TF-IDF), traverses the NetworkX graph to return contextual answers + nearby POIs + source record IDs.
  - evaluator.py: Runs a 25-query benchmark suite across 4 categories (Exact Lookup, Contextual/Nearby POI, Multi-Constraint Filter, Unknown-Attribute Trap). Computes and saves comparison metrics between BaselineEngine and KnowledgeGraphEngine:
    - Query-answer relevance score
    - Factual agreement rate (%) against source CSV
    - Unknown-attribute coverage rate (%)
- app.py: Clean Streamlit interface with:
  - Tab 1: Interactive Query Assistant (shows answer, relationship path, and missing-attribute badges)
  - Tab 2: Knowledge Graph Explorer (PyVis or Matplotlib subgraph view for any selected attraction/city)
  - Tab 3: Evaluation Dashboard (side-by-side comparison table & bar chart of Baseline vs. KG Engine, plus documented limitations)
- requirements.txt
- README.md (with setup steps, dataset schema mapping, synthetic constraint disclosures, and evaluation summary)

### Coding Style
- Write clean, modular, comment-free (or minimal docstring-only) Python code.
- Include deterministic seeding and clear CLI output when running `python src/evaluator.py`.
```
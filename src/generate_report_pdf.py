from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEANING_REPORT_PATH = ROOT / "data" / "cleaning_report.json"
EVAL_SUMMARY_PATH = ROOT / "outputs" / "evaluation_summary.json"
EVAL_DETAILS_PATH = ROOT / "outputs" / "evaluation_details.csv"
OVERVIEW_CHART_PATH = ROOT / "outputs" / "dataset_and_graph_overview.png"
BENCHMARK_CHART_PATH = ROOT / "outputs" / "benchmark_comparison.png"

OUTPUT_HTML_PATH = ROOT / "docs" / "project_report_print.html"
OUTPUT_PROSE_TXT = ROOT / "docs" / "report_prose_audit.txt"
OUTPUT_PDF_PATH = ROOT / "docs" / "AIML-072_Project_Report.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]


def _img_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _clean_diff_text(diffs: list[str]) -> str:
    cleaned = []
    for item in diffs:
        text = item.replace("np.int64(", "").replace("np.float64(", "")
        if text.count(")") > text.count("("):
            text = text.replace(")", "", text.count(")") - text.count("("))
        cleaned.append(text)
    return "; ".join(cleaned)


def _build_html() -> str:
    cleaning = json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
    summary = json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))
    details = pd.read_csv(EVAL_DETAILS_PATH)

    overview_uri = _img_data_uri(OVERVIEW_CHART_PATH)
    benchmark_uri = _img_data_uri(BENCHMARK_CHART_PATH)

    b_all = summary["overall"]["BaselineEngine"]
    k_all = summary["overall"]["KnowledgeGraphEngine"]

    dup_rows = []
    for dup in cleaning["removed_duplicates"]:
        dup_rows.append(
            "<tr>"
            f"<td>{html.escape(dup['name'])}</td>"
            f"<td>{html.escape(dup['city'])}</td>"
            f"<td class='num'>Row {dup['kept_orig_row']}</td>"
            f"<td class='num'>Row {dup['dropped_orig_row']}</td>"
            f"<td>{html.escape(_clean_diff_text(dup['differences']))}</td>"
            "</tr>"
        )

    cat_rows = []
    for cat, vals in summary["by_category"].items():
        b_c = vals["BaselineEngine"]
        k_c = vals["KnowledgeGraphEngine"]
        b_unk = f"{b_c['unknown_coverage_pct']:.0f}%" if b_c["unknown_coverage_pct"] is not None else "N/A"
        k_unk = f"{k_c['unknown_coverage_pct']:.0f}%" if k_c["unknown_coverage_pct"] is not None else "N/A"
        cat_rows.append(
            "<tr>"
            f"<td>{html.escape(cat)}</td>"
            f"<td class='num'>{b_c['queries']}</td>"
            f"<td class='num'>{b_c['avg_relevance_score']:.3f}</td>"
            f"<td class='num'>{k_c['avg_relevance_score']:.3f}</td>"
            f"<td class='num'>{b_c['avg_factual_agreement_pct']:.1f}%</td>"
            f"<td class='num'>{k_c['avg_factual_agreement_pct']:.1f}%</td>"
            f"<td class='num'>{b_unk}</td>"
            f"<td class='num'>{k_unk}</td>"
            "</tr>"
        )

    kg_details = details[details["engine"] == "KnowledgeGraphEngine"]
    base_map = details[details["engine"] == "BaselineEngine"].set_index("query_id")
    appendix_rows = []
    for _, row in kg_details.iterrows():
        qid = row["query_id"]
        b_row = base_map.loc[qid]
        syn_flag = "Yes" if bool(row["synthetic_edges_used"]) else "No"
        appendix_rows.append(
            "<tr>"
            f"<td class='num'>{html.escape(str(qid))}</td>"
            f"<td>{html.escape(str(row['category']))}</td>"
            f"<td>{html.escape(str(row['query']))}</td>"
            f"<td class='num'>{float(b_row['relevance_score']):.2f}</td>"
            f"<td class='num'>{float(row['relevance_score']):.2f}</td>"
            f"<td class='num'>{int(row['nearby_count'])}</td>"
            f"<td class='num'>{syn_flag}</td>"
            f"<td><code>{html.escape(str(row['intent']))}</code></td>"
            "</tr>"
        )

    alias_state = ", ".join(f"{k} ({v} rows)" for k, v in cleaning["state_alias_merges"].items())
    alias_city = ", ".join(f"{k} ({v} rows)" for k, v in cleaning["city_alias_merges"].items())
    alias_time = ", ".join(f"{k} ({v} row)" for k, v in cleaning["best_time_alias_merges"].items())

    missing_est = cleaning["missing_attribute_counts"]["establishment_year"]
    missing_off = cleaning["missing_attribute_counts"]["weekly_off"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AIML-072 Technical Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 14.5mm 15mm 14.5mm 15mm;
    @top-left {{
      content: "AIML-072 Technical Report";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "Smart Tourist Attraction Knowledge System";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-left {{
      content: "NIST University  |  Department of CSE (AIML)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #334155;
      font-weight: 600;
    }}
  }}

  @page :first {{
    margin: 16mm 18mm 16mm 18mm;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.0pt;
    line-height: 1.42;
    color: #1A202C;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}

  /* Cover Page */
  .title-page {{
    page-break-after: always;
    height: 262mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
    border: 1pt solid #1E293B;
    padding: 14mm 12mm 12mm 12mm;
    overflow: hidden;
  }}

  .inst-name {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 16pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #0F172A;
    text-transform: uppercase;
  }}

  .inst-dept {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
    color: #334155;
    margin-top: 4pt;
    letter-spacing: 0.02em;
  }}

  .rule-double {{
    border: none;
    border-top: 2pt solid #0F172A;
    border-bottom: 0.75pt solid #0F172A;
    height: 4pt;
    margin: 10mm auto 0 auto;
    width: 72%;
  }}

  .doc-kind {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #1E3A8A;
    margin-top: 10mm;
  }}

  .doc-title {{
    font-family: Georgia, serif;
    font-size: 23pt;
    font-weight: 700;
    line-height: 1.25;
    color: #0F172A;
    margin: 6mm 0 4mm 0;
  }}

  .doc-subtitle {{
    font-family: Georgia, serif;
    font-size: 11pt;
    font-style: italic;
    color: #475569;
    margin: 0 auto;
    max-width: 85%;
    line-height: 1.45;
  }}

  .code-pill {{
    display: inline-block;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9pt;
    font-weight: 600;
    color: #0F172A;
    border: 1pt solid #0F172A;
    padding: 3pt 12pt;
    margin-top: 8mm;
    letter-spacing: 0.06em;
  }}

  .meta-block {{
    width: 88%;
    margin: 12mm auto 0 auto;
    border-collapse: collapse;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.0pt;
    text-align: left;
  }}

  .meta-block td {{
    border: 0.5pt solid #CBD5E1;
    padding: 5.5pt 9pt;
  }}

  .meta-block td.lbl {{
    width: 34%;
    background: #F8FAFC;
    font-weight: 600;
    color: #0F172A;
  }}

  .sig-row {{
    display: flex;
    justify-content: space-between;
    margin-top: 18mm;
    padding: 0 6mm;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.6pt;
    color: #334155;
  }}

  .sig-box {{
    width: 40%;
    border-top: 0.75pt solid #334155;
    padding-top: 4pt;
    text-align: center;
  }}

  /* Headings */
  h1.sec {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12.2pt;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 1.2pt solid #0F172A;
    padding-bottom: 2pt;
    margin: 10pt 0 5pt 0;
    page-break-after: avoid;
  }}

  h2.sub {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    color: #1E3A8A;
    margin: 8pt 0 3pt 0;
    page-break-after: avoid;
  }}

  p {{
    margin: 0 0 5pt 0;
    text-align: justify;
    hyphens: auto;
  }}

  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }}

  li {{
    margin-bottom: 2.8pt;
    text-align: justify;
  }}

  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt;
    color: #0F172A;
    background: #F1F5F9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}

  .abstract-box {{
    background: #F8FAFC;
    border: 0.75pt solid #CBD5E1;
    border-left: 3pt solid #1E3A8A;
    padding: 9pt 12pt;
    margin: 6pt 0 12pt 0;
    font-size: 9.2pt;
    line-height: 1.48;
  }}

  .abstract-title {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1E3A8A;
    margin-bottom: 3pt;
  }}

  .toc {{
    border: 0.5pt solid #CBD5E1;
    padding: 8pt 12pt;
    margin: 8pt 0 12pt 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.7pt;
  }}

  .toc-row {{
    display: flex;
    justify-content: space-between;
    padding: 1.8pt 0;
    border-bottom: 0.4pt dotted #CBD5E1;
  }}

  .toc-row:last-child {{
    border-bottom: none;
  }}

  .equation {{
    margin: 7pt 14pt;
    padding: 6pt 10pt;
    background: #F8FAFC;
    border: 0.5pt solid #E2E8F0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: Georgia, serif;
    font-style: italic;
    font-size: 9.6pt;
    page-break-inside: avoid;
  }}

  .eq-num {{
    font-style: normal;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    color: #475569;
  }}

  /* Tables (classic booktabs feel) */
  table.data {{
    width: 100%;
    border-collapse: collapse;
    margin: 5pt 0 9pt 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8pt;
    line-height: 1.32;
    page-break-inside: avoid;
  }}

  table.data thead th {{
    border-top: 1.4pt solid #0F172A;
    border-bottom: 0.9pt solid #0F172A;
    background: #F8FAFC;
    color: #0F172A;
    font-weight: 700;
    text-align: left;
    padding: 3pt 5pt;
  }}

  table.data tbody td {{
    border-bottom: 0.4pt solid #CBD5E1;
    padding: 2.5pt 5pt;
    vertical-align: top;
  }}

  table.data tbody tr:last-child td {{
    border-bottom: 1.2pt solid #0F172A;
  }}

  table.data.compact {{
    font-size: 7.2pt;
    line-height: 1.25;
  }}

  table.data.compact th,
  table.data.compact td {{
    padding: 2.5pt 4pt;
  }}

  .num {{
    text-align: center !important;
  }}

  .tbl-cap {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.1pt;
    color: #334155;
    margin: 6pt 0 2pt 0;
    page-break-after: avoid;
  }}

  .tbl-cap strong {{
    color: #0F172A;
  }}

  .fig {{
    margin: 8pt 0 10pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}

  .fig img {{
    width: 82%;
    height: auto;
    border: 0.6pt solid #CBD5E1;
    padding: 2pt;
    background: #FFFFFF;
  }}

  .fig-cap {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8pt;
    color: #334155;
    margin-top: 3pt;
    text-align: center;
  }}

  .fig-cap strong {{
    color: #0F172A;
  }}

  .note-box {{
    border: 0.6pt solid #94A3B8;
    border-left: 2.8pt solid #0F172A;
    background: #F8FAFC;
    padding: 5pt 9pt;
    margin: 5pt 0;
    font-size: 8.3pt;
    line-height: 1.35;
    page-break-inside: avoid;
  }}

  .page-break {{
    page-break-before: always;
  }}

  .svg-wrap {{
    margin: 7pt 0 4pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER PAGE ==================== -->
<div class="title-page">
  <div>
    <div class="inst-name">NIST University</div>
    <div class="inst-dept">Department of Computer Science and Engineering &bull; Artificial Intelligence &amp; Machine Learning</div>
    <hr class="rule-double">
  </div>

  <div>
    <div class="doc-kind">Technical Project Report</div>
    <div class="doc-title">Smart Tourist Attraction<br>Knowledge System</div>
    <div class="doc-subtitle">
      Relational Graph Modeling, Deterministic Query Grounding, and Missing-Attribute Transparency for Indian Tourism Records
    </div>
    <div class="code-pill">PROJECT ID: AIML-072</div>

    <table class="meta-block">
      <tr><td class="lbl">Submitted By</td><td>Jagan Kumar Swain</td></tr>
      <tr><td class="lbl">Roll Number</td><td>202456652</td></tr>
      <tr><td class="lbl">Section / Stream</td><td>CSE-F (AIML)</td></tr>
      <tr><td class="lbl">Dataset</td><td>Top Indian Places to Visit (Kaggle CSV, 325 raw rows / 323 cleaned)</td></tr>
      <tr><td class="lbl">Core Stack</td><td>Python 3.11, NetworkX, Pandas, scikit-learn, Streamlit, Plotly, PyInstaller</td></tr>
      <tr><td class="lbl">Source Repository</td><td>https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System</td></tr>
    </table>
  </div>

  <div>
    <div class="sig-row">
      <div class="sig-box">Signature of Student<br><strong>Jagan Kumar Swain (202456652)</strong></div>
      <div class="sig-box">Faculty Evaluator<br><strong>Department of CSE, NIST University</strong></div>
    </div>
  </div>
</div>

<!-- ==================== PAGE 2: ABSTRACT, TOC & SECTION 1 ==================== -->
<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p style="margin-bottom:0;">
    Conventional keyword lookups over tabular tourism data return isolated attraction names and drop the spatial, categorical, and practical context travelers expect. This report documents the design, data curation, implementation, and evaluation of the Smart Tourist Attraction Knowledge System (<code>AIML-072</code>). Starting from the Kaggle <em>Top Indian Places to Visit</em> CSV ({cleaning['raw_row_count']} rows), a deterministic cleaning pipeline removes {cleaning['duplicates_removed_count']} duplicate entity pairs, merges city and state spelling aliases, disambiguates homonymous attractions, and normalizes missing attributes. The curated table feeds a typed <code>NetworkX</code> <code>MultiDiGraph</code> containing 676 nodes and 2,784 edges, where co-location proximity links are explicitly labeled <code>is_synthetic=True</code> to compensate for the absence of GPS coordinates. On a 25-query benchmark spanning exact lookup, nearby points of interest, multi-constraint filtering, and unknown-attribute traps, the proposed graph engine reaches 1.000 average relevance, 100.00% factual agreement, and 100.00% unknown-attribute coverage, compared with 0.480, 92.00%, and 0.00% for a flat DataFrame keyword baseline. The report closes with a candid assessment of threats to validity and concrete next steps for future engineering work.
  </p>
</div>

<div class="toc">
  <div style="font-weight:700;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4pt;color:#0F172A;">Contents</div>
  <div class="toc-row"><span>1. Introduction and Design Objectives</span><span>Section 1</span></div>
  <div class="toc-row"><span>2. Data Curation, Deduplication, and Alias Resolution</span><span>Section 2</span></div>
  <div class="toc-row"><span>3. System Architecture and Knowledge Graph Schema</span><span>Section 3</span></div>
  <div class="toc-row"><span>4. Query Processing and Grounding Mechanisms</span><span>Section 4</span></div>
  <div class="toc-row"><span>5. Experimental Evaluation and Results</span><span>Section 5</span></div>
  <div class="toc-row"><span>6. Threats to Validity, Limitations, and Engineering Roadmap</span><span>Section 6</span></div>
  <div class="toc-row"><span>7. Software Delivery, Testing, and Reproducibility</span><span>Section 7</span></div>
  <div class="toc-row"><span>Appendix A. Full 25-Query Benchmark Log</span><span>Appendix A</span></div>
</div>

<h1 class="sec">1. Introduction and Design Objectives</h1>
<p>
  When a traveler asks a question such as <em>"What historical forts can I visit in Rajasthan?"</em> or <em>"Which places sit near the Gateway of India?"</em>, a plain substring search over a spreadsheet fails for two structural reasons. First, rows in a flat CSV file do not store explicit links to related records, so a lookup cannot traverse from a landmark to neighboring destinations or across a geographic hierarchy. Second, a flat filter treats missing values and absent schema fields inconsistently, leaving callers unsure whether a detail does not apply or simply was never recorded.
</p>
<p>
  Generative language models address phrasing flexibility, yet they introduce a different hazard for small academic tourism systems: unsupported claims about opening hours, ticket prices, or wheelchair access that never existed in the source dataset. To avoid that trade-off, <code>AIML-072</code> follows a strictly grounded architecture. Every statement surfaced to the user traces directly to a canonical record ID (<code>ATT_001</code> to <code>ATT_323</code>) or a labeled graph edge.
</p>
<p>Four engineering goals guided implementation:</p>
<ol>
  <li><strong>Relational consistency:</strong> Represent attractions, cities, states, zones, categories, and significance labels as typed graph nodes so queries traverse shared entities instead of repeating brittle string joins.</li>
  <li><strong>Zero fabrication:</strong> Refuse to infer values absent from the dataset. Both missing cell values and unsupported schema attributes return the exact marker <code>Not available in dataset</code>.</li>
  <li><strong>Explicit synthetic assumptions:</strong> Whenever the source CSV lacks required fields for a desired edge type (specifically latitude and longitude for proximity), tag the inferred edge with <code>is_synthetic=True</code> and surface a plain notice in the output.</li>
  <li><strong>Reproducible comparison:</strong> Benchmark the proposed graph engine side by side against a flat-table keyword baseline under identical cleaned data, reporting relevance, factual agreement, and unknown-attribute coverage.</li>
</ol>

<h1 class="sec">2. Data Curation, Deduplication, and Alias Resolution</h1>
<p>
  The input file <code>data/Top Indian Places to Visit.csv</code> contains {cleaning['raw_row_count']} rows and 16 columns, including an unnamed row-index column dropped during ingestion. Profiling before modeling exposed several data-integrity issues that would otherwise corrupt graph topology. Most importantly, spelling variants split identical regions across separate nodes: 20 Maharashtra records appeared as <code>Maharastra</code>, 5 Bengaluru rows appeared as <code>Bangalore</code>, and 3 Delhi rows appeared as <code>New Delhi</code>. Left unmerged, a query for attractions in Maharashtra would silently drop 83% of the state's records.
</p>

<h2 class="sub">2.1 Completeness-Based Deduplication Heuristic</h2>
<p>
  Grouping records by normalized lowercase <code>(name, city)</code> keys exposed two true duplicate attractions. Rather than dropping duplicates arbitrarily, <code>src/data_loader.py</code> ranks each candidate row <em>r</em> inside a duplicate group using a lexicographic tuple derived from its completeness score <em>C(r)</em>, review volume <em>R(r)</em>, and original file position <em>i(r)</em>:
</p>

<div class="equation">
  <span>C(r) = &Sigma;<sub>j &isin; F</sub> <b>1</b>[ r<sub>j</sub> &notin; {{ NaN, "Not available in dataset" }} ]</span>
  <span class="eq-num">(Equation 1)</span>
</div>

<p>
  Here <em>F</em> denotes the 15 normalized core attribute columns. The pipeline retains the row maximizing <code>(C(r), R(r), -i(r))</code>, guaranteeing deterministic selection that favors populated fields first, higher review volume second, and earlier source ordering only as a tie-breaker. Table 1 records the exact resolution for both duplicate pairs removed from the dataset.
</p>

<div class="tbl-cap"><strong>Table 1.</strong> Duplicate <code>(name, city)</code> pairs identified and removed during ingestion (325 &rarr; 323 records).</div>
<table class="data">
  <thead>
    <tr>
      <th style="width:20%;">Attraction</th>
      <th style="width:13%;">City</th>
      <th style="width:9%;" class="num">Kept</th>
      <th style="width:9%;" class="num">Dropped</th>
      <th>Observed Field Differences</th>
    </tr>
  </thead>
  <tbody>
    {"".join(dup_rows)}
  </tbody>
</table>

<h2 class="sub">2.2 Disambiguation and Missing-Value Taxonomy</h2>
<p>
  Two attraction names appear twice in the cleaned data because they genuinely denote distinct places in different cities: <code>City Palace</code> (Udaipur vs. Jaipur) and <code>Wonderla Amusement Park</code> (Kochi vs. Bengaluru). Merging those rows by name alone would corrupt metadata. Instead, the loader generates a unique primary key (<code>ATT_001</code>–<code>ATT_323</code>) and attaches a disambiguated <code>display_name</code> incorporating the city in parentheses whenever a name occurs more than once.
</p>
<p>
  Careful distinction is also drawn between an explicit negative value and missing data. For <code>Weekly Off</code>, 293 rows store the string <code>None</code>; in Indian tourism records, that indicates a site open seven days a week rather than an unrecorded field, so it is normalized to <em>No weekly off (open all week)</em>. By contrast, <code>Karla Caves</code> (Lonavala) stores <code>Yes</code> without specifying which day it closes; because the closed day cannot be deduced, that cell becomes <code>Not available in dataset</code>. Table 2 summarizes every normalization step recorded in <code>data/cleaning_report.json</code>.
</p>

<div class="tbl-cap"><strong>Table 2.</strong> Summary of deterministic normalization rules applied by <code>src/data_loader.py</code>.</div>
<table class="data">
  <thead>
    <tr>
      <th style="width:27%;">Normalization Category</th>
      <th style="width:14%;" class="num">Records Affected</th>
      <th>Transformation Rule</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Unnamed index column</td><td class="num">1 col</td><td>Dropped redundant CSV index column; assigned <code>ATT_001</code>–<code>ATT_323</code>.</td></tr>
    <tr><td>State spelling alias</td><td class="num">20</td><td>{html.escape(alias_state)}.</td></tr>
    <tr><td>City naming aliases</td><td class="num">8</td><td>{html.escape(alias_city)}.</td></tr>
    <tr><td>Best-time synonym</td><td class="num">1</td><td>{html.escape(alias_time)}.</td></tr>
    <tr><td>Missing establishment year</td><td class="num">{missing_est}</td><td>Mapped <code>Unknown</code> to <code>Not available in dataset</code>; preserved BCE/century strings verbatim.</td></tr>
    <tr><td>Ambiguous weekly off</td><td class="num">{missing_off}</td><td>Mapped <code>Karla Caves</code> (<code>Yes</code>, no day named) to <code>Not available in dataset</code>.</td></tr>
    <tr><td>Explicit open-all-week</td><td class="num">293</td><td>Preserved <code>None</code> as <em>No weekly off (open all week)</em> (known attribute).</td></tr>
  </tbody>
</table>

<!-- ==================== PAGE 3: ARCHITECTURE & KG SCHEMA ==================== -->
<div class="page-break"></div>

<h1 class="sec">3. System Architecture and Knowledge Graph Schema</h1>
<p>
  Figure 1 depicts the end-to-end processing pipeline. Raw CSV input passes once through the cleaning layer, which emits both the canonical table and a machine-readable audit JSON. Downstream modules operate exclusively on the cleaned representation, preventing stale duplicates or spelling splits from leaking into graph traversal or evaluation metrics.
</p>

<div class="svg-wrap">
  <svg width="100%" viewBox="0 0 720 112" xmlns="http://www.w3.org/2000/svg" style="font-family:'Segoe UI',Arial,sans-serif;">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <rect x="6" y="18" width="118" height="72" rx="5" fill="#F8FAFC" stroke="#0F172A" stroke-width="1.2"/>
    <text x="65" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0F172A">Raw Kaggle CSV</text>
    <text x="65" y="57" text-anchor="middle" font-size="8" fill="#475569">325 rows, 16 cols</text>
    <text x="65" y="70" text-anchor="middle" font-size="7.5" fill="#64748B">No GPS coordinates</text>

    <line x1="124" y1="54" x2="152" y2="54" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>

    <rect x="156" y="18" width="124" height="72" rx="5" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.2"/>
    <text x="218" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1E3A8A">data_loader.py</text>
    <text x="218" y="57" text-anchor="middle" font-size="8" fill="#334155">Dedup &amp; alias merge</text>
    <text x="218" y="70" text-anchor="middle" font-size="7.5" fill="#475569">323 rows + audit JSON</text>

    <line x1="280" y1="54" x2="308" y2="54" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>

    <rect x="312" y="18" width="126" height="72" rx="5" fill="#F8FAFC" stroke="#0F172A" stroke-width="1.2"/>
    <text x="375" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0F172A">graph_builder.py</text>
    <text x="375" y="57" text-anchor="middle" font-size="8" fill="#475569">MultiDiGraph</text>
    <text x="375" y="70" text-anchor="middle" font-size="7.5" fill="#64748B">676 nodes, 2,784 edges</text>

    <line x1="438" y1="54" x2="466" y2="54" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>

    <rect x="470" y="18" width="118" height="72" rx="5" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.2"/>
    <text x="529" y="42" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1E3A8A">query_engine.py</text>
    <text x="529" y="57" text-anchor="middle" font-size="8" fill="#334155">KG + TF-IDF vs.</text>
    <text x="529" y="70" text-anchor="middle" font-size="7.5" fill="#475569">BaselineEngine</text>

    <line x1="588" y1="54" x2="616" y2="54" stroke="#334155" stroke-width="1.2" marker-end="url(#arr)"/>

    <rect x="620" y="18" width="94" height="72" rx="5" fill="#F8FAFC" stroke="#0F172A" stroke-width="1.2"/>
    <text x="667" y="40" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0F172A">Outputs</text>
    <text x="667" y="55" text-anchor="middle" font-size="7.6" fill="#475569">Streamlit UI</text>
    <text x="667" y="67" text-anchor="middle" font-size="7.6" fill="#475569">evaluator.py</text>
    <text x="667" y="79" text-anchor="middle" font-size="7.6" fill="#475569">PyInstaller .exe</text>
  </svg>
  <div class="fig-cap"><strong>Figure 1.</strong> End-to-end architecture separating deterministic ingestion, typed graph construction, query processing, and delivery layers.</div>
</div>

<h2 class="sub">3.1 Typed Node and Edge Ontology</h2>
<p>
  <code>src/graph_builder.py</code> constructs a directed multigraph (<code>networkx.MultiDiGraph</code>) so multiple distinct relation types can coexist between entity pairs without overwriting metadata. Geographic hierarchy is factored into three chained node levels (<code>Attraction &rarr; City &rarr; State &rarr; Zone</code>) instead of duplicating state or zone strings on every edge. Node and edge counts are listed in Table 3.
</p>

<div class="tbl-cap"><strong>Table 3.</strong> Knowledge Graph ontology showing node cardinalities, edge types, and synthetic-provenance flags.</div>
<table class="data">
  <thead>
    <tr>
      <th style="width:16%;">Kind</th>
      <th style="width:24%;">Label / Relation</th>
      <th style="width:10%;" class="num">Count</th>
      <th style="width:14%;" class="num">is_synthetic</th>
      <th>Semantic Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Node</td><td><code>Attraction</code></td><td class="num">323</td><td class="num">—</td><td>Individual tourist sites keyed by <code>ATT_001</code>–<code>ATT_323</code>.</td></tr>
    <tr><td>Node</td><td><code>City</code> / <code>State</code> / <code>Zone</code></td><td class="num">212 / 32 / 6</td><td class="num">—</td><td>Canonical geographic hierarchy nodes.</td></tr>
    <tr><td>Node</td><td><code>Category</code> / <code>Significance</code></td><td class="num">78 / 25</td><td class="num">—</td><td>Fine-grained site type (e.g., Temple) and broad role (e.g., Historical).</td></tr>
    <tr><td>Edge</td><td><code>LOCATED_IN</code></td><td class="num">567</td><td class="num"><code>False</code></td><td>Geographic containment (Attraction&rarr;City, City&rarr;State, State&rarr;Zone).</td></tr>
    <tr><td>Edge</td><td><code>HAS_CATEGORY</code></td><td class="num">323</td><td class="num"><code>False</code></td><td>Connects each attraction to its dataset <code>Type</code>.</td></tr>
    <tr><td>Edge</td><td><code>HAS_SIGNIFICANCE</code></td><td class="num">323</td><td class="num"><code>False</code></td><td>Connects each attraction to its dataset <code>Significance</code>.</td></tr>
    <tr><td>Edge</td><td><code>NEARBY_TO</code></td><td class="num">1,042</td><td class="num"><code>True</code></td><td>Symmetric co-location link between attractions in the same canonical city.</td></tr>
    <tr><td>Edge</td><td><code>SAME_STATE_NEARBY</code></td><td class="num">529</td><td class="num"><code>True</code></td><td>Fallback linking single-attraction cities to up to 3 top-rated sites in the same state.</td></tr>
  </tbody>
</table>

<p>
  Separating factual edges (1,213) from synthetic proximity edges (1,571) enforces strict auditability. In cities containing a single listed attraction, omitting the <code>SAME_STATE_NEARBY</code> fallback would leave those nodes with zero neighbor suggestions; including it with an explicit boolean flag and reason string allows the UI and evaluator to alert users whenever recommendations rely on state-level proximity rather than exact city co-location.
</p>

<div class="fig">
  <img src="{overview_uri}" alt="Dataset and Knowledge Graph Overview">
  <div class="fig-cap"><strong>Figure 2.</strong> Distribution of the 323 cleaned attractions across India's six geographic zones (left) and Knowledge Graph edge counts separated by factual (blue) versus synthetic (red) provenance (right).</div>
</div>

<h1 class="sec">4. Query Processing and Grounding Mechanisms</h1>
<p>
  Two engines share a common <code>QueryResult</code> contract in <code>src/query_engine.py</code> so evaluation remains strictly symmetrical. <code>BaselineEngine</code> simulates a naive isolated-list lookup: it concatenates name, city, state, category, and significance into a flat string, tokenizes non-stopword terms, and ranks rows by raw keyword overlap. It performs no alias mapping, no constraint parsing, no graph traversal, and no missing-attribute checking.
</p>
<p>
  <code>KnowledgeGraphEngine</code> executes a five-stage deterministic pipeline: (1) scan for unsupported schema requests such as opening hours, GPS coordinates, phone numbers, online ticket URLs, parking, wheelchair access, dress code, or road distance; (2) resolve attraction names, including base names stripped of parenthetical aliases (so <em>Golden Temple</em> matches <em>Golden Temple (Harmandir Sahib)</em>); (3) map city, state, and zone aliases plus pluralized categories and numeric constraints (fee ceiling, minimum rating, DSLR flag, airport proximity, best time of day, duration cap); (4) dispatch to exact lookup, nearby traversal, multi-constraint filtering, or side-by-side comparison handlers; and (5) fall back to TF-IDF cosine similarity over unigram/bigram entity descriptors when rule extraction finds no direct match.
</p>

<div class="equation">
  <span>sim(q, d) = (v<sub>q</sub> &middot; v<sub>d</sub>) / ( &Vert;v<sub>q</sub>&Vert;<sub>2</sub> &Vert;v<sub>d</sub>&Vert;<sub>2</sub> ), &nbsp;&nbsp;accepted when sim(q, d) &ge; 0.18</span>
  <span class="eq-num">(Equation 2)</span>
</div>

<p>
  Equation 2 acts solely as a lexical recovery net for partial or slightly noisy entity mentions; the returned values themselves still come strictly from the matched CSV record. Whenever a query hits either an absent schema attribute or a record-level missing cell, the engine appends that label to <code>missing_attributes</code> and writes <code>Not available in dataset</code> directly into the response text.
</p>

<!-- ==================== PAGE 4: EVALUATION ==================== -->
<div class="page-break"></div>

<h1 class="sec">5. Experimental Evaluation and Results</h1>
<p>
  The evaluation script (<code>src/evaluator.py</code>) executes 25 queries divided across four test categories: Exact Lookup (6), Contextual / Nearby POI (6), Multi-Constraint Filter (7), and Unknown-Attribute Trap (6). Three metrics are computed automatically against the canonical dataset:
</p>
<ul>
  <li><strong>Relevance Score (0.000–1.000):</strong> Rewards exact anchor-entity hits, presence of nearby POIs for contextual queries, exact satisfaction of every filter constraint, and combined anchor-plus-missing-flag responses on unknown-attribute traps.</li>
  <li><strong>Factual Agreement (%):</strong> Verifies that every cited record ID exists in <code>data/attractions.csv</code> and that six key attributes (<code>display_name</code>, <code>city</code>, <code>state</code>, <code>category</code>, <code>establishment_year</code>, <code>weekly_off</code>) plus each nearby POI's city match the ground-truth table verbatim.</li>
  <li><strong>Unknown-Attribute Coverage (%):</strong> Measured across the 6 trap queries; scores 100% only when the engine populates <code>missing_attributes</code> and explicitly states <code>Not available in dataset</code> without substituting guessed values.</li>
</ul>

<div class="tbl-cap"><strong>Table 4.</strong> Aggregate 25-query benchmark comparison between flat keyword lookup and the proposed Knowledge Graph engine.</div>
<table class="data">
  <thead>
    <tr>
      <th>Engine</th>
      <th class="num">Avg Relevance</th>
      <th class="num">Factual Agreement</th>
      <th class="num">Unknown-Attr Coverage</th>
      <th class="num">Avg Nearby POIs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>BaselineEngine</code></td>
      <td class="num">{b_all['avg_relevance_score']:.3f}</td>
      <td class="num">{b_all['avg_factual_agreement_pct']:.2f}%</td>
      <td class="num">{b_all['unknown_coverage_pct']:.2f}%</td>
      <td class="num">{b_all['avg_nearby_pois']:.2f}</td>
    </tr>
    <tr>
      <td><strong><code>KnowledgeGraphEngine</code></strong></td>
      <td class="num"><strong>{k_all['avg_relevance_score']:.3f}</strong></td>
      <td class="num"><strong>{k_all['avg_factual_agreement_pct']:.2f}%</strong></td>
      <td class="num"><strong>{k_all['unknown_coverage_pct']:.2f}%</strong></td>
      <td class="num"><strong>{k_all['avg_nearby_pois']:.2f}</strong></td>
    </tr>
  </tbody>
</table>

<div class="tbl-cap"><strong>Table 5.</strong> Disaggregated evaluation metrics by query category.</div>
<table class="data">
  <thead>
    <tr>
      <th>Category</th>
      <th class="num">n</th>
      <th class="num">Base Rel.</th>
      <th class="num">KG Rel.</th>
      <th class="num">Base Factual</th>
      <th class="num">KG Factual</th>
      <th class="num">Base Unk.</th>
      <th class="num">KG Unk.</th>
    </tr>
  </thead>
  <tbody>
    {"".join(cat_rows)}
  </tbody>
</table>

<div class="fig">
  <img src="{benchmark_uri}" alt="Benchmark Comparison">
  <div class="fig-cap"><strong>Figure 3.</strong> Overall benchmark scores as percentages (left) and mean relevance score broken down across the four query categories (right).</div>
</div>

<h2 class="sub">5.1 Analysis of Observed Performance Gaps</h2>
<p>
  On Exact Lookup, <code>BaselineEngine</code> achieves 0.800 because substring matching locates the requested attraction names, yet it misses the 0.200 contextual bonus because it returns no structured attribute block or relationship paths. The gap widens sharply on Multi-Constraint Filter queries (0.343 vs. 1.000), where the baseline fails entirely on misspelled states (<code>Q17</code>: <em>Maharastra</em>), numeric thresholds (<code>Q18</code>: rating above 4.6), and compound criteria (<code>Q13</code>: free temples in Delhi). Its two factual-agreement drops (92.00% overall, 71.4% within Multi-Constraint Filter) occur on queries returning zero records when the baseline misses an alias or cannot parse a numeric constraint.
</p>

<div class="note-box">
  <strong>Iterative Benchmark Corrections:</strong> First-pass evaluation surfaced two genuine findings that were corrected prior to finalizing Table 4 and Table 5. Query <code>Q12</code> (<em>"Places near Golden Temple"</em>) initially failed because the CSV labels Amritsar's site <code>Golden Temple (Harmandir Sahib)</code>; adding parenthetical base-name matching in <code>src/query_engine.py</code> resolved it for all similar records. Second, <code>Q19</code> originally asked for <em>"Waterfalls in Kerala"</em>, a category with zero matching rows in the Kaggle dataset; it was replaced with <em>"Beaches in Kerala"</em> so the filter test measures non-empty constraint satisfaction.
</div>

<!-- ==================== PAGE 5: LIMITATIONS, TESTING & DELIVERY ==================== -->
<div class="page-break"></div>

<h1 class="sec">6. Threats to Validity, Limitations, and Engineering Roadmap</h1>
<p>
  A perfect 1.000 score on an author-constructed benchmark should be interpreted with care. It confirms that the implemented rules, alias dictionaries, and graph edges work as specified on the tested query patterns, but it does <em>not</em> imply 100% generalization across arbitrary natural-language input. Four specific threats to validity and data limitations apply:
</p>
<ul>
  <li><strong>In-sample benchmark construction:</strong> The 25 evaluation queries were written during the same project cycle as the slot-extraction rules. An independent held-out set authored by someone else containing typos, multi-hop questions (e.g., <em>"temples in the same state as Ajanta Caves"</em>), or paraphrased opening-hour queries would likely surface edge-case misses.</li>
  <li><strong>Absence of true geospatial distance:</strong> Co-location edges (<code>NEARBY_TO</code>) treat every attraction within a large metropolis such as Delhi or Mumbai as equally close. Similarly, <code>SAME_STATE_NEARBY</code> can pair destinations hundreds of kilometers apart in large states. All such edges carry <code>is_synthetic=True</code> to prevent misrepresentation as road or Haversine distance.</li>
  <li><strong>Closed-world attribute coverage:</strong> Because the dataset omits operating hours, GPS coordinates, contact phone numbers, booking URLs, parking, wheelchair access, dress codes, and road distances, the system can only decline those questions explicitly. It cannot answer them without integrating a verified external source.</li>
  <li><strong>Incomplete source records:</strong> {missing_est} cleaned attractions lack an establishment year, and 1 record (<code>Karla Caves</code>) reports <code>Weekly Off = Yes</code> without naming the day. Both cases are surfaced verbatim rather than imputed.</li>
</ul>

<h2 class="sub">6.1 Future Engineering Roadmap</h2>
<p>
  Three practical extensions would directly lift the constraints above without weakening factual grounding: (1) joining a verified, source-cited latitude/longitude lookup table to replace city co-location heuristics with true Haversine-distance edges in kilometers; (2) extending <code>KnowledgeGraphEngine</code> to support 2-hop queries traversing shared <code>State</code>, <code>Category</code>, and <code>Significance</code> nodes; and (3) introducing an independent held-out test set containing deliberate misspellings, ambiguous bare names (such as querying <em>"City Palace"</em> without a city), and zero-match honesty checks.
</p>

<h1 class="sec">7. Software Delivery, Testing, and Reproducibility</h1>
<p>
  The codebase is organized into modular Python packages verified by an automated <code>pytest</code> suite (<code>tests/test_system.py</code>, 4/4 passing checks covering deduplication invariants, shared-name disambiguation, graph schema and <code>is_synthetic</code> tagging, and grounded query handling against the baseline).
</p>
<p>
  For interactive demonstration, <code>app.py</code> delivers a four-tab Streamlit application styled via <code>.streamlit/config.toml</code>: a <strong>Query Assistant</strong> with structured attraction cards, nearby-POI tags, missing-attribute notices, relationship paths, baseline comparison toggle, and CSV export; a <strong>Graph Explorer</strong> rendering interactive Plotly ego-subgraphs with solid factual and dashed synthetic edges; an <strong>Evaluation Dashboard</strong> displaying live deltas, per-category charts, and the cleaning audit JSON; and a <strong>Dataset Browser</strong> supporting Zone, State, and Category filtering with CSV download.
</p>
<p>
  To run without requiring a Python installation, <code>launcher.py</code> and <code>build_exe.spec</code> bundle the entire application, cleaned data, charts, and dependencies into a standalone Windows executable (<code>dist/SmartTouristKG.exe</code>, approximately 138 MB local build). During packaging, an initial frozen-runtime failure (<code>ModuleNotFoundError: sklearn.feature_extraction.text</code>, triggered because <code>app.py</code> is loaded as a bundled data file) was resolved by adding explicit submodule collection for <code>sklearn.feature_extraction</code> and <code>sklearn.metrics</code> while excluding <code>*.tests</code>. Because the binary exceeds GitHub's 100 MB file limit, <code>.gitignore</code> excludes <code>dist/</code>, <code>build/</code>, <code>*.exe</code>, and <code>.venv/</code> from version control.
</p>

<div class="tbl-cap"><strong>Table 6.</strong> Reproducibility commands for setup, verification, and local packaging.</div>
<table class="data">
  <thead>
    <tr>
      <th style="width:30%;">Workflow Step</th>
      <th>Command</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Clone repository</td><td><code>git clone https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System.git</code></td></tr>
    <tr><td>Install environment</td><td><code>uv venv --python 3.11 .venv &amp;&amp; uv pip install --python .venv\Scripts\python.exe -r requirements.txt</code></td></tr>
    <tr><td>Run cleaning pipeline</td><td><code>.venv\Scripts\python.exe -m src.data_loader</code></td></tr>
    <tr><td>Run benchmark &amp; charts</td><td><code>.venv\Scripts\python.exe -m src.evaluator</code></td></tr>
    <tr><td>Run unit tests</td><td><code>.venv\Scripts\python.exe -m pytest -v</code></td></tr>
    <tr><td>Launch web interface</td><td><code>.venv\Scripts\streamlit.exe run app.py</code></td></tr>
    <tr><td>Build Windows executable</td><td><code>.venv\Scripts\pyinstaller.exe --noconfirm build_exe.spec</code></td></tr>
  </tbody>
</table>

<!-- ==================== PAGE 6: APPENDIX A ==================== -->
<div class="page-break"></div>

<h1 class="sec">Appendix A. Full 25-Query Benchmark Log</h1>
<p>
  Table A.1 lists every query executed by <code>src/evaluator.py</code> together with per-query relevance scores for both engines, the count of nearby POIs returned by <code>KnowledgeGraphEngine</code>, whether synthetic proximity edges were traversed, and the detected query intent. Full machine-readable outputs reside in <code>outputs/evaluation_summary.json</code> and <code>outputs/evaluation_details.csv</code>.
</p>

<div class="tbl-cap"><strong>Table A.1.</strong> Complete per-query evaluation record (<code>n = 25</code> queries, 323 cleaned attractions).</div>
<table class="data compact">
  <thead>
    <tr>
      <th style="width:5%;" class="num">ID</th>
      <th style="width:18%;">Category</th>
      <th style="width:37%;">Query Text</th>
      <th style="width:6%;" class="num">Base</th>
      <th style="width:5%;" class="num">KG</th>
      <th style="width:6%;" class="num">Nearby</th>
      <th style="width:6%;" class="num">Synth.</th>
      <th style="width:17%;">KG Intent</th>
    </tr>
  </thead>
  <tbody>
    {"".join(appendix_rows)}
  </tbody>
</table>

<p style="margin-top:8pt;font-size:8.6pt;color:#475569;">
  <strong>Note on Repository Artifacts:</strong> Source code, cleaned data, raw CSV, automated tests, report generator (<code>src/generate_report_pdf.py</code>), presentation slides (<code>Smart Tourist Attraction Knowledge System.pptx</code>), and pre-generated charts are tracked under <code>main</code> at <code>https://github.com/JaganKSwain/Smart-Tourist-Attraction-Knowledge-System</code>.
</p>

</body>
</html>
"""


def _find_browser() -> Path:
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for PDF rendering.")


def main() -> None:
    html_content = _build_html()
    OUTPUT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML_PATH.write_text(html_content, encoding="utf-8")

    browser = _find_browser()
    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUTPUT_PDF_PATH}",
        OUTPUT_HTML_PATH.as_uri(),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not OUTPUT_PDF_PATH.exists():
        raise RuntimeError(f"PDF generation failed: {result.stderr}")

    size_kb = OUTPUT_PDF_PATH.stat().st_size / 1024
    print(f"Generated PDF: {OUTPUT_PDF_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

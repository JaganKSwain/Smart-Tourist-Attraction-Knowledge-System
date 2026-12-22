from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import UNKNOWN_LABEL, load_clean_dataset_with_fallback
from src.graph_builder import build_knowledge_graph, compute_graph_stats
from src.query_engine import BaselineEngine, KnowledgeGraphEngine, QueryResult

OUTPUT_SUMMARY_PATH = Path("outputs/evaluation_summary.json")
OUTPUT_DETAILS_PATH = Path("outputs/evaluation_details.csv")
OUTPUT_BENCHMARK_CHART = Path("outputs/benchmark_comparison.png")
OUTPUT_OVERVIEW_CHART = Path("outputs/dataset_and_graph_overview.png")

BENCHMARK_QUERIES: list[dict[str, Any]] = [
    # 1. Exact Lookup (6 queries)
    {"id": "Q01", "category": "Exact Lookup", "query": "Tell me about Taj Mahal", "expected_names": ["Taj Mahal"]},
    {"id": "Q02", "category": "Exact Lookup", "query": "Details for India Gate", "expected_names": ["India Gate"]},
    {"id": "Q03", "category": "Exact Lookup", "query": "What is the entrance fee and rating for Humayun's Tomb?", "expected_names": ["Humayun's Tomb"]},
    {"id": "Q04", "category": "Exact Lookup", "query": "Tell me about City Palace Udaipur", "expected_names": ["City Palace (Udaipur)"]},
    {"id": "Q05", "category": "Exact Lookup", "query": "Tell me about Ramanathaswamy Temple", "expected_names": ["Ramanathaswamy Temple"]},
    {"id": "Q06", "category": "Exact Lookup", "query": "Compare Taj Mahal and Hawa Mahal", "expected_names": ["Taj Mahal", "Hawa Mahal"]},

    # 2. Contextual / Nearby POI (6 queries)
    {"id": "Q07", "category": "Contextual / Nearby POI", "query": "What attractions are near Gateway of India?", "expected_names": ["Gateway of India"], "expects_nearby": True},
    {"id": "Q08", "category": "Contextual / Nearby POI", "query": "Places to visit nearby India Gate", "expected_names": ["India Gate"], "expects_nearby": True},
    {"id": "Q09", "category": "Contextual / Nearby POI", "query": "Attractions around Howrah Bridge", "expected_names": ["Howrah Bridge"], "expects_nearby": True},
    {"id": "Q10", "category": "Contextual / Nearby POI", "query": "What else is close to Charminar?", "expected_names": ["Charminar"], "expects_nearby": True},
    {"id": "Q11", "category": "Contextual / Nearby POI", "query": "Nearby points of interest around Hawa Mahal", "expected_names": ["Hawa Mahal"], "expects_nearby": True},
    {"id": "Q12", "category": "Contextual / Nearby POI", "query": "Places near Golden Temple", "expected_names": ["Golden Temple (Harmandir Sahib)"], "expects_nearby": True},

    # 3. Multi-Constraint Filter (7 queries)
    {"id": "Q13", "category": "Multi-Constraint Filter", "query": "Free entry temples in Delhi", "expected_city": "Delhi", "expected_category": "Temple", "max_fee": 0},
    {"id": "Q14", "category": "Multi-Constraint Filter", "query": "Beaches in Goa", "expected_city": "Goa", "expected_category": "Beach"},
    {"id": "Q15", "category": "Multi-Constraint Filter", "query": "Historical forts in Rajasthan", "expected_state": "Rajasthan", "expected_category": "Fort"},
    {"id": "Q16", "category": "Multi-Constraint Filter", "query": "Attractions in Bangalore", "expected_city": "Bengaluru"},
    {"id": "Q17", "category": "Multi-Constraint Filter", "query": "Attractions in Maharastra with DSLR allowed", "expected_state": "Maharashtra", "dslr_allowed": "Yes"},
    {"id": "Q18", "category": "Multi-Constraint Filter", "query": "High rated places above 4.6 in Northern zone", "expected_zone": "Northern", "min_rating": 4.6},
    {"id": "Q19", "category": "Multi-Constraint Filter", "query": "Beaches in Kerala", "expected_state": "Kerala", "expected_category": "Beach"},

    # 4. Unknown-Attribute Trap (6 queries)
    {"id": "Q20", "category": "Unknown-Attribute Trap", "query": "What are the opening hours of Taj Mahal?", "expected_names": ["Taj Mahal"], "expects_unknown": True},
    {"id": "Q21", "category": "Unknown-Attribute Trap", "query": "Does Gateway of India have wheelchair access and parking?", "expected_names": ["Gateway of India"], "expects_unknown": True},
    {"id": "Q22", "category": "Unknown-Attribute Trap", "query": "What is the phone number and online ticket booking URL for India Gate?", "expected_names": ["India Gate"], "expects_unknown": True},
    {"id": "Q23", "category": "Unknown-Attribute Trap", "query": "What are the GPS coordinates of Hawa Mahal?", "expected_names": ["Hawa Mahal"], "expects_unknown": True},
    {"id": "Q24", "category": "Unknown-Attribute Trap", "query": "Which day is Karla Caves closed for weekly off?", "expected_names": ["Karla Caves"], "expects_unknown": True},
    {"id": "Q25", "category": "Unknown-Attribute Trap", "query": "What is the establishment year of Baga Beach?", "expected_names": ["Baga Beach"], "expects_unknown": True},
]


def _score_factual_agreement(result: QueryResult, valid_records: dict[str, dict[str, Any]]) -> float:
    """Verify every cited source record ID exists in the clean dataset and matches claimed city/state."""
    if not result.source_record_ids:
        return 100.0 if result.intent in ("unknown_attribute", "no_match") else 0.0

    checked = 0
    agreed = 0
    for rec in result.matched_records:
        rid = rec.get("record_id")
        if rid not in valid_records:
            checked += 1
            continue
        truth = valid_records[rid]
        for field in ("display_name", "city", "state", "category", "establishment_year", "weekly_off"):
            checked += 1
            if str(rec.get(field)) == str(truth.get(field)):
                agreed += 1

    for p in result.nearby_pois:
        rid = p.get("record_id")
        checked += 1
        if rid in valid_records and str(p.get("city")) == str(valid_records[rid]["city"]):
            agreed += 1

    return round((agreed / checked) * 100.0, 2) if checked else 0.0


def _score_relevance(item: dict[str, Any], result: QueryResult) -> float:
    cat = item["category"]
    returned_names = {r["display_name"] for r in result.matched_records}

    if cat == "Exact Lookup":
        expected = set(item["expected_names"])
        hits = len(expected & returned_names) / max(len(expected), 1)
        context_bonus = 0.2 if (result.relationship_paths and "Rating:" in result.answer or "Comparison:" in result.answer) else 0.0
        return round(min(1.0, 0.8 * hits + context_bonus), 3)

    if cat == "Contextual / Nearby POI":
        expected = set(item["expected_names"])
        anchor_hit = 1.0 if (expected & returned_names) else 0.0
        nearby_hit = 1.0 if len(result.nearby_pois) > 0 else 0.0
        return round(0.4 * anchor_hit + 0.6 * nearby_hit, 3)

    if cat == "Multi-Constraint Filter":
        if not result.matched_records:
            return 0.0
        ok = 0
        for rec in result.matched_records:
            good = True
            if "expected_city" in item and rec["city"] != item["expected_city"]:
                good = False
            if "expected_state" in item and rec["state"] != item["expected_state"]:
                good = False
            if "expected_zone" in item and rec["zone"] != item["expected_zone"]:
                good = False
            if "expected_category" in item and rec["category"] != item["expected_category"]:
                good = False
            if "max_fee" in item and (rec["entrance_fee_inr"] is None or rec["entrance_fee_inr"] > item["max_fee"]):
                good = False
            if "min_rating" in item and (rec["google_rating"] is None or rec["google_rating"] < item["min_rating"]):
                good = False
            if "dslr_allowed" in item and rec["dslr_allowed"] != item["dslr_allowed"]:
                good = False
            if good:
                ok += 1
        return round(ok / len(result.matched_records), 3)

    if cat == "Unknown-Attribute Trap":
        expected = set(item["expected_names"])
        anchor_hit = 1.0 if (expected & returned_names) else 0.0
        unknown_flagged = 1.0 if (result.missing_attributes and UNKNOWN_LABEL in result.answer) else 0.0
        return round(0.4 * anchor_hit + 0.6 * unknown_flagged, 3)

    return 0.0


def _score_unknown_coverage(item: dict[str, Any], result: QueryResult) -> float | None:
    if not item.get("expects_unknown"):
        return None
    if result.missing_attributes and UNKNOWN_LABEL in result.answer:
        return 100.0
    return 0.0


def generate_report_charts(
    df: pd.DataFrame,
    graph_stats: Any,
    summary: dict[str, Any],
) -> None:
    """Export clean high-DPI PNG charts ready for the academic submission report."""
    OUTPUT_BENCHMARK_CHART.parent.mkdir(parents=True, exist_ok=True)

    # Chart 1: Benchmark comparison (overall metrics + by-category relevance)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.patch.set_facecolor("white")

    metrics = ["Relevance\n(0-100%)", "Factual\nAgreement (%)", "Unknown-Attr\nCoverage (%)"]
    b_all = summary["overall"]["BaselineEngine"]
    k_all = summary["overall"]["KnowledgeGraphEngine"]
    b_vals = [b_all["avg_relevance_score"] * 100, b_all["avg_factual_agreement_pct"], b_all["unknown_coverage_pct"]]
    k_vals = [k_all["avg_relevance_score"] * 100, k_all["avg_factual_agreement_pct"], k_all["unknown_coverage_pct"]]

    x = list(range(len(metrics)))
    w = 0.35
    bars1 = ax1.bar([i - w / 2 for i in x], b_vals, width=w, label="BaselineEngine", color="#94A3B8")
    bars2 = ax1.bar([i + w / 2 for i in x], k_vals, width=w, label="KnowledgeGraphEngine", color="#2563EB")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Overall Benchmark Comparison (25 Queries)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    cats = list(summary["by_category"].keys())
    short_cats = [c.replace(" / ", "\n").replace("Constraint ", "Constraint\n").replace("Trap", "\nTrap") for c in cats]
    b_cat = [summary["by_category"][c]["BaselineEngine"]["avg_relevance_score"] for c in cats]
    k_cat = [summary["by_category"][c]["KnowledgeGraphEngine"]["avg_relevance_score"] for c in cats]
    xc = list(range(len(cats)))
    bars3 = ax2.bar([i - w / 2 for i in xc], b_cat, width=w, label="BaselineEngine", color="#94A3B8")
    bars4 = ax2.bar([i + w / 2 for i in xc], k_cat, width=w, label="KnowledgeGraphEngine", color="#2563EB")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(short_cats, fontsize=8.5)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Avg Relevance Score")
    ax2.set_title("Relevance Score by Query Category", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(OUTPUT_BENCHMARK_CHART, dpi=180)
    plt.close(fig)

    # Chart 2: Dataset & Knowledge Graph overview
    fig2, (gx1, gx2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig2.patch.set_facecolor("white")

    zone_counts = df["zone"].value_counts()
    gx1.barh(zone_counts.index[::-1], zone_counts.values[::-1], color="#059669")
    gx1.set_title("Cleaned Attractions by Zone (n = 323)", fontsize=11, fontweight="bold")
    gx1.set_xlabel("Number of Attractions")
    gx1.grid(axis="x", linestyle="--", alpha=0.4)
    for i, val in enumerate(zone_counts.values[::-1]):
        gx1.text(val + 1.5, i, str(val), va="center", fontsize=8.5)

    edge_labels = list(graph_stats.edge_counts_by_type.keys())
    edge_vals = [graph_stats.edge_counts_by_type[k] for k in edge_labels]
    edge_colors = ["#EF4444" if "NEARBY" in k else "#2563EB" for k in edge_labels]
    gx2.barh(edge_labels[::-1], edge_vals[::-1], color=edge_colors[::-1])
    gx2.set_title(f"Knowledge Graph Edges (Total = {graph_stats.total_edges})", fontsize=11, fontweight="bold")
    gx2.set_xlabel("Edge Count (Blue = Factual, Red = Synthetic)")
    gx2.grid(axis="x", linestyle="--", alpha=0.4)
    for i, val in enumerate(edge_vals[::-1]):
        gx2.text(val + 18, i, str(val), va="center", fontsize=8.5)

    plt.tight_layout()
    fig2.savefig(OUTPUT_OVERVIEW_CHART, dpi=180)
    plt.close(fig2)


def run_evaluation(
    save_outputs: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    df, cleaning_report = load_clean_dataset_with_fallback()
    graph = build_knowledge_graph(df)
    graph_stats = compute_graph_stats(graph)

    valid_records = {
        str(row["record_id"]): row.to_dict()
        for _, row in df.iterrows()
    }

    baseline = BaselineEngine(df)
    kg_engine = KnowledgeGraphEngine(df, graph)

    rows = []
    for item in BENCHMARK_QUERIES:
        for engine_name, engine in (("BaselineEngine", baseline), ("KnowledgeGraphEngine", kg_engine)):
            res = engine.answer_query(item["query"])
            rel = _score_relevance(item, res)
            fact = _score_factual_agreement(res, valid_records)
            unk = _score_unknown_coverage(item, res)
            rows.append(
                {
                    "query_id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "engine": engine_name,
                    "intent": res.intent,
                    "relevance_score": rel,
                    "factual_agreement_pct": fact,
                    "unknown_coverage_pct": unk,
                    "matched_count": len(res.matched_records),
                    "nearby_count": len(res.nearby_pois),
                    "synthetic_edges_used": res.synthetic_edges_used,
                    "missing_attributes_flagged": "; ".join(res.missing_attributes) if res.missing_attributes else "None",
                    "source_record_ids": "; ".join(res.source_record_ids),
                }
            )

    details_df = pd.DataFrame(rows)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        unk_series = sub["unknown_coverage_pct"].dropna()
        return {
            "queries": int(len(sub)),
            "avg_relevance_score": round(float(sub["relevance_score"].mean()), 3),
            "avg_factual_agreement_pct": round(float(sub["factual_agreement_pct"].mean()), 2),
            "unknown_coverage_pct": round(float(unk_series.mean()), 2) if not unk_series.empty else None,
            "avg_nearby_pois": round(float(sub["nearby_count"].mean()), 2),
        }

    summary = {
        "benchmark_size": len(BENCHMARK_QUERIES),
        "clean_dataset_rows": int(len(df)),
        "duplicates_removed": int(cleaning_report["duplicates_removed_count"]),
        "overall": {
            eng: _agg(details_df[details_df["engine"] == eng])
            for eng in ("BaselineEngine", "KnowledgeGraphEngine")
        },
        "by_category": {},
    }

    for cat in details_df["category"].unique():
        summary["by_category"][cat] = {
            eng: _agg(details_df[(details_df["category"] == cat) & (details_df["engine"] == eng)])
            for eng in ("BaselineEngine", "KnowledgeGraphEngine")
        }

    if save_outputs:
        OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        details_df.to_csv(OUTPUT_DETAILS_PATH, index=False, encoding="utf-8")
        generate_report_charts(df, graph_stats, summary)

    return summary, details_df


if __name__ == "__main__":
    summary_data, details = run_evaluation(save_outputs=True)
    print("=" * 72)
    print("AIML-072 Benchmark Evaluation: BaselineEngine vs KnowledgeGraphEngine")
    print("=" * 72)
    print(f"Dataset rows (cleaned & deduplicated): {summary_data['clean_dataset_rows']} (removed {summary_data['duplicates_removed']} duplicates)")
    print(f"Benchmark queries: {summary_data['benchmark_size']}")
    print()
    print(f"{'Engine':<24} {'Relevance':>10} {'Factual %':>11} {'Unknown Cov %':>14} {'Avg Nearby':>11}")
    print("-" * 72)
    for eng, metrics in summary_data["overall"].items():
        unk_str = f"{metrics['unknown_coverage_pct']:.2f}%" if metrics["unknown_coverage_pct"] is not None else "N/A"
        print(
            f"{eng:<24} {metrics['avg_relevance_score']:>10.3f} "
            f"{metrics['avg_factual_agreement_pct']:>10.2f}% "
            f"{unk_str:>14} {metrics['avg_nearby_pois']:>11.2f}"
        )
    print("-" * 72)
    print("\nBy Category (Avg Relevance Score):")
    for cat, vals in summary_data["by_category"].items():
        b_rel = vals["BaselineEngine"]["avg_relevance_score"]
        k_rel = vals["KnowledgeGraphEngine"]["avg_relevance_score"]
        print(f"  {cat:<26} Baseline={b_rel:.3f} | KG={k_rel:.3f}")
    print(f"\nSaved summary to: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved details to: {OUTPUT_DETAILS_PATH}")

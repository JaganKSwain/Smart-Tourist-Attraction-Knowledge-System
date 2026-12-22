from __future__ import annotations

from src.data_loader import UNKNOWN_LABEL, load_and_clean_dataset
from src.graph_builder import build_knowledge_graph, compute_graph_stats
from src.query_engine import BaselineEngine, KnowledgeGraphEngine


def test_deduplication_and_alias_cleanup():
    df, report = load_and_clean_dataset()
    assert report["raw_row_count"] == 325
    assert report["clean_row_count"] == 323
    assert report["duplicates_removed_count"] == 2

    keys = df["name"].str.lower().str.strip() + "||" + df["city"].str.lower().str.strip()
    assert keys.is_unique, "Duplicate (name, city) pairs must not remain"

    assert "Maharastra" not in df["state"].values
    assert "Bangalore" not in df["city"].values
    assert "New Delhi" not in df["city"].values
    assert "Anytime" not in df["best_time_to_visit"].values

    karla = df[df["name"] == "Karla Caves"].iloc[0]
    assert karla["weekly_off"] == UNKNOWN_LABEL


def test_shared_names_disambiguated():
    df, _ = load_and_clean_dataset()
    display_names = set(df["display_name"].tolist())
    assert "City Palace (Udaipur)" in display_names
    assert "City Palace (Jaipur)" in display_names
    assert "Wonderla Amusement Park (Kochi)" in display_names
    assert "Wonderla Amusement Park (Bengaluru)" in display_names


def test_graph_schema_and_synthetic_tagging():
    df, _ = load_and_clean_dataset()
    graph = build_knowledge_graph(df)
    stats = compute_graph_stats(graph)

    assert stats.node_counts_by_type["Attraction"] == 323
    assert stats.factual_edge_count > 0
    assert stats.synthetic_edge_count > 0

    for _, _, data in graph.edges(data=True):
        assert "is_synthetic" in data
        if data["relation"] in ("NEARBY_TO", "SAME_STATE_NEARBY"):
            assert data["is_synthetic"] is True
        else:
            assert data["is_synthetic"] is False


def test_kg_engine_grounding_and_unknown_coverage():
    df, _ = load_and_clean_dataset()
    graph = build_knowledge_graph(df)
    kg = KnowledgeGraphEngine(df, graph)
    baseline = BaselineEngine(df)

    res_nearby = kg.answer_query("What attractions are near Gateway of India?")
    assert res_nearby.synthetic_edges_used is True
    assert len(res_nearby.nearby_pois) > 0
    assert len(res_nearby.source_record_ids) > 1

    res_hours = kg.answer_query("What are the opening hours of Taj Mahal?")
    assert UNKNOWN_LABEL in res_hours.answer
    assert res_hours.missing_attributes

    res_alias = kg.answer_query("Attractions in Maharastra with DSLR allowed")
    assert len(res_alias.matched_records) > 0
    assert all(r["state"] == "Maharashtra" for r in res_alias.matched_records)

    res_base = baseline.answer_query("Attractions in Maharastra with DSLR allowed")
    assert len(res_base.matched_records) == 0

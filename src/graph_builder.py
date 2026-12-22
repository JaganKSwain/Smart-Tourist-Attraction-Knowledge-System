from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import pandas as pd

from src.data_loader import UNKNOWN_LABEL


@dataclass(frozen=True)
class GraphStats:
    total_nodes: int
    total_edges: int
    node_counts_by_type: dict[str, int]
    edge_counts_by_type: dict[str, int]
    synthetic_edge_count: int
    factual_edge_count: int


def _city_id(city: str) -> str:
    return f"CITY:{city}"


def _state_id(state: str) -> str:
    return f"STATE:{state}"


def _zone_id(zone: str) -> str:
    return f"ZONE:{zone}"


def _category_id(category: str) -> str:
    return f"CAT:{category}"


def _significance_id(significance: str) -> str:
    return f"SIG:{significance}"


def build_knowledge_graph(
    df: pd.DataFrame,
    include_same_state_fallback: bool = True,
    max_state_fallback_neighbors: int = 3,
) -> nx.MultiDiGraph:
    """Build a typed NetworkX Knowledge Graph from the cleaned attractions DataFrame."""
    graph = nx.MultiDiGraph()

    for _, row in df.iterrows():
        att_id = str(row["record_id"])
        city = str(row["city"])
        state = str(row["state"])
        zone = str(row["zone"])
        category = str(row["category"])
        significance = str(row["significance"])

        missing_raw = str(row.get("missing_fields", "None"))
        missing_list = [] if missing_raw == "None" else [m.strip() for m in missing_raw.split(";") if m.strip()]

        graph.add_node(
            att_id,
            node_type="Attraction",
            label=str(row["display_name"]),
            record_id=att_id,
            name=str(row["name"]),
            display_name=str(row["display_name"]),
            zone=zone,
            state=state,
            city=city,
            category=category,
            significance=significance,
            establishment_year=str(row["establishment_year"]),
            visit_duration_hrs=None if pd.isna(row["visit_duration_hrs"]) else float(row["visit_duration_hrs"]),
            google_rating=None if pd.isna(row["google_rating"]) else float(row["google_rating"]),
            entrance_fee_inr=None if pd.isna(row["entrance_fee_inr"]) else int(row["entrance_fee_inr"]),
            airport_within_50km=str(row["airport_within_50km"]),
            weekly_off=str(row["weekly_off"]),
            weekly_off_status=str(row.get("weekly_off_status", "")),
            dslr_allowed=str(row["dslr_allowed"]),
            google_reviews_lakhs=None if pd.isna(row["google_reviews_lakhs"]) else float(row["google_reviews_lakhs"]),
            best_time_to_visit=str(row["best_time_to_visit"]),
            missing_fields=missing_list,
        )

        c_id = _city_id(city)
        s_id = _state_id(state)
        z_id = _zone_id(zone)
        cat_id = _category_id(category)
        sig_id = _significance_id(significance)

        if c_id not in graph:
            graph.add_node(c_id, node_type="City", label=city, state=state, zone=zone)
        if s_id not in graph:
            graph.add_node(s_id, node_type="State", label=state, zone=zone)
        if z_id not in graph:
            graph.add_node(z_id, node_type="Zone", label=zone)
        if cat_id not in graph:
            graph.add_node(cat_id, node_type="Category", label=category)
        if sig_id not in graph:
            graph.add_node(sig_id, node_type="Significance", label=significance)

        graph.add_edge(att_id, c_id, relation="LOCATED_IN", is_synthetic=False)
        if not graph.has_edge(c_id, s_id):
            graph.add_edge(c_id, s_id, relation="LOCATED_IN", is_synthetic=False)
        if not graph.has_edge(s_id, z_id):
            graph.add_edge(s_id, z_id, relation="LOCATED_IN", is_synthetic=False)
        graph.add_edge(att_id, cat_id, relation="HAS_CATEGORY", is_synthetic=False)
        graph.add_edge(att_id, sig_id, relation="HAS_SIGNIFICANCE", is_synthetic=False)

    city_groups = df.groupby("city", sort=True)
    for city, group in city_groups:
        ids = sorted(group["record_id"].astype(str).tolist())
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = ids[i], ids[j]
                    attrs = {
                        "relation": "NEARBY_TO",
                        "is_synthetic": True,
                        "synthetic_reason": (
                            f"Co-located in city '{city}' (dataset lacks GPS coordinates)"
                        ),
                    }
                    graph.add_edge(a, b, **attrs)
                    graph.add_edge(b, a, **attrs)

    if include_same_state_fallback:
        city_counts = df["city"].value_counts().to_dict()
        state_sorted = {
            state: g.sort_values(
                by=["google_rating", "google_reviews_lakhs", "record_id"],
                ascending=[False, False, True],
            )["record_id"].astype(str).tolist()
            for state, g in df.groupby("state", sort=True)
        }
        for _, row in df.iterrows():
            city = str(row["city"])
            if city_counts.get(city, 0) > 1:
                continue
            att_id = str(row["record_id"])
            state = str(row["state"])
            candidates = [cid for cid in state_sorted.get(state, []) if cid != att_id]
            for target_id in candidates[:max_state_fallback_neighbors]:
                graph.add_edge(
                    att_id,
                    target_id,
                    relation="SAME_STATE_NEARBY",
                    is_synthetic=True,
                    synthetic_reason=(
                        f"Same state '{state}' fallback (only 1 attraction listed in '{city}' and dataset lacks GPS coordinates)"
                    ),
                )

    return graph


def compute_graph_stats(graph: nx.MultiDiGraph) -> GraphStats:
    node_counts: dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        ntype = str(data.get("node_type", "Unknown"))
        node_counts[ntype] = node_counts.get(ntype, 0) + 1

    edge_counts: dict[str, int] = {}
    synthetic_count = 0
    factual_count = 0
    for _, _, data in graph.edges(data=True):
        rel = str(data.get("relation", "UNKNOWN"))
        edge_counts[rel] = edge_counts.get(rel, 0) + 1
        if data.get("is_synthetic", False):
            synthetic_count += 1
        else:
            factual_count += 1

    return GraphStats(
        total_nodes=graph.number_of_nodes(),
        total_edges=graph.number_of_edges(),
        node_counts_by_type=dict(sorted(node_counts.items())),
        edge_counts_by_type=dict(sorted(edge_counts.items())),
        synthetic_edge_count=synthetic_count,
        factual_edge_count=factual_count,
    )


def get_nearby_pois(
    graph: nx.MultiDiGraph,
    record_id: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return nearby attractions via NEARBY_TO first, then SAME_STATE_NEARBY fallback."""
    if record_id not in graph:
        return []

    same_city: list[dict[str, Any]] = []
    same_state: list[dict[str, Any]] = []

    for _, target, data in graph.out_edges(record_id, data=True):
        rel = data.get("relation")
        if rel not in ("NEARBY_TO", "SAME_STATE_NEARBY"):
            continue
        tnode = graph.nodes[target]
        entry = {
            "record_id": target,
            "display_name": tnode.get("display_name", target),
            "city": tnode.get("city", UNKNOWN_LABEL),
            "state": tnode.get("state", UNKNOWN_LABEL),
            "category": tnode.get("category", UNKNOWN_LABEL),
            "google_rating": tnode.get("google_rating"),
            "entrance_fee_inr": tnode.get("entrance_fee_inr"),
            "relation": rel,
            "is_synthetic": bool(data.get("is_synthetic", True)),
            "synthetic_reason": str(data.get("synthetic_reason", "")),
        }
        if rel == "NEARBY_TO":
            same_city.append(entry)
        else:
            same_state.append(entry)

    same_city.sort(key=lambda x: (-(x["google_rating"] or 0.0), x["display_name"]))
    same_state.sort(key=lambda x: (-(x["google_rating"] or 0.0), x["display_name"]))
    results = same_city if same_city else same_state
    return results[:limit]


def get_entity_subgraph(
    graph: nx.MultiDiGraph,
    center_node: str,
    max_nearby: int = 6,
) -> nx.MultiDiGraph:
    """Extract a clean ego subgraph for interactive visualization."""
    if center_node not in graph:
        return nx.MultiDiGraph()

    selected_nodes = {center_node}
    center_type = graph.nodes[center_node].get("node_type")

    if center_type == "Attraction":
        for _, target, data in graph.out_edges(center_node, data=True):
            if data.get("relation") in ("LOCATED_IN", "HAS_CATEGORY", "HAS_SIGNIFICANCE"):
                selected_nodes.add(target)
                for _, parent, pdata in graph.out_edges(target, data=True):
                    if pdata.get("relation") == "LOCATED_IN":
                        selected_nodes.add(parent)
        nearby = get_nearby_pois(graph, center_node, limit=max_nearby)
        for item in nearby:
            selected_nodes.add(item["record_id"])
            for _, target, data in graph.out_edges(item["record_id"], data=True):
                if data.get("relation") in ("HAS_CATEGORY", "LOCATED_IN"):
                    selected_nodes.add(target)
    elif center_type == "City":
        attractions = [
            src for src, _, data in graph.in_edges(center_node, data=True)
            if data.get("relation") == "LOCATED_IN" and graph.nodes[src].get("node_type") == "Attraction"
        ]
        attractions.sort(key=lambda n: -(graph.nodes[n].get("google_rating") or 0.0))
        for att in attractions[: max_nearby + 4]:
            selected_nodes.add(att)
            for _, target, data in graph.out_edges(att, data=True):
                if data.get("relation") in ("HAS_CATEGORY", "HAS_SIGNIFICANCE"):
                    selected_nodes.add(target)
        for _, parent, data in graph.out_edges(center_node, data=True):
            if data.get("relation") == "LOCATED_IN":
                selected_nodes.add(parent)
    else:
        for nbr in list(graph.neighbors(center_node))[: max_nearby + 4]:
            selected_nodes.add(nbr)
        for nbr in list(graph.predecessors(center_node))[: max_nearby + 4]:
            selected_nodes.add(nbr)

    return graph.subgraph(selected_nodes).copy()

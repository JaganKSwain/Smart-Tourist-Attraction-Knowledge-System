from __future__ import annotations

import html
import json

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_clean_dataset_with_fallback
from src.evaluator import OUTPUT_DETAILS_PATH, OUTPUT_SUMMARY_PATH, run_evaluation
from src.graph_builder import (
    build_knowledge_graph,
    compute_graph_stats,
    get_entity_subgraph,
)
from src.query_engine import BaselineEngine, KnowledgeGraphEngine

NODE_COLORS = {
    "Attraction": "#38BDF8",
    "City": "#34D399",
    "State": "#A78BFA",
    "Zone": "#94A3B8",
    "Category": "#FBBF24",
    "Significance": "#F472B6",
}

EXAMPLE_QUERIES = [
    "Tell me about Taj Mahal",
    "What attractions are near Gateway of India?",
    "Free entry temples in Delhi",
    "Attractions in Maharastra with DSLR allowed",
    "Compare Taj Mahal and Hawa Mahal",
    "What are the opening hours of Taj Mahal?",
    "Which day is Karla Caves closed for weekly off?",
    "What is the establishment year of Baga Beach?",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 12% 8%, rgba(245, 158, 11, 0.10), transparent 34%),
                radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.10), transparent 32%),
                linear-gradient(180deg, #0B1120 0%, #0F172A 55%, #111827 100%);
    color: #F1F5F9;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #111C33 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.15);
}

.hero-banner {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.96) 65%, rgba(245, 158, 11, 0.16) 100%);
    border: 1px solid rgba(245, 158, 11, 0.28);
    border-radius: 20px;
    padding: 1.65rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 20px 50px rgba(2, 6, 23, 0.45);
    position: relative;
    overflow: hidden;
}

.hero-kicker {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #FBBF24;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}

.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #FDE68A 55%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    margin: 0.5rem 0 0 0;
    color: #CBD5E1;
    font-size: 0.96rem;
}

.stat-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem;
    margin: 0.9rem 0 1.2rem 0;
}

.stat-card {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    backdrop-filter: blur(8px);
}

.stat-label {
    font-size: 0.74rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
}

.stat-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #F8FAFC;
    margin-top: 0.15rem;
}

.stat-accent {
    color: #FBBF24;
}

.attraction-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-left: 4px solid #38BDF8;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.30);
}

.attraction-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.25rem;
}

.attraction-meta {
    font-size: 0.86rem;
    color: #CBD5E1;
    margin-bottom: 0.55rem;
}

.pill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.35rem;
}

.pill {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(51, 65, 85, 0.55);
    color: #E2E8F0;
}

.pill-amber {
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(245, 158, 11, 0.45);
    color: #FDE68A;
}

.pill-blue {
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.45);
    color: #BAE6FD;
}

.pill-green {
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.45);
    color: #A7F3D0;
}

.pill-rose {
    background: rgba(244, 63, 94, 0.15);
    border-color: rgba(244, 63, 94, 0.45);
    color: #FECDD3;
}

.nearby-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px dashed rgba(248, 113, 113, 0.45);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.5rem;
}

.answer-box {
    background: rgba(15, 23, 42, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    color: #E2E8F0;
    white-space: pre-wrap;
    font-size: 0.92rem;
    line-height: 1.55;
    margin-bottom: 0.75rem;
}

.sidebar-card {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.95rem 1rem;
    margin-bottom: 0.85rem;
}

button[data-baseweb="tab"] {
    font-weight: 600;
    font-size: 0.92rem;
}

div[data-baseweb="tab-list"] {
    gap: 0.45rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    padding-bottom: 0.25rem;
}

.stDownloadButton button, .stButton button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid rgba(245, 158, 11, 0.45);
    transition: all 0.15s ease;
}

.stDownloadButton button:hover, .stButton button:hover {
    border-color: #FBBF24;
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.22);
}

@media (max-width: 900px) {
    .stat-row {
        grid-template-columns: repeat(2, 1fr);
    }
}
</style>
"""


@st.cache_resource
def load_system():
    df, cleaning_report = load_clean_dataset_with_fallback()
    graph = build_knowledge_graph(df)
    stats = compute_graph_stats(graph)
    baseline = BaselineEngine(df)
    kg_engine = KnowledgeGraphEngine(df, graph)
    return df, cleaning_report, graph, stats, baseline, kg_engine


def _fee_badge(fee: int | None) -> str:
    if fee is None:
        return "Fee N/A"
    return "Free Entry" if fee == 0 else f"INR {fee}"


def _rating_badge(rating: float | None) -> str:
    return f"{rating:.1f} / 5" if rating is not None else "Rating N/A"


def render_attraction_card(rec: dict) -> str:
    name = html.escape(str(rec["display_name"]))
    rid = html.escape(str(rec["record_id"]))
    loc = html.escape(f"{rec['city']}, {rec['state']} ({rec['zone']} Zone)")
    cat = html.escape(str(rec["category"]))
    sig = html.escape(str(rec["significance"]))
    est = html.escape(str(rec["establishment_year"]))
    best = html.escape(str(rec["best_time_to_visit"]))
    off = html.escape(str(rec["weekly_off"]))
    dslr = html.escape(str(rec["dslr_allowed"]))
    dur = f"{rec['visit_duration_hrs']:.1f} hrs" if rec.get("visit_duration_hrs") is not None else "N/A"
    rating = html.escape(_rating_badge(rec.get("google_rating")))
    fee = html.escape(_fee_badge(rec.get("entrance_fee_inr")))
    reviews = f"{rec['google_reviews_lakhs']:.2f}L reviews" if rec.get("google_reviews_lakhs") is not None else "Reviews N/A"

    return (
        f'<div class="attraction-card">'
        f'  <div class="attraction-title">{name} <span class="pill pill-blue">{rid}</span></div>'
        f'  <div class="attraction-meta">{loc} &bull; Est. {est} &bull; Best Time: {best} &bull; Weekly Off: {off}</div>'
        f'  <div class="pill-wrap">'
        f'    <span class="pill pill-amber">{cat}</span>'
        f'    <span class="pill">{sig}</span>'
        f'    <span class="pill pill-green">{rating} ({reviews})</span>'
        f'    <span class="pill">{fee}</span>'
        f'    <span class="pill">{dur}</span>'
        f'    <span class="pill">DSLR: {dslr}</span>'
        f'  </div>'
        f'</div>'
    )


def render_nearby_card(poi: dict) -> str:
    name = html.escape(str(poi["display_name"]))
    rid = html.escape(str(poi["record_id"]))
    cat = html.escape(str(poi["category"]))
    city = html.escape(str(poi["city"]))
    rel = html.escape(str(poi["relation"]))
    rating = html.escape(_rating_badge(poi.get("google_rating")))
    fee = html.escape(_fee_badge(poi.get("entrance_fee_inr")))
    return (
        f'<div class="nearby-card">'
        f'  <strong style="color:#F8FAFC;">{name}</strong> '
        f'  <span class="pill pill-rose">{rel} &bull; is_synthetic=True</span>'
        f'  <div class="pill-wrap" style="margin-top:0.35rem;">'
        f'    <span class="pill pill-blue">{rid}</span>'
        f'    <span class="pill pill-amber">{cat}</span>'
        f'    <span class="pill">{city}</span>'
        f'    <span class="pill pill-green">{rating}</span>'
        f'    <span class="pill">{fee}</span>'
        f'  </div>'
        f'</div>'
    )


def render_subgraph_plotly(subgraph: nx.MultiDiGraph, center_node: str) -> go.Figure:
    pos = nx.spring_layout(subgraph, seed=42, k=0.95)

    factual_x, factual_y = [], []
    synthetic_x, synthetic_y = [], []
    for u, v, data in subgraph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data.get("is_synthetic", False):
            synthetic_x.extend([x0, x1, None])
            synthetic_y.extend([y0, y1, None])
        else:
            factual_x.extend([x0, x1, None])
            factual_y.extend([y0, y1, None])

    traces = [
        go.Scatter(
            x=factual_x,
            y=factual_y,
            mode="lines",
            line={"width": 1.8, "color": "rgba(148, 163, 184, 0.55)"},
            hoverinfo="none",
            name="Factual Edge (is_synthetic=False)",
        ),
        go.Scatter(
            x=synthetic_x,
            y=synthetic_y,
            mode="lines",
            line={"width": 1.8, "color": "#FB7185", "dash": "dash"},
            hoverinfo="none",
            name="Nearby Heuristic (is_synthetic=True)",
        ),
    ]

    grouped_nodes: dict[str, list[str]] = {}
    for node_id, data in subgraph.nodes(data=True):
        ntype = str(data.get("node_type", "Attraction"))
        grouped_nodes.setdefault(ntype, []).append(node_id)

    for ntype, nodes in grouped_nodes.items():
        xs, ys, labels, hovers, sizes = [], [], [], [], []
        for nid in nodes:
            data = subgraph.nodes[nid]
            xs.append(pos[nid][0])
            ys.append(pos[nid][1])
            label = str(data.get("label", nid))
            labels.append(label)
            if ntype == "Attraction":
                hover = (
                    f"<b>{label}</b> ({nid})<br>"
                    f"Category: {data.get('category')}<br>"
                    f"City: {data.get('city')}, {data.get('state')}<br>"
                    f"Rating: {data.get('google_rating')} | Fee: INR {data.get('entrance_fee_inr')}<br>"
                    f"Est. Year: {data.get('establishment_year')}"
                )
            else:
                hover = f"<b>{label}</b><br>Node type: {ntype}"
            hovers.append(hover)
            sizes.append(30 if nid == center_node else (20 if ntype == "Attraction" else 16))

        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont={"color": "#E2E8F0", "size": 11},
                hovertext=hovers,
                hoverinfo="text",
                name=ntype,
                marker={
                    "size": sizes,
                    "color": NODE_COLORS.get(ntype, "#94A3B8"),
                    "line": {"width": 2, "color": "#0F172A"},
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(15, 23, 42, 0.72)",
        font={"color": "#E2E8F0", "family": "Plus Jakarta Sans, sans-serif"},
        showlegend=True,
        hovermode="closest",
        margin={"l": 14, "r": 14, "t": 20, "b": 14},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=580,
        legend={"orientation": "h", "y": -0.06, "font": {"color": "#CBD5E1"}},
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Smart Tourist Attraction Knowledge System | AIML-072",
        page_icon="compass",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    df, cleaning_report, graph, stats, baseline, kg_engine = load_system()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="hero-kicker" style="margin-bottom:0.45rem;">AIML-072</div>
                <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">Jagan Kumar Swain</div>
                <div style="font-size:0.84rem;color:#94A3B8;margin-top:0.2rem;">
                    Roll: <code style="color:#FDE68A;">202456652</code><br>
                    CSE-F &bull; AIML<br>
                    NIST University
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="stat-label" style="margin-bottom:0.5rem;">Live Knowledge Graph</div>
                <div style="font-size:0.88rem;color:#E2E8F0;line-height:1.7;">
                    Unique Attractions: <strong style="color:#38BDF8;">{len(df)}</strong><br>
                    Duplicates Removed: <strong style="color:#FBBF24;">{cleaning_report['duplicates_removed_count']}</strong><br>
                    Total Nodes: <strong style="color:#34D399;">{stats.total_nodes}</strong><br>
                    Factual Edges: <strong style="color:#A78BFA;">{stats.factual_edge_count}</strong><br>
                    Synthetic Edges: <strong style="color:#FB7185;">{stats.synthetic_edge_count}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Zero-hallucination grounding active. Missing values are flagged as `Not available in dataset`.")

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">Interactive Knowledge Graph &bull; India Heritage &amp; Travel</div>
            <h1 class="hero-title">Smart Tourist Attraction Knowledge System</h1>
            <p class="hero-subtitle">
                Explore {len(df)} deduplicated Indian attractions through {stats.total_nodes} connected nodes and
                {stats.total_edges:,} grounded relationships &mdash; zero hallucinations, transparent provenance.
            </p>
        </div>
        <div class="stat-row">
            <div class="stat-card">
                <div class="stat-label">Attractions</div>
                <div class="stat-value">{len(df)} <span class="stat-accent" style="font-size:0.85rem;">unique</span></div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Graph Nodes</div>
                <div class="stat-value">{stats.total_nodes}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Factual Edges</div>
                <div class="stat-value">{stats.factual_edge_count:,}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Cities &amp; States</div>
                <div class="stat-value">{df['city'].nunique()} <span style="color:#94A3B8;font-size:1rem;">/ {df['state'].nunique()}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_query, tab_graph, tab_eval, tab_data = st.tabs(
        [
            "Query Assistant",
            "Graph Explorer",
            "Evaluation Dashboard",
            "Dataset Browser",
        ]
    )

    with tab_query:
        col_left, col_right = st.columns([3, 1])
        with col_left:
            selected_example = st.selectbox(
                "Try a sample question",
                options=["(Type your own below)"] + EXAMPLE_QUERIES,
            )
            default_q = "" if selected_example == "(Type your own below)" else selected_example
            user_query = st.text_input(
                "Ask about any attraction, city, filter, comparison, or nearby POIs:",
                value=default_q,
                placeholder="e.g., What attractions are near Gateway of India?",
            )
        with col_right:
            compare_baseline = st.checkbox("Compare with BaselineEngine", value=True)
            result_limit = st.slider("Max results / nearby POIs", min_value=3, max_value=10, value=5)

        if user_query.strip():
            kg_res = kg_engine.answer_query(user_query, limit=result_limit)

            st.markdown(
                f'### KnowledgeGraphEngine <span class="pill pill-amber">intent: {html.escape(kg_res.intent)}</span>',
                unsafe_allow_html=True,
            )

            if kg_res.synthetic_edges_used:
                st.warning(
                    "Synthetic edge notice (`is_synthetic=True`): Nearby POIs are inferred via shared city "
                    "(or same-state fallback) because the CSV dataset has no GPS coordinates."
                )

            if kg_res.missing_attributes:
                badges = " ".join(
                    f'<span class="pill pill-rose">{html.escape(m)}</span>'
                    for m in kg_res.missing_attributes
                )
                st.markdown(
                    f'<div class="sidebar-card" style="border-color:rgba(244,63,94,0.38);">'
                    f'<strong style="color:#FECDD3;">Not available in dataset:</strong>'
                    f'<div class="pill-wrap" style="margin-top:0.4rem;">{badges}</div></div>',
                    unsafe_allow_html=True,
                )

            if kg_res.matched_records:
                cards_html = "".join(render_attraction_card(r) for r in kg_res.matched_records)
                st.markdown(cards_html, unsafe_allow_html=True)

            if kg_res.nearby_pois:
                st.markdown("#### Nearby Points of Interest")
                nearby_html = "".join(render_nearby_card(p) for p in kg_res.nearby_pois)
                st.markdown(nearby_html, unsafe_allow_html=True)

            with st.expander("Full Grounded Summary & Relationship Paths", expanded=not bool(kg_res.matched_records)):
                st.markdown(
                    f'<div class="answer-box">{html.escape(kg_res.answer)}</div>',
                    unsafe_allow_html=True,
                )
                for path_str in kg_res.relationship_paths:
                    st.code(path_str, language="text")
                if kg_res.source_record_ids:
                    st.write("**Source Record IDs:**", ", ".join(f"`{rid}`" for rid in kg_res.source_record_ids))

            if kg_res.matched_records:
                result_df = pd.DataFrame(kg_res.matched_records)
                st.download_button(
                    label="Download Matched Results (CSV)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="query_results.csv",
                    mime="text/csv",
                )

            if compare_baseline:
                st.divider()
                st.markdown('#### BaselineEngine <span class="pill">flat keyword filter</span>', unsafe_allow_html=True)
                base_res = baseline.answer_query(user_query, limit=result_limit)
                st.markdown(
                    f'<div class="answer-box" style="color:#94A3B8;">{html.escape(base_res.answer)}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="sidebar-card" style="text-align:center;padding:1.6rem;">
                    <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">Select a sample question above or type your own query</div>
                    <div style="font-size:0.88rem;color:#94A3B8;margin-top:0.35rem;">
                        Try multi-constraint filters (<em>"Free entry temples in Delhi"</em>), nearby POIs, comparisons, or unknown-attribute checks.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_graph:
        st.markdown("### Interactive Knowledge Graph Explorer")
        gc1, gc2, gc3 = st.columns([1.2, 2.2, 1.4])
        with gc1:
            mode = st.radio("Center Node Type", ["Attraction", "City"], horizontal=True)
        with gc2:
            if mode == "Attraction":
                options = sorted(df["display_name"].tolist())
                choice = st.selectbox(
                    "Select Attraction",
                    options=options,
                    index=options.index("Taj Mahal") if "Taj Mahal" in options else 0,
                )
                center_id = str(df.loc[df["display_name"] == choice, "record_id"].iloc[0])
            else:
                options = sorted(df["city"].unique().tolist())
                choice = st.selectbox(
                    "Select City",
                    options=options,
                    index=options.index("Delhi") if "Delhi" in options else 0,
                )
                center_id = f"CITY:{choice}"
        with gc3:
            max_nearby = st.slider("Nearby / City Limit", min_value=3, max_value=10, value=6)

        subgraph = get_entity_subgraph(graph, center_id, max_nearby=max_nearby)
        fig = render_subgraph_plotly(subgraph, center_id)
        st.plotly_chart(fig, use_container_width=True)

    with tab_eval:
        st.markdown("### Benchmark Evaluation: BaselineEngine vs KnowledgeGraphEngine")

        if OUTPUT_SUMMARY_PATH.exists() and OUTPUT_DETAILS_PATH.exists():
            summary = json.loads(OUTPUT_SUMMARY_PATH.read_text(encoding="utf-8"))
            details_df = pd.read_csv(OUTPUT_DETAILS_PATH)
        else:
            summary, details_df = run_evaluation(save_outputs=True)

        if st.button("Re-run 25-Query Benchmark"):
            summary, details_df = run_evaluation(save_outputs=True)
            st.success("Benchmark & report charts updated.")

        b = summary["overall"]["BaselineEngine"]
        k = summary["overall"]["KnowledgeGraphEngine"]

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Avg Relevance Score",
            f"{k['avg_relevance_score']:.3f}",
            f"{k['avg_relevance_score'] - b['avg_relevance_score']:+.3f} vs baseline",
        )
        c2.metric(
            "Factual Agreement %",
            f"{k['avg_factual_agreement_pct']:.2f}%",
            f"{k['avg_factual_agreement_pct'] - b['avg_factual_agreement_pct']:+.2f}% vs baseline",
        )
        c3.metric(
            "Unknown-Attr Coverage %",
            f"{k['unknown_coverage_pct']:.2f}%",
            f"{k['unknown_coverage_pct'] - b['unknown_coverage_pct']:+.2f}% vs baseline",
        )

        comp_rows = [
            {
                "Category": cat,
                "BaselineEngine": vals["BaselineEngine"]["avg_relevance_score"],
                "KnowledgeGraphEngine": vals["KnowledgeGraphEngine"]["avg_relevance_score"],
            }
            for cat, vals in summary["by_category"].items()
        ]
        comp_df = pd.DataFrame(comp_rows)

        bar_fig = go.Figure(
            data=[
                go.Bar(
                    name="BaselineEngine",
                    x=comp_df["Category"],
                    y=comp_df["BaselineEngine"],
                    marker_color="#64748B",
                ),
                go.Bar(
                    name="KnowledgeGraphEngine",
                    x=comp_df["Category"],
                    y=comp_df["KnowledgeGraphEngine"],
                    marker_color="#F59E0B",
                ),
            ]
        )
        bar_fig.update_layout(
            barmode="group",
            yaxis_range=[0, 1.12],
            title="Average Relevance Score by Query Category (25 Queries)",
            paper_bgcolor="rgba(15, 23, 42, 0.72)",
            plot_bgcolor="rgba(15, 23, 42, 0.72)",
            font={"color": "#E2E8F0", "family": "Plus Jakarta Sans, sans-serif"},
            height=390,
            legend={"orientation": "h", "y": 1.1},
        )
        bar_fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.16)")
        st.plotly_chart(bar_fig, use_container_width=True)

        st.dataframe(details_df, use_container_width=True, height=300)

        with st.expander("Data Cleaning Audit, Synthetic Constraints & Limitations"):
            st.json(cleaning_report)
            st.markdown(
                """
                **Documented Limitations & Synthetic Constraints:**
                - **No GPS Coordinates:** The Kaggle CSV does not include latitude/longitude, so `NEARBY_TO` (same city) and `SAME_STATE_NEARBY` (single-attraction city fallback) edges are explicitly tagged `is_synthetic=True`.
                - **Unavailable Attributes:** Exact opening/closing hours, contact details, online booking links, parking, wheelchair accessibility, dress code, and road distance in km are absent from the source CSV and always reported as `Not available in dataset`.
                - **Missing Record Values:** `Establishment Year` is missing (`Unknown`) for 110 cleaned rows; `Karla Caves` lists `Weekly Off = Yes` without specifying the day (flagged as `Not available in dataset`).
                - **Deduplication Applied:** Duplicate `(name, city)` records (`Thiksey Monastery`, `Ramanathaswamy Temple`) were removed; spelling/alias redundancies (`Maharastra` → `Maharashtra`, `Bangalore` → `Bengaluru`, `New Delhi` → `Delhi`, `Anytime` → `All`) were unified.
                """
            )

    with tab_data:
        st.markdown("### Cleaned & Deduplicated Attractions Dataset")
        f1, f2, f3 = st.columns(3)
        with f1:
            zone_filter = st.multiselect("Filter by Zone", sorted(df["zone"].unique().tolist()))
        with f2:
            state_filter = st.multiselect("Filter by State", sorted(df["state"].unique().tolist()))
        with f3:
            cat_filter = st.multiselect("Filter by Category", sorted(df["category"].unique().tolist()))

        view_df = df.copy()
        if zone_filter:
            view_df = view_df[view_df["zone"].isin(zone_filter)]
        if state_filter:
            view_df = view_df[view_df["state"].isin(state_filter)]
        if cat_filter:
            view_df = view_df[view_df["category"].isin(cat_filter)]

        st.caption(f"Showing **{len(view_df)}** of **{len(df)}** unique records.")
        st.dataframe(view_df, use_container_width=True, height=440)
        st.download_button(
            label="Download Filtered Dataset (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_attractions.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

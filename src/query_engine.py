from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import (
    CITY_ALIASES,
    STATE_ALIASES,
    UNKNOWN_LABEL,
)
from src.graph_builder import get_nearby_pois

UNAVAILABLE_ATTRIBUTE_PATTERNS: dict[str, tuple[str, list[str]]] = {
    "opening_hours": (
        "Exact opening and closing hours",
        ["opening hour", "closing hour", "opening time", "closing time", "what time does", "open at", "close at", "timing", "timings", "schedule"],
    ),
    "coordinates": (
        "GPS latitude/longitude coordinates",
        ["coordinate", "coordinates", "latitude", "longitude", "lat/lon", "gps", "exact address", "street address"],
    ),
    "phone": (
        "Contact phone number or website",
        ["phone", "contact number", "helpline", "email", "website", "official site"],
    ),
    "ticket_url": (
        "Online ticket booking URL",
        ["book ticket", "booking link", "booking url", "buy ticket", "online ticket", "reservation link"],
    ),
    "parking": (
        "Parking availability",
        ["parking", "car park", "valet"],
    ),
    "wheelchair_access": (
        "Wheelchair accessibility",
        ["wheelchair", "accessible", "accessibility", "disabled access", "ramp"],
    ),
    "dress_code": (
        "Dress code or entry rules",
        ["dress code", "clothing", "what to wear", "attire"],
    ),
    "distance_km": (
        "Exact road distance between attractions (km)",
        ["how far", "distance in km", "kilometers", "kilometres", "km away", "driving time"],
    ),
}

RECORD_ATTRIBUTE_PATTERNS: dict[str, tuple[str, list[str]]] = {
    "establishment_year": (
        "Establishment year",
        ["when was", "established", "built", "founded", "construction year", "establishment year", "year was"],
    ),
    "weekly_off": (
        "Weekly off",
        ["weekly off", "closed on", "holiday", "which day closed", "day off"],
    ),
    "entrance_fee_inr": (
        "Entrance fee (INR)",
        ["entrance fee", "entry fee", "ticket price", "cost", "how much"],
    ),
    "dslr_allowed": (
        "DSLR allowed",
        ["dslr", "camera", "photography"],
    ),
    "best_time_to_visit": (
        "Best time to visit",
        ["best time", "morning", "evening", "afternoon", "night"],
    ),
    "visit_duration_hrs": (
        "Visit duration (hrs)",
        ["how long", "duration", "hours needed", "time needed"],
    ),
    "airport_within_50km": (
        "Airport within 50 km",
        ["airport"],
    ),
}

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "for", "to", "from", "with", "and", "or",
    "is", "are", "was", "were", "what", "which", "where", "when", "who", "how", "tell",
    "me", "about", "give", "show", "find", "list", "places", "place", "attractions",
    "attraction", "visit", "near", "nearby", "around", "close", "best", "top", "good",
    "india", "indian", "famous", "tourist", "points", "interest", "poi", "pois",
    "have", "has", "can", "do", "does", "any", "there", "please", "compare", "vs",
    "versus", "between", "under", "below", "less", "than", "free", "entry", "fee",
    "rating", "rated", "above", "hours", "hour", "hrs", "time", "needed",
}


@dataclass
class QueryResult:
    query: str
    engine: str
    intent: str
    answer: str
    matched_records: list[dict[str, Any]] = field(default_factory=list)
    nearby_pois: list[dict[str, Any]] = field(default_factory=list)
    relationship_paths: list[str] = field(default_factory=list)
    missing_attributes: list[str] = field(default_factory=list)
    synthetic_edges_used: bool = False
    source_record_ids: list[str] = field(default_factory=list)


def _format_fee(val: Any) -> str:
    if val is None or pd.isna(val):
        return UNKNOWN_LABEL
    fee = int(val)
    return "Free (INR 0)" if fee == 0 else f"INR {fee}"


def _format_rating(val: Any) -> str:
    if val is None or pd.isna(val):
        return UNKNOWN_LABEL
    return f"{float(val):.1f}/5"


def _format_duration(val: Any) -> str:
    if val is None or pd.isna(val):
        return UNKNOWN_LABEL
    return f"{float(val):.1f} hrs"


def _row_to_summary_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    missing_raw = row.get("missing_fields", [])
    if isinstance(missing_raw, str):
        missing_list = [] if missing_raw == "None" else [m.strip() for m in missing_raw.split(";") if m.strip()]
    else:
        missing_list = list(missing_raw)

    return {
        "record_id": str(row["record_id"]),
        "name": str(row["name"]),
        "display_name": str(row["display_name"]),
        "city": str(row["city"]),
        "state": str(row["state"]),
        "zone": str(row["zone"]),
        "category": str(row["category"]),
        "significance": str(row["significance"]),
        "establishment_year": str(row["establishment_year"]),
        "visit_duration_hrs": None if pd.isna(row["visit_duration_hrs"]) else float(row["visit_duration_hrs"]),
        "google_rating": None if pd.isna(row["google_rating"]) else float(row["google_rating"]),
        "entrance_fee_inr": None if pd.isna(row["entrance_fee_inr"]) else int(row["entrance_fee_inr"]),
        "airport_within_50km": str(row["airport_within_50km"]),
        "weekly_off": str(row["weekly_off"]),
        "dslr_allowed": str(row["dslr_allowed"]),
        "google_reviews_lakhs": None if pd.isna(row["google_reviews_lakhs"]) else float(row["google_reviews_lakhs"]),
        "best_time_to_visit": str(row["best_time_to_visit"]),
        "missing_fields": missing_list,
    }


def _tokenize_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BaselineEngine:
    """Naive flat-table keyword lookup baseline (no graph traversal or alias handling)."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self._search_blob = (
            self.df["name"].astype(str) + " "
            + self.df["city"].astype(str) + " "
            + self.df["state"].astype(str) + " "
            + self.df["category"].astype(str) + " "
            + self.df["significance"].astype(str)
        ).str.lower()

    def answer_query(self, query: str, limit: int = 5) -> QueryResult:
        q_low = query.lower().strip()
        exact_mask = self.df["name"].str.lower().apply(lambda n: n in q_low if len(n) > 2 else False)
        if exact_mask.any():
            hits = self.df[exact_mask].head(limit)
        else:
            keywords = _tokenize_keywords(query)
            if not keywords:
                return QueryResult(
                    query=query,
                    engine="BaselineEngine",
                    intent="keyword_lookup",
                    answer="No matching records found by keyword search.",
                )
            scores = self._search_blob.apply(lambda blob: sum(1 for kw in keywords if kw in blob))
            top = scores[scores > 0].sort_values(ascending=False).head(limit)
            if top.empty:
                return QueryResult(
                    query=query,
                    engine="BaselineEngine",
                    intent="keyword_lookup",
                    answer="No matching records found by keyword search.",
                )
            hits = self.df.loc[top.index]

        matched = [_row_to_summary_dict(row) for _, row in hits.iterrows()]
        names_list = [f"{m['display_name']} ({m['city']}, {m['state']})" for m in matched]
        answer = "Matching attractions: " + "; ".join(names_list) + "."
        return QueryResult(
            query=query,
            engine="BaselineEngine",
            intent="keyword_lookup",
            answer=answer,
            matched_records=matched,
            source_record_ids=[m["record_id"] for m in matched],
        )


class KnowledgeGraphEngine:
    """Grounded Knowledge Graph query engine with TF-IDF fuzzy matching and strict unknown handling."""

    def __init__(self, df: pd.DataFrame, graph: nx.MultiDiGraph) -> None:
        self.df = df.copy().reset_index(drop=True)
        self.graph = graph

        self._record_by_id = {
            str(row["record_id"]): _row_to_summary_dict(row)
            for _, row in self.df.iterrows()
        }
        self._cities = sorted(self.df["city"].unique().tolist(), key=lambda x: -len(x))
        self._states = sorted(self.df["state"].unique().tolist(), key=lambda x: -len(x))
        self._zones = sorted(self.df["zone"].unique().tolist(), key=lambda x: -len(x))
        self._categories = sorted(self.df["category"].unique().tolist(), key=lambda x: -len(x))
        self._significance = sorted(self.df["significance"].unique().tolist(), key=lambda x: -len(x))
        self._name_candidates = sorted(
            [(str(r["record_id"]), str(r["name"]), str(r["display_name"]), str(r["city"])) for _, r in self.df.iterrows()],
            key=lambda x: -len(x[1]),
        )

        self._tfidf_docs = [
            f"{r['name']} {r['display_name']} {r['city']} {r['state']} {r['zone']} {r['category']} {r['significance']}"
            for _, r in self.df.iterrows()
        ]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(self._tfidf_docs)

    def _detect_unavailable_attributes(self, q_low: str) -> list[str]:
        found: list[str] = []
        for attr_key, (label, patterns) in UNAVAILABLE_ATTRIBUTE_PATTERNS.items():
            if any(p in q_low for p in patterns):
                found.append(label)
        return found

    def _detect_requested_record_attrs(self, q_low: str) -> list[tuple[str, str]]:
        found: list[tuple[str, str]] = []
        for col, (label, patterns) in RECORD_ATTRIBUTE_PATTERNS.items():
            if any(p in q_low for p in patterns):
                found.append((col, label))
        return found

    def _extract_attractions(self, q_low: str) -> list[str]:
        matched_ids: list[str] = []
        used_spans: list[str] = []

        for rid, name, display_name, city in self._name_candidates:
            n_low = name.lower()
            d_low = display_name.lower()
            base_name = re.sub(r"\s*\([^)]*\)\s*", " ", n_low).strip()
            paren_aliases = [p.strip() for p in re.findall(r"\(([^)]+)\)", n_low) if len(p.strip()) >= 4]
            if d_low in q_low:
                matched_ids.append(rid)
                used_spans.append(d_low)
                continue
            name_variants = [n_low]
            if base_name and base_name != n_low and len(base_name) >= 4:
                name_variants.append(base_name)
            name_variants.extend(paren_aliases)
            for variant in name_variants:
                if len(variant) >= 4 and re.search(rf"\b{re.escape(variant)}\b", q_low):
                    if any(variant in span and variant != span for span in used_spans):
                        continue
                    if base_name == "city palace":
                        if city.lower() in q_low:
                            matched_ids.append(rid)
                        elif "jaipur" not in q_low and "udaipur" not in q_low:
                            matched_ids.append(rid)
                    elif base_name == "wonderla amusement park":
                        if city.lower() in q_low or (city == "Bengaluru" and "bangalore" in q_low):
                            matched_ids.append(rid)
                        elif "kochi" not in q_low and "bengaluru" not in q_low and "bangalore" not in q_low:
                            matched_ids.append(rid)
                    else:
                        matched_ids.append(rid)
                        used_spans.append(variant)
                    break

        seen = set()
        unique_ids = []
        for rid in matched_ids:
            if rid not in seen:
                seen.add(rid)
                unique_ids.append(rid)
        return unique_ids

    def _extract_entities(self, q_low: str) -> dict[str, Any]:
        city = None
        for alias, canon in CITY_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_low):
                city = canon
                break
        if city is None:
            for c in self._cities:
                if re.search(rf"\b{re.escape(c.lower())}\b", q_low):
                    city = c
                    break

        state = None
        for alias, canon in STATE_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_low):
                state = canon
                break
        if state is None:
            for s in self._states:
                if re.search(rf"\b{re.escape(s.lower())}\b", q_low):
                    state = s
                    break

        zone = None
        for z in self._zones:
            if re.search(rf"\b{re.escape(z.lower())}\b", q_low):
                zone = z
                break

        categories = []
        for cat in self._categories:
            cl = cat.lower()
            plural = cl + "s" if not cl.endswith("s") else cl
            if re.search(rf"\b({re.escape(cl)}|{re.escape(plural)})\b", q_low):
                categories.append(cat)
        if "beaches" in q_low and "Beach" not in categories:
            categories.append("Beach")
        if "monasteries" in q_low and "Monastery" not in categories:
            categories.append("Monastery")
        if "sanctuaries" in q_low and "Wildlife Sanctuary" not in categories:
            categories.append("Wildlife Sanctuary")

        significances = []
        for sig in self._significance:
            if re.search(rf"\b{re.escape(sig.lower())}\b", q_low):
                significances.append(sig)

        return {
            "city": city,
            "state": state,
            "zone": zone,
            "categories": categories,
            "significances": significances,
        }

    def _extract_constraints(self, q_low: str) -> dict[str, Any]:
        constraints: dict[str, Any] = {}
        if re.search(r"\b(free|no fee|zero fee|no entry fee)\b", q_low):
            constraints["max_fee"] = 0
        else:
            fee_match = re.search(r"(?:under|below|less than|<=?)\s*(?:inr|rs\.?|₹)?\s*(\d+)", q_low)
            if fee_match:
                constraints["max_fee"] = int(fee_match.group(1))

        rating_match = re.search(r"(?:rating|rated|above|over|>=?)\s*(\d(?:\.\d)?)", q_low)
        if rating_match:
            val = float(rating_match.group(1))
            if 1.0 <= val <= 5.0:
                constraints["min_rating"] = val

        if re.search(r"\bdslr\b", q_low):
            if re.search(r"\b(no dslr|dslr not|without dslr|prohibited)\b", q_low):
                constraints["dslr_allowed"] = "No"
            else:
                constraints["dslr_allowed"] = "Yes"

        if "airport" in q_low:
            constraints["airport_within_50km"] = "Yes"

        for time_word in ("Morning", "Afternoon", "Evening", "Night"):
            if re.search(rf"\b{time_word.lower()}\b", q_low):
                constraints["best_time"] = time_word
                break

        dur_match = re.search(r"(?:under|within|less than|<=?)\s*(\d(?:\.\d)?)\s*(?:hrs?|hours?)", q_low)
        if dur_match:
            constraints["max_duration"] = float(dur_match.group(1))

        return constraints

    def _tfidf_fallback(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        top_idx = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in top_idx:
            if sims[idx] >= 0.18:
                results.append((str(self.df.loc[idx, "record_id"]), float(sims[idx])))
        return results

    def _build_relationship_path(self, rec: dict[str, Any]) -> str:
        return (
            f"{rec['display_name']} --[LOCATED_IN]--> {rec['city']} "
            f"--[LOCATED_IN]--> {rec['state']} --[LOCATED_IN]--> {rec['zone']} | "
            f"[HAS_CATEGORY]--> {rec['category']} | [HAS_SIGNIFICANCE]--> {rec['significance']}"
        )

    def _format_record_details(self, rec: dict[str, Any]) -> str:
        return (
            f"{rec['display_name']} ({rec['record_id']}): {rec['category']} ({rec['significance']}) "
            f"in {rec['city']}, {rec['state']} ({rec['zone']} Zone). "
            f"Rating: {_format_rating(rec['google_rating'])} ({rec['google_reviews_lakhs']}L reviews) | "
            f"Fee: {_format_fee(rec['entrance_fee_inr'])} | "
            f"Duration: {_format_duration(rec['visit_duration_hrs'])} | "
            f"Est. Year: {rec['establishment_year']} | "
            f"Best Time: {rec['best_time_to_visit']} | "
            f"Weekly Off: {rec['weekly_off']} | "
            f"DSLR: {rec['dslr_allowed']} | "
            f"Airport <=50km: {rec['airport_within_50km']}."
        )

    def answer_query(self, query: str, limit: int = 5) -> QueryResult:
        q_low = query.lower().strip()
        unavailable_attrs = self._detect_unavailable_attributes(q_low)
        requested_record_attrs = self._detect_requested_record_attrs(q_low)
        matched_ids = self._extract_attractions(q_low)
        entities = self._extract_entities(q_low)
        constraints = self._extract_constraints(q_low)

        is_compare = bool(re.search(r"\b(compare|vs\.?|versus|difference between)\b", q_low))
        is_nearby = bool(re.search(r"\b(near|nearby|around|close to|other places|next to)\b", q_low))

        if is_compare and len(matched_ids) >= 2:
            return self._handle_comparison(query, matched_ids[:2], unavailable_attrs)

        if matched_ids and not is_nearby and len(matched_ids) == 1:
            return self._handle_exact_lookup(
                query,
                matched_ids[0],
                unavailable_attrs,
                requested_record_attrs,
                nearby_limit=limit,
            )

        if is_nearby and matched_ids:
            return self._handle_nearby_lookup(query, matched_ids[0], unavailable_attrs, limit=limit)

        if any([entities["city"], entities["state"], entities["zone"], entities["categories"], entities["significances"], constraints]):
            return self._handle_filter_query(query, entities, constraints, unavailable_attrs, limit=limit)

        if matched_ids:
            return self._handle_exact_lookup(
                query,
                matched_ids[0],
                unavailable_attrs,
                requested_record_attrs,
                nearby_limit=limit,
            )

        tfidf_hits = self._tfidf_fallback(query, top_k=limit)
        if tfidf_hits:
            if len(tfidf_hits) == 1 or (tfidf_hits[0][1] >= 0.45 and (len(tfidf_hits) < 2 or tfidf_hits[0][1] - tfidf_hits[1][1] >= 0.12)):
                return self._handle_exact_lookup(
                    query,
                    tfidf_hits[0][0],
                    unavailable_attrs,
                    requested_record_attrs,
                    nearby_limit=limit,
                    fuzzy_note=f"Matched via TF-IDF similarity ({tfidf_hits[0][1]:.2f}).",
                )
            recs = [self._record_by_id[rid] for rid, _ in tfidf_hits]
            lines = [f"Closest grounded matches for '{query}':"]
            for r in recs:
                lines.append(f"- {self._format_record_details(r)}")
            missing_all = list(unavailable_attrs)
            if missing_all:
                lines.append(
                    f"Unavailable attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_all) + "."
                )
            return QueryResult(
                query=query,
                engine="KnowledgeGraphEngine",
                intent="unknown_attribute" if unavailable_attrs else "fuzzy_lookup",
                answer="\n".join(lines),
                matched_records=recs,
                relationship_paths=[self._build_relationship_path(r) for r in recs],
                missing_attributes=missing_all,
                source_record_ids=[r["record_id"] for r in recs],
            )

        if unavailable_attrs:
            return QueryResult(
                query=query,
                engine="KnowledgeGraphEngine",
                intent="unknown_attribute",
                answer=(
                    f"Requested information ({', '.join(unavailable_attrs)}) is {UNKNOWN_LABEL}. "
                    "No matching attraction record was found either."
                ),
                missing_attributes=unavailable_attrs,
            )

        return QueryResult(
            query=query,
            engine="KnowledgeGraphEngine",
            intent="no_match",
            answer="No matching attraction or relationship found in the dataset.",
        )

    def _handle_exact_lookup(
        self,
        query: str,
        record_id: str,
        unavailable_attrs: list[str],
        requested_record_attrs: list[tuple[str, str]],
        nearby_limit: int = 5,
        fuzzy_note: str = "",
    ) -> QueryResult:
        rec = self._record_by_id[record_id]
        missing_attrs = list(unavailable_attrs)

        for col, label in requested_record_attrs:
            val = rec.get(col)
            if val is None or str(val) == UNKNOWN_LABEL:
                entry = f"{label} ({col})"
                if entry not in missing_attrs:
                    missing_attrs.append(entry)

        for col in rec["missing_fields"]:
            if col not in missing_attrs and not any(f"({col})" in m for m in missing_attrs):
                missing_attrs.append(col)

        nearby = get_nearby_pois(self.graph, record_id, limit=nearby_limit)
        synthetic_used = any(item["is_synthetic"] for item in nearby)

        lines = []
        if fuzzy_note:
            lines.append(fuzzy_note)
        lines.append(self._format_record_details(rec))

        if missing_attrs:
            lines.append(
                f"Unavailable / missing attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_attrs) + "."
            )

        if nearby:
            rel_label = nearby[0]["relation"]
            lines.append(
                f"Nearby POIs ({len(nearby)}, via {rel_label}, is_synthetic=True): "
                + "; ".join(
                    f"{p['display_name']} [{p['category']}, {_format_rating(p['google_rating'])}, {_format_fee(p['entrance_fee_inr'])}]"
                    for p in nearby
                )
                + "."
            )

        intent = "unknown_attribute" if (unavailable_attrs or any(col in rec["missing_fields"] for col, _ in requested_record_attrs)) else "exact_lookup"
        paths = [self._build_relationship_path(rec)]
        if nearby:
            paths.append(
                f"{rec['display_name']} --[{nearby[0]['relation']} | is_synthetic=True]--> "
                + ", ".join(p["display_name"] for p in nearby)
            )

        return QueryResult(
            query=query,
            engine="KnowledgeGraphEngine",
            intent=intent,
            answer="\n".join(lines),
            matched_records=[rec],
            nearby_pois=nearby,
            relationship_paths=paths,
            missing_attributes=missing_attrs,
            synthetic_edges_used=synthetic_used,
            source_record_ids=[rec["record_id"]] + [p["record_id"] for p in nearby],
        )

    def _handle_nearby_lookup(
        self,
        query: str,
        record_id: str,
        unavailable_attrs: list[str],
        limit: int = 5,
    ) -> QueryResult:
        rec = self._record_by_id[record_id]
        nearby = get_nearby_pois(self.graph, record_id, limit=limit)
        synthetic_used = any(item["is_synthetic"] for item in nearby)
        missing_attrs = list(unavailable_attrs)

        lines = [
            f"Reference attraction: {rec['display_name']} ({rec['record_id']}) in {rec['city']}, {rec['state']}."
        ]
        if nearby:
            rel_type = nearby[0]["relation"]
            lines.append(f"Reason: {nearby[0]['synthetic_reason']} (is_synthetic=True).")
            lines.append(f"Nearby POIs via {rel_type}:")
            for p in nearby:
                lines.append(
                    f"- {p['display_name']} ({p['record_id']}): {p['category']} in {p['city']} | "
                    f"Rating {_format_rating(p['google_rating'])} | Fee {_format_fee(p['entrance_fee_inr'])}"
                )
        else:
            lines.append(f"No nearby attractions listed in the dataset for {rec['display_name']}.")

        if missing_attrs:
            lines.append(
                f"Unavailable / missing attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_attrs) + "."
            )

        paths = [self._build_relationship_path(rec)]
        if nearby:
            paths.append(
                f"{rec['display_name']} --[{nearby[0]['relation']} | is_synthetic=True]--> "
                + ", ".join(p["display_name"] for p in nearby)
            )

        return QueryResult(
            query=query,
            engine="KnowledgeGraphEngine",
            intent="unknown_attribute" if unavailable_attrs else "nearby_lookup",
            answer="\n".join(lines),
            matched_records=[rec],
            nearby_pois=nearby,
            relationship_paths=paths,
            missing_attributes=missing_attrs,
            synthetic_edges_used=synthetic_used,
            source_record_ids=[rec["record_id"]] + [p["record_id"] for p in nearby],
        )

    def _handle_filter_query(
        self,
        query: str,
        entities: dict[str, Any],
        constraints: dict[str, Any],
        unavailable_attrs: list[str],
        limit: int = 5,
    ) -> QueryResult:
        sub = self.df.copy()

        filters_applied = []
        if entities["city"]:
            sub = sub[sub["city"] == entities["city"]]
            filters_applied.append(f"city={entities['city']}")
        if entities["state"]:
            sub = sub[sub["state"] == entities["state"]]
            filters_applied.append(f"state={entities['state']}")
        if entities["zone"]:
            sub = sub[sub["zone"] == entities["zone"]]
            filters_applied.append(f"zone={entities['zone']}")
        if entities["categories"]:
            sub = sub[sub["category"].isin(entities["categories"])]
            filters_applied.append(f"category in {entities['categories']}")
        if entities["significances"]:
            sub = sub[sub["significance"].isin(entities["significances"])]
            filters_applied.append(f"significance in {entities['significances']}")

        if "max_fee" in constraints:
            sub = sub[sub["entrance_fee_inr"].notna() & (sub["entrance_fee_inr"] <= constraints["max_fee"])]
            filters_applied.append(f"fee<={constraints['max_fee']}")
        if "min_rating" in constraints:
            sub = sub[sub["google_rating"].notna() & (sub["google_rating"] >= constraints["min_rating"])]
            filters_applied.append(f"rating>={constraints['min_rating']}")
        if "dslr_allowed" in constraints:
            sub = sub[sub["dslr_allowed"] == constraints["dslr_allowed"]]
            filters_applied.append(f"dslr={constraints['dslr_allowed']}")
        if "airport_within_50km" in constraints:
            sub = sub[sub["airport_within_50km"] == constraints["airport_within_50km"]]
            filters_applied.append("airport<=50km")
        if "best_time" in constraints:
            sub = sub[sub["best_time_to_visit"].isin([constraints["best_time"], "All"])]
            filters_applied.append(f"best_time={constraints['best_time']}/All")
        if "max_duration" in constraints:
            sub = sub[sub["visit_duration_hrs"].notna() & (sub["visit_duration_hrs"] <= constraints["max_duration"])]
            filters_applied.append(f"duration<={constraints['max_duration']}h")

        sub = sub.sort_values(
            by=["google_rating", "google_reviews_lakhs", "display_name"],
            ascending=[False, False, True],
        )

        missing_attrs = list(unavailable_attrs)
        if sub.empty:
            lines = [f"No attractions match all constraints ({', '.join(filters_applied)})."]
            if missing_attrs:
                lines.append(
                    f"Unavailable / missing attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_attrs) + "."
                )
            return QueryResult(
                query=query,
                engine="KnowledgeGraphEngine",
                intent="unknown_attribute" if unavailable_attrs else "filter_query",
                answer="\n".join(lines),
                missing_attributes=missing_attrs,
            )

        top = sub.head(limit)
        matched = [_row_to_summary_dict(row) for _, row in top.iterrows()]
        lines = [
            f"Found {len(sub)} attraction(s) matching [{', '.join(filters_applied)}] (showing top {len(matched)}):"
        ]
        for r in matched:
            lines.append(
                f"- {r['display_name']} ({r['record_id']}): {r['category']} ({r['significance']}) in "
                f"{r['city']}, {r['state']} | Rating {_format_rating(r['google_rating'])} | "
                f"Fee {_format_fee(r['entrance_fee_inr'])} | Duration {_format_duration(r['visit_duration_hrs'])} | "
                f"DSLR: {r['dslr_allowed']}"
            )
        if missing_attrs:
            lines.append(
                f"Unavailable / missing attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_attrs) + "."
            )

        paths = [self._build_relationship_path(r) for r in matched[:3]]
        return QueryResult(
            query=query,
            engine="KnowledgeGraphEngine",
            intent="unknown_attribute" if unavailable_attrs else "filter_query",
            answer="\n".join(lines),
            matched_records=matched,
            relationship_paths=paths,
            missing_attributes=missing_attrs,
            source_record_ids=[r["record_id"] for r in matched],
        )

    def _handle_comparison(
        self,
        query: str,
        record_ids: list[str],
        unavailable_attrs: list[str],
    ) -> QueryResult:
        r1 = self._record_by_id[record_ids[0]]
        r2 = self._record_by_id[record_ids[1]]
        missing_attrs = list(unavailable_attrs)
        for r in (r1, r2):
            for col in r["missing_fields"]:
                label = f"{r['display_name']}.{col}"
                if label not in missing_attrs:
                    missing_attrs.append(label)

        lines = [
            f"Comparison: {r1['display_name']} vs {r2['display_name']}",
            f"- Location: {r1['city']}, {r1['state']} vs {r2['city']}, {r2['state']}",
            f"- Category / Significance: {r1['category']} ({r1['significance']}) vs {r2['category']} ({r2['significance']})",
            f"- Google Rating: {_format_rating(r1['google_rating'])} vs {_format_rating(r2['google_rating'])}",
            f"- Entrance Fee: {_format_fee(r1['entrance_fee_inr'])} vs {_format_fee(r2['entrance_fee_inr'])}",
            f"- Duration: {_format_duration(r1['visit_duration_hrs'])} vs {_format_duration(r2['visit_duration_hrs'])}",
            f"- Establishment Year: {r1['establishment_year']} vs {r2['establishment_year']}",
            f"- Best Time: {r1['best_time_to_visit']} vs {r2['best_time_to_visit']}",
            f"- DSLR Allowed: {r1['dslr_allowed']} vs {r2['dslr_allowed']}",
            f"- Weekly Off: {r1['weekly_off']} vs {r2['weekly_off']}",
        ]
        if missing_attrs:
            lines.append(
                f"Unavailable / missing attributes ({UNKNOWN_LABEL}): " + ", ".join(missing_attrs) + "."
            )
        return QueryResult(
            query=query,
            engine="KnowledgeGraphEngine",
            intent="comparison_lookup",
            answer="\n".join(lines),
            matched_records=[r1, r2],
            relationship_paths=[self._build_relationship_path(r1), self._build_relationship_path(r2)],
            missing_attributes=missing_attrs,
            source_record_ids=[r1["record_id"], r2["record_id"]],
        )

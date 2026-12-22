from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

UNKNOWN_LABEL = "Not available in dataset"

RAW_CSV_DEFAULT = Path("data/Top Indian Places to Visit.csv")
CLEAN_CSV_DEFAULT = Path("data/attractions.csv")
REPORT_JSON_DEFAULT = Path("data/cleaning_report.json")

COLUMN_MAP = {
    "Zone": "zone",
    "State": "state",
    "City": "city",
    "Name": "name",
    "Type": "category",
    "Establishment Year": "establishment_year",
    "time needed to visit in hrs": "visit_duration_hrs",
    "Google review rating": "google_rating",
    "Entrance Fee in INR": "entrance_fee_inr",
    "Airport with 50km Radius": "airport_within_50km",
    "Weekly Off": "weekly_off",
    "Significance": "significance",
    "DSLR Allowed": "dslr_allowed",
    "Number of google review in lakhs": "google_reviews_lakhs",
    "Best Time to visit": "best_time_to_visit",
}

STATE_ALIASES = {
    "maharastra": "Maharashtra",
}

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "new delhi": "Delhi",
}

BEST_TIME_ALIASES = {
    "anytime": "All",
}

NULL_TOKENS = {"", "none", "null", "nan", "n/a", "na", "unknown", "not available", "-"}

UNAVAILABLE_DATASET_ATTRIBUTES = {
    "opening_hours": "Exact opening and closing hours",
    "coordinates": "GPS latitude/longitude coordinates",
    "phone": "Contact phone number or website",
    "ticket_url": "Online ticket booking URL",
    "parking": "Parking availability",
    "wheelchair_access": "Wheelchair accessibility",
    "dress_code": "Dress code or entry rules",
    "distance_km": "Exact road distance between attractions (km)",
}


def _clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def _canonical_alias(value: str, aliases: dict[str, str]) -> tuple[str, bool]:
    key = value.lower()
    if key in aliases and aliases[key] != value:
        return aliases[key], True
    return value, False


def load_and_clean_dataset(
    csv_path: str | Path = RAW_CSV_DEFAULT,
    export_clean_path: str | Path | None = None,
    export_report_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, normalize, deduplicate, and track missing attributes for attractions."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw_df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    raw_row_count = len(raw_df)

    dropped_columns = [c for c in raw_df.columns if c.strip() == "" or c.startswith("Unnamed:")]
    df = raw_df.drop(columns=dropped_columns, errors="ignore").copy()

    rename_map = {c: COLUMN_MAP[c] for c in df.columns if c in COLUMN_MAP}
    df = df.rename(columns=rename_map)

    for col in df.columns:
        df[col] = df[col].map(_clean_text)

    state_merges: dict[str, int] = {}
    city_merges: dict[str, int] = {}
    best_time_merges: dict[str, int] = {}

    normalized_states = []
    for val in df["state"]:
        canon, changed = _canonical_alias(val, STATE_ALIASES)
        if changed:
            key = f"{val} -> {canon}"
            state_merges[key] = state_merges.get(key, 0) + 1
        normalized_states.append(canon)
    df["state"] = normalized_states

    normalized_cities = []
    for val in df["city"]:
        canon, changed = _canonical_alias(val, CITY_ALIASES)
        if changed:
            key = f"{val} -> {canon}"
            city_merges[key] = city_merges.get(key, 0) + 1
        normalized_cities.append(canon)
    df["city"] = normalized_cities

    normalized_best_times = []
    for val in df["best_time_to_visit"]:
        canon, changed = _canonical_alias(val, BEST_TIME_ALIASES)
        if changed:
            key = f"{val} -> {canon}"
            best_time_merges[key] = best_time_merges.get(key, 0) + 1
        normalized_best_times.append(canon)
    df["best_time_to_visit"] = normalized_best_times

    est_years = []
    for val in df["establishment_year"]:
        if val.lower() in NULL_TOKENS:
            est_years.append(UNKNOWN_LABEL)
        else:
            est_years.append(val)
    df["establishment_year"] = est_years

    weekly_off_clean = []
    weekly_off_notes = []
    ambiguous_weekly_off = []
    for idx, val in enumerate(df["weekly_off"]):
        low = val.lower()
        if low == "none":
            weekly_off_clean.append("No weekly off (open all week)")
            weekly_off_notes.append("explicit_none")
        elif low == "yes":
            weekly_off_clean.append(UNKNOWN_LABEL)
            weekly_off_notes.append("ambiguous_yes_unspecified_day")
            ambiguous_weekly_off.append(f"{df.loc[idx, 'name']} ({df.loc[idx, 'city']})")
        elif low in NULL_TOKENS:
            weekly_off_clean.append(UNKNOWN_LABEL)
            weekly_off_notes.append("missing")
        else:
            weekly_off_clean.append(val)
            weekly_off_notes.append("specified_day")
    df["weekly_off"] = weekly_off_clean
    df["weekly_off_status"] = weekly_off_notes

    for num_col in ("visit_duration_hrs", "google_rating", "google_reviews_lakhs"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    df["entrance_fee_inr"] = pd.to_numeric(df["entrance_fee_inr"], errors="coerce")

    df["_orig_idx"] = range(len(df))
    df["_dedup_key"] = (
        df["name"].str.lower().str.strip() + "||" + df["city"].str.lower().str.strip()
    )

    core_cols = [
        "zone",
        "state",
        "city",
        "name",
        "category",
        "establishment_year",
        "visit_duration_hrs",
        "google_rating",
        "entrance_fee_inr",
        "airport_within_50km",
        "weekly_off",
        "significance",
        "dslr_allowed",
        "google_reviews_lakhs",
        "best_time_to_visit",
    ]

    def _completeness_score(row: pd.Series) -> int:
        score = 0
        for col in core_cols:
            val = row[col]
            if pd.isna(val):
                continue
            if str(val).strip() == UNKNOWN_LABEL:
                continue
            score += 1
        return score

    df["_completeness"] = df.apply(_completeness_score, axis=1)
    df["_reviews_sort"] = df["google_reviews_lakhs"].fillna(-1.0)

    removed_duplicates: list[dict[str, Any]] = []
    keep_indices: list[int] = []

    for _, group in df.groupby("_dedup_key", sort=False):
        if len(group) == 1:
            keep_indices.append(int(group.index[0]))
            continue
        ranked = group.sort_values(
            by=["_completeness", "_reviews_sort", "_orig_idx"],
            ascending=[False, False, True],
        )
        winner = ranked.iloc[0]
        keep_indices.append(int(winner.name))
        for _, loser in ranked.iloc[1:].iterrows():
            diffs = []
            for col in core_cols:
                if str(winner[col]) != str(loser[col]):
                    diffs.append(f"{col}: kept={winner[col]!r}, dropped={loser[col]!r}")
            removed_duplicates.append(
                {
                    "name": str(loser["name"]),
                    "city": str(loser["city"]),
                    "kept_orig_row": int(winner["_orig_idx"]),
                    "dropped_orig_row": int(loser["_orig_idx"]),
                    "reason": "duplicate (name, city); kept higher completeness record",
                    "differences": diffs,
                }
            )

    clean_df = df.loc[sorted(keep_indices)].copy().reset_index(drop=True)
    clean_df = clean_df.drop(columns=["_orig_idx", "_dedup_key", "_completeness", "_reviews_sort"])

    clean_df.insert(0, "record_id", [f"ATT_{i + 1:03d}" for i in range(len(clean_df))])

    name_counts = clean_df["name"].str.lower().value_counts()
    ambiguous_names = set(name_counts[name_counts > 1].index)
    clean_df["display_name"] = [
        f"{row['name']} ({row['city']})" if row["name"].lower() in ambiguous_names else row["name"]
        for _, row in clean_df.iterrows()
    ]

    missing_fields_col = []
    missing_counts: dict[str, int] = {}
    for _, row in clean_df.iterrows():
        missing = []
        for col in core_cols:
            val = row[col]
            if pd.isna(val) or str(val).strip() == UNKNOWN_LABEL:
                missing.append(col)
                missing_counts[col] = missing_counts.get(col, 0) + 1
        missing_fields_col.append("; ".join(missing) if missing else "None")
    clean_df["missing_fields"] = missing_fields_col

    report: dict[str, Any] = {
        "source_file": str(path),
        "raw_row_count": raw_row_count,
        "clean_row_count": len(clean_df),
        "duplicates_removed_count": len(removed_duplicates),
        "removed_duplicates": removed_duplicates,
        "dropped_columns": dropped_columns,
        "state_alias_merges": state_merges,
        "city_alias_merges": city_merges,
        "best_time_alias_merges": best_time_merges,
        "ambiguous_weekly_off_flagged": ambiguous_weekly_off,
        "missing_attribute_counts": missing_counts,
        "unique_zones": int(clean_df["zone"].nunique()),
        "unique_states": int(clean_df["state"].nunique()),
        "unique_cities": int(clean_df["city"].nunique()),
        "unique_categories": int(clean_df["category"].nunique()),
        "unique_significance": int(clean_df["significance"].nunique()),
        "shared_name_disambiguated": sorted(
            clean_df.loc[clean_df["name"].str.lower().isin(ambiguous_names), "display_name"].tolist()
        ),
        "unavailable_schema_attributes": UNAVAILABLE_DATASET_ATTRIBUTES,
    }

    if export_clean_path is not None:
        out_csv = Path(export_clean_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(out_csv, index=False, encoding="utf-8")

    if export_report_path is not None:
        out_json = Path(export_report_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean_df, report


def load_clean_dataset_with_fallback(
    clean_csv_path: str | Path = CLEAN_CSV_DEFAULT,
    raw_csv_path: str | Path = RAW_CSV_DEFAULT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the cleaned dataset, building it from raw CSV if needed."""
    return load_and_clean_dataset(
        csv_path=raw_csv_path,
        export_clean_path=clean_csv_path,
        export_report_path=REPORT_JSON_DEFAULT,
    )


if __name__ == "__main__":
    df_clean, summary = load_and_clean_dataset(
        csv_path=RAW_CSV_DEFAULT,
        export_clean_path=CLEAN_CSV_DEFAULT,
        export_report_path=REPORT_JSON_DEFAULT,
    )
    print(f"Cleaned {summary['raw_row_count']} -> {summary['clean_row_count']} rows")
    print(f"Duplicates removed: {summary['duplicates_removed_count']}")
    print(f"State merges: {summary['state_alias_merges']}")
    print(f"City merges: {summary['city_alias_merges']}")
    print(f"Best time merges: {summary['best_time_alias_merges']}")
    print(f"Missing attribute counts: {summary['missing_attribute_counts']}")
    print(f"Saved clean dataset to: {CLEAN_CSV_DEFAULT}")
    print(f"Saved cleaning report to: {REPORT_JSON_DEFAULT}")

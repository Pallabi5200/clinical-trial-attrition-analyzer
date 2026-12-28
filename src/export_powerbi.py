"""Export clean Star-Schema CSV tables for Power BI from SQLite & Phase 3 ML outputs.

Generates 6 ready-to-import CSVs under ``data/processed/powerbi/``:
  - ``fact_trials.csv``           (central fact table — 1 row per unique nct_id)
  - ``dim_sponsor.csv``           (sponsor dimension — PK: sponsor_id)
  - ``dim_phase.csv``             (phase dimension with sort order — PK: phase_id)
  - ``dim_therapeutic_area.csv``  (therapeutic area dimension — PK: area_id)
  - ``dim_location_country.csv``  (trial-country bridge for map visuals — FK: nct_id)
  - ``dim_model_metrics.csv``     (ML model evaluation KPIs for Power BI cards)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DB_PATH, POWERBI_DIR, PROCESSED_DATA_DIR

PHASE_SORT_ORDER: dict[str, int] = {
    "PHASE1": 1,
    "PHASE1/PHASE2": 2,
    "PHASE2": 3,
    "PHASE2/PHASE3": 4,
    "PHASE3": 5,
    "UNKNOWN": 99,
}

AREA_DISPLAY_NAMES: dict[str, str] = {
    "oncology": "Oncology",
    "neurology": "Neurology (Nervous System)",
    "neurology+oncology": "Neuro-Oncology (Overlap)",
}


def assign_site_bucket(site_count: int) -> str:
    """Map clinical site count into standardized operational footprint buckets."""
    if site_count <= 0:
        return "0 sites (Missing)"
    if site_count == 1:
        return "1 site (Single-Center)"
    if site_count <= 5:
        return "2-5 sites (Small Multi-Center)"
    if site_count <= 20:
        return "6-20 sites (Mid Multi-Center)"
    return "21+ sites (Large Global/Multi-Center)"


def export_powerbi_star_schema(
    db_path: Path = DB_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = POWERBI_DIR,
) -> dict[str, int]:
    """Export star-schema CSVs for Power BI and return row counts per file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        # 1. Dimension: Sponsors
        dim_sponsor = pd.read_sql_query(
            """
            SELECT sponsor_id, sponsor_name, sponsor_class
            FROM sponsors
            ORDER BY sponsor_id;
            """,
            conn,
        )

        # 2. Core Trial + Aggregated Operational Metrics
        trials_df = pd.read_sql_query(
            """
            WITH loc_agg AS (
                SELECT
                    nct_id,
                    COUNT(location_id) AS site_count,
                    COUNT(DISTINCT country) AS country_count
                FROM locations
                GROUP BY nct_id
            ),
            int_agg AS (
                SELECT nct_id, COUNT(intervention_id) AS intervention_count
                FROM interventions
                GROUP BY nct_id
            ),
            cond_agg AS (
                SELECT nct_id, COUNT(condition_id) AS condition_count
                FROM conditions
                GROUP BY nct_id
            )
            SELECT
                t.nct_id,
                t.brief_title,
                t.sponsor_id,
                t.therapeutic_area,
                t.primary_phase,
                t.overall_status,
                t.is_early_attrition,
                t.is_recruitment_stopped,
                t.enrollment_count,
                t.enrollment_type,
                t.start_date,
                t.completion_date,
                t.why_stopped,
                COALESCE(la.site_count, 0) AS site_count,
                COALESCE(la.country_count, 0) AS country_count,
                COALESCE(ia.intervention_count, 0) AS intervention_count,
                COALESCE(ca.condition_count, 0) AS condition_count
            FROM trials t
            LEFT JOIN loc_agg la ON t.nct_id = la.nct_id
            LEFT JOIN int_agg ia ON t.nct_id = ia.nct_id
            LEFT JOIN cond_agg ca ON t.nct_id = ca.nct_id
            ORDER BY t.nct_id;
            """,
            conn,
        )

        # 3. Location-Country Bridge (enables Power BI map visuals by country)
        dim_location_country = pd.read_sql_query(
            """
            SELECT
                nct_id,
                COALESCE(NULLIF(TRIM(country), ''), 'Unknown') AS country,
                COUNT(location_id) AS site_count_in_country
            FROM locations
            GROUP BY nct_id, COALESCE(NULLIF(TRIM(country), ''), 'Unknown')
            ORDER BY nct_id, country;
            """,
            conn,
        )
    finally:
        conn.close()

    # 4. Dimension: Phase (with clean surrogate key + sort order)
    unique_phases = sorted(
        trials_df["primary_phase"].dropna().unique().tolist(),
        key=lambda p: (PHASE_SORT_ORDER.get(p, 50), p),
    )
    dim_phase = pd.DataFrame(
        [
            {
                "phase_id": idx + 1,
                "primary_phase": phase,
                "phase_sort_order": PHASE_SORT_ORDER.get(phase, 50),
            }
            for idx, phase in enumerate(unique_phases)
        ]
    )
    phase_map = dict(zip(dim_phase["primary_phase"], dim_phase["phase_id"]))

    # 5. Dimension: Therapeutic Area (with surrogate key + display name)
    unique_areas = sorted(trials_df["therapeutic_area"].dropna().unique().tolist())
    dim_therapeutic_area = pd.DataFrame(
        [
            {
                "area_id": idx + 1,
                "therapeutic_area": area,
                "area_display_name": AREA_DISPLAY_NAMES.get(area, area.title()),
            }
            for idx, area in enumerate(unique_areas)
        ]
    )
    area_map = dict(zip(dim_therapeutic_area["therapeutic_area"], dim_therapeutic_area["area_id"]))

    # Merge Phase 3 eligibility complexity & ML risk predictions if available
    pred_path = processed_dir / "trial_risk_predictions.csv"
    if pred_path.exists():
        preds_df = pd.read_csv(pred_path)
        keep_cols = [
            "nct_id",
            "inclusion_count",
            "exclusion_count",
            "total_criteria_count",
            "exclusion_ratio",
            "eligibility_char_len",
            "has_biomarker_req",
            "has_missing_locations",
            "split",
            "predicted_attrition_risk",
            "risk_tier",
        ]
        available_cols = [c for c in keep_cols if c in preds_df.columns]
        trials_df = trials_df.merge(preds_df[available_cols], on="nct_id", how="left")

    # Build clean Fact Table with star-schema foreign keys
    fact_trials = trials_df.copy()
    fact_trials["phase_id"] = fact_trials["primary_phase"].map(phase_map)
    fact_trials["area_id"] = fact_trials["therapeutic_area"].map(area_map)
    fact_trials["site_bucket"] = fact_trials["site_count"].astype(int).apply(assign_site_bucket)

    fact_cols = [
        "nct_id",
        "brief_title",
        "sponsor_id",
        "phase_id",
        "area_id",
        "overall_status",
        "is_early_attrition",
        "is_recruitment_stopped",
        "site_count",
        "site_bucket",
        "country_count",
        "intervention_count",
        "condition_count",
        "enrollment_count",
        "enrollment_type",
        "start_date",
        "completion_date",
        "why_stopped",
        "inclusion_count",
        "exclusion_count",
        "total_criteria_count",
        "exclusion_ratio",
        "eligibility_char_len",
        "has_biomarker_req",
        "has_missing_locations",
        "split",
        "predicted_attrition_risk",
        "risk_tier",
    ]
    fact_trials = fact_trials[[c for c in fact_cols if c in fact_trials.columns]]

    # 6. Model Metrics Table (for Power BI ML KPI cards)
    metrics_rows: list[dict[str, object]] = []
    summary_path = processed_dir / "model_evaluation_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as fh:
            eval_summary = json.load(fh)
        champ = eval_summary.get("champion_model", "")
        for model_name, m in eval_summary.get("models", {}).items():
            metrics_rows.append(
                {
                    "model_name": model_name,
                    "is_champion": 1 if model_name == champ else 0,
                    "cv_roc_auc_mean": m.get("cv_roc_auc_mean"),
                    "test_roc_auc": m.get("test_roc_auc"),
                    "test_pr_auc": m.get("test_pr_auc"),
                    "test_precision_at_0_5": m.get("test_precision_at_0_5"),
                    "test_recall_at_0_5": m.get("test_recall_at_0_5"),
                    "test_f1_at_0_5": m.get("test_f1_at_0_5"),
                }
            )
    dim_model_metrics = pd.DataFrame(metrics_rows)

    exports = {
        "fact_trials.csv": fact_trials,
        "dim_sponsor.csv": dim_sponsor,
        "dim_phase.csv": dim_phase,
        "dim_therapeutic_area.csv": dim_therapeutic_area,
        "dim_location_country.csv": dim_location_country,
        "dim_model_metrics.csv": dim_model_metrics,
    }

    row_counts: dict[str, int] = {}
    for filename, df in exports.items():
        df.to_csv(output_dir / filename, index=False)
        row_counts[filename] = int(len(df))
    return row_counts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Power BI star-schema export."""
    parser = argparse.ArgumentParser(
        description="Export Power BI star-schema CSVs to data/processed/powerbi/."
    )
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=POWERBI_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    counts = export_powerbi_star_schema(
        db_path=args.db_path,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
    )
    print("\n" + "=" * 68)
    print(f"POWER BI STAR-SCHEMA CSV EXPORTS READY: {args.output_dir}")
    print("=" * 68)
    for fname, cnt in counts.items():
        print(f"  - {fname:<28}: {cnt:>7,} rows")
    print("=" * 68 + "\n")

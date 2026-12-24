"""SQLite 3NF ETL loader and analytical SQL runner for Phase 2.

Transforms cached ClinicalTrials.gov v2 JSON pages into a normalized 3NF SQLite
database (``data/clinical_trials.db``) with tables:
``sponsors``, ``trials``, ``conditions``, ``interventions``, ``locations``,
and ``qc_audit_log``.
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ANALYTICS_SQL_PATH, DB_PATH, RAW_DATA_DIR, SCHEMA_PATH
from src.fetch_trials import extract_overall_status
from src.qc_audit import (
    RECRUITMENT_KEYWORDS_PATTERN,
    STOPPED_STATUSES,
    deduplicate_studies,
    load_all_cached_studies,
    run_qc_audit,
)


def normalize_primary_phase(phases: list[str] | None) -> tuple[str | None, str]:
    """Normalize a list of API phase strings into raw and canonical labels.

    Examples:
        ``['PHASE1', 'PHASE2']`` -> ``('PHASE1|PHASE2', 'PHASE1/PHASE2')``
        ``['PHASE3']``           -> ``('PHASE3', 'PHASE3')``
        ``None`` or ``[]``       -> ``(None, 'UNKNOWN')``
    """
    if not phases:
        return None, "UNKNOWN"
    cleaned = sorted({str(p).strip().upper() for p in phases if str(p).strip()})
    if not cleaned:
        return None, "UNKNOWN"
    phase_raw = "|".join(cleaned)
    primary_phase = "/".join(cleaned)
    return phase_raw, primary_phase


def is_recruitment_related_stop(overall_status: str, why_stopped: str | None) -> int:
    """Return 1 if a stopped trial's ``whyStopped`` cites recruitment/accrual issues."""
    if overall_status not in STOPPED_STATUSES:
        return 0
    if not isinstance(why_stopped, str) or not why_stopped.strip():
        return 0
    return 1 if RECRUITMENT_KEYWORDS_PATTERN.search(why_stopped) else 0


def parse_trial_record(
    nct_id: str,
    study: dict[str, Any],
    areas: list[str],
) -> dict[str, Any]:
    """Extract normalized sponsor, trial, condition, intervention, and location rows."""
    ps = study.get("protocolSection", {})
    ident_mod = ps.get("identificationModule", {})
    status_mod = ps.get("statusModule", {})
    sponsor_mod = ps.get("sponsorCollaboratorsModule", {})
    design_mod = ps.get("designModule", {})
    cond_mod = ps.get("conditionsModule", {})
    arm_mod = ps.get("armsInterventionsModule", {})
    elig_mod = ps.get("eligibilityModule", {})
    loc_mod = ps.get("contactsLocationsModule", {})

    # Sponsor (3NF lookup entity)
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    sponsor_name = (lead_sponsor.get("name") or "UNKNOWN").strip() or "UNKNOWN"
    sponsor_class = (lead_sponsor.get("class") or "UNKNOWN").strip().upper() or "UNKNOWN"

    # Status & attrition flags
    overall_status = extract_overall_status(study)
    is_early_attrition = 1 if overall_status in STOPPED_STATUSES else 0
    why_stopped_raw = status_mod.get("whyStopped")
    why_stopped = (
        " ".join(why_stopped_raw.strip().split())
        if isinstance(why_stopped_raw, str) and why_stopped_raw.strip()
        else None
    )
    is_recruitment_stopped = is_recruitment_related_stop(overall_status, why_stopped)

    # Phase & enrollment
    phase_raw, primary_phase = normalize_primary_phase(design_mod.get("phases"))
    enrollment_info = design_mod.get("enrollmentInfo")
    if isinstance(enrollment_info, dict) and enrollment_info.get("count") is not None:
        enrollment_count = int(enrollment_info["count"])
        enrollment_type = (enrollment_info.get("type") or "UNSPECIFIED").strip().upper()
    else:
        enrollment_count = None
        enrollment_type = "MISSING"

    # Eligibility
    elig_text_raw = elig_mod.get("eligibilityCriteria")
    eligibility_criteria = (
        elig_text_raw.strip()
        if isinstance(elig_text_raw, str) and elig_text_raw.strip()
        else None
    )
    hv_raw = elig_mod.get("healthyVolunteers")
    healthy_volunteers = int(bool(hv_raw)) if isinstance(hv_raw, bool) else None

    trial_row = {
        "nct_id": nct_id,
        "brief_title": ident_mod.get("briefTitle"),
        "therapeutic_area": "+".join(sorted(set(areas))),
        "study_type": design_mod.get("studyType"),
        "overall_status": overall_status,
        "is_early_attrition": is_early_attrition,
        "phase_raw": phase_raw,
        "primary_phase": primary_phase,
        "enrollment_count": enrollment_count,
        "enrollment_type": enrollment_type,
        "start_date": status_mod.get("startDateStruct", {}).get("date"),
        "completion_date": status_mod.get("completionDateStruct", {}).get("date"),
        "study_first_submit_date": status_mod.get("studyFirstSubmitDate"),
        "eligibility_criteria": eligibility_criteria,
        "eligibility_sex": elig_mod.get("sex"),
        "minimum_age": elig_mod.get("minimumAge"),
        "healthy_volunteers": healthy_volunteers,
        "why_stopped": why_stopped,
        "is_recruitment_stopped": is_recruitment_stopped,
    }

    # Child rows: conditions (deduplicated per trial)
    conditions = sorted(
        {
            str(c).strip()
            for c in (cond_mod.get("conditions") or [])
            if isinstance(c, str) and c.strip()
        }
    )

    # Child rows: interventions (deduplicated per trial)
    interventions_seen: set[tuple[str, str]] = set()
    interventions: list[tuple[str, str]] = []
    for item in arm_mod.get("interventions") or []:
        if not isinstance(item, dict):
            continue
        i_name = (item.get("name") or "").strip()
        if not i_name:
            continue
        i_type = (item.get("type") or "UNKNOWN").strip().upper() or "UNKNOWN"
        key = (i_type, i_name)
        if key not in interventions_seen:
            interventions_seen.add(key)
            interventions.append(key)

    # Child rows: locations
    locations: list[tuple[str | None, str | None, str | None, str | None]] = []
    for loc in loc_mod.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        locations.append(
            (
                loc.get("facility"),
                loc.get("city"),
                loc.get("state"),
                loc.get("country"),
            )
        )

    return {
        "sponsor": (sponsor_name, sponsor_class),
        "trial": trial_row,
        "conditions": conditions,
        "interventions": interventions,
        "locations": locations,
    }


def init_database(conn: sqlite3.Connection, schema_path: Path = SCHEMA_PATH) -> None:
    """Initialize SQLite tables and indexes from ``sql/schema.sql``."""
    conn.execute("PRAGMA foreign_keys = ON;")
    schema_sql = schema_path.read_text(encoding="utf-8")
    conn.executescript(schema_sql)


def _insert_qc_audit_rows(
    conn: sqlite3.Connection,
    qc_report: dict[str, Any],
    run_timestamp: str,
) -> int:
    """Persist structured QC audit findings into the ``qc_audit_log`` table."""
    dedup = qc_report["deduplication"]
    miss = qc_report["missingness"]
    stopped = qc_report["stopped_trials_summary"]

    rows: list[tuple[str, str, str, str, str]] = [
        (
            run_timestamp,
            "deduplication",
            "total_raw_records",
            str(dedup["total_raw_records"]),
            "Total raw study records read across cached therapeutic area JSON pages",
        ),
        (
            run_timestamp,
            "deduplication",
            "unique_nct_ids",
            str(dedup["unique_nct_ids"]),
            "Distinct trials loaded into trials table after nct_id deduplication",
        ),
        (
            run_timestamp,
            "deduplication",
            "cross_area_duplicate_nct_ids",
            str(dedup["cross_area_duplicate_nct_ids"]),
            "Trials matched by both Oncology and Neurology queries (tagged neurology+oncology)",
        ),
        (
            run_timestamp,
            "deduplication",
            "missing_nct_id_records",
            str(dedup["missing_nct_id_records"]),
            "Raw records lacking an nctId primary key",
        ),
        (
            run_timestamp,
            "recruitment_signal",
            "total_stopped_trials",
            str(stopped["total_stopped_trials"]),
            "Unique TERMINATED + WITHDRAWN trials",
        ),
        (
            run_timestamp,
            "recruitment_signal",
            "recruitment_attributed_stops",
            str(stopped["recruitment_keyword_matches"]),
            f"{stopped['recruitment_keyword_share_of_stated_reasons_pct']}% of stopped trials with stated whyStopped",
        ),
    ]

    for field_name, stats in miss.items():
        rows.append(
            (
                run_timestamp,
                "missingness",
                f"missing_{field_name}",
                f"{stats['missing_count']} ({stats['missing_pct']}%)",
                f"Denominator: {stats['denominator']} trials",
            )
        )

    for enroll_type, count in qc_report["enrollment_info_types"].items():
        rows.append(
            (
                run_timestamp,
                "leakage_audit",
                f"enrollment_type_{enroll_type}",
                str(count),
                "Enrollment type distribution (ACTUAL enrollment is post-hoc on stopped trials)",
            )
        )

    conn.executemany(
        """
        INSERT INTO qc_audit_log (
            run_timestamp_utc, check_category, metric_name, metric_value, notes
        ) VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def load_studies_to_sqlite(
    studies_by_area: dict[str, list[dict[str, Any]]],
    db_path: Path = DB_PATH,
    schema_path: Path = SCHEMA_PATH,
) -> dict[str, int]:
    """Load deduplicated raw studies into the 3NF SQLite database.

    Args:
        studies_by_area: Mapping of therapeutic area to raw study dicts.
        db_path: Target SQLite database path.
        schema_path: Path to ``sql/schema.sql``.

    Returns:
        Dictionary of row counts inserted into each table.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    unique_studies, _ = deduplicate_studies(studies_by_area)
    qc_report = run_qc_audit(studies_by_area)
    run_timestamp = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(db_path)
    try:
        init_database(conn, schema_path=schema_path)
        sponsor_cache: dict[str, int] = {}

        with conn:
            for nct_id, entry in unique_studies.items():
                parsed = parse_trial_record(
                    nct_id=nct_id,
                    study=entry["study"],
                    areas=entry["areas"],
                )
                sponsor_name, sponsor_class = parsed["sponsor"]

                if sponsor_name not in sponsor_cache:
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO sponsors (sponsor_name, sponsor_class) VALUES (?, ?)",
                        (sponsor_name, sponsor_class),
                    )
                    if cur.lastrowid and cur.rowcount > 0:
                        sponsor_cache[sponsor_name] = int(cur.lastrowid)
                    else:
                        row = conn.execute(
                            "SELECT sponsor_id FROM sponsors WHERE sponsor_name = ?",
                            (sponsor_name,),
                        ).fetchone()
                        sponsor_cache[sponsor_name] = int(row[0])

                sponsor_id = sponsor_cache[sponsor_name]
                t = parsed["trial"]

                conn.execute(
                    """
                    INSERT INTO trials (
                        nct_id, brief_title, therapeutic_area, study_type,
                        overall_status, is_early_attrition, phase_raw, primary_phase,
                        sponsor_id, enrollment_count, enrollment_type,
                        start_date, completion_date, study_first_submit_date,
                        eligibility_criteria, eligibility_sex, minimum_age,
                        healthy_volunteers, why_stopped, is_recruitment_stopped
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        t["nct_id"],
                        t["brief_title"],
                        t["therapeutic_area"],
                        t["study_type"],
                        t["overall_status"],
                        t["is_early_attrition"],
                        t["phase_raw"],
                        t["primary_phase"],
                        sponsor_id,
                        t["enrollment_count"],
                        t["enrollment_type"],
                        t["start_date"],
                        t["completion_date"],
                        t["study_first_submit_date"],
                        t["eligibility_criteria"],
                        t["eligibility_sex"],
                        t["minimum_age"],
                        t["healthy_volunteers"],
                        t["why_stopped"],
                        t["is_recruitment_stopped"],
                    ),
                )

                if parsed["conditions"]:
                    conn.executemany(
                        "INSERT OR IGNORE INTO conditions (nct_id, condition_name) VALUES (?, ?)",
                        [(nct_id, cname) for cname in parsed["conditions"]],
                    )

                if parsed["interventions"]:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO interventions (
                            nct_id, intervention_type, intervention_name
                        ) VALUES (?, ?, ?)
                        """,
                        [(nct_id, itype, iname) for itype, iname in parsed["interventions"]],
                    )

                if parsed["locations"]:
                    conn.executemany(
                        """
                        INSERT INTO locations (nct_id, facility, city, state, country)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        [(nct_id, *loc) for loc in parsed["locations"]],
                    )

            _insert_qc_audit_rows(conn, qc_report, run_timestamp)

        table_names = (
            "sponsors",
            "trials",
            "conditions",
            "interventions",
            "locations",
            "qc_audit_log",
        )
        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in table_names
        }
        return counts
    finally:
        conn.close()


def split_named_sql_queries(sql_text: str) -> list[tuple[str, str]]:
    """Parse ``-- QUERY: <Title>`` sections from an analytical SQL file."""
    queries: list[tuple[str, str]] = []
    current_title: str | None = None
    buffer: list[str] = []

    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- QUERY:"):
            if current_title is not None:
                stmt = "\n".join(buffer).strip()
                if stmt:
                    queries.append((current_title, stmt))
            current_title = stripped.removeprefix("-- QUERY:").strip()
            buffer = []
        elif current_title is not None:
            buffer.append(line)

    if current_title is not None:
        stmt = "\n".join(buffer).strip()
        if stmt:
            queries.append((current_title, stmt))
    return queries


def run_analytics_queries(
    db_path: Path = DB_PATH,
    analytics_sql_path: Path = ANALYTICS_SQL_PATH,
) -> list[dict[str, Any]]:
    """Execute all analytical SQL queries and return structured results."""
    sql_text = analytics_sql_path.read_text(encoding="utf-8")
    named_queries = split_named_sql_queries(sql_text)
    results: list[dict[str, Any]] = []

    conn = sqlite3.connect(db_path)
    try:
        for title, sql in named_queries:
            cur = conn.execute(sql)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchall()
            results.append({"title": title, "columns": columns, "rows": rows})
    finally:
        conn.close()
    return results


def print_table(title: str, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
    """Pretty-print a SQL result set as a clean ASCII table."""
    print(f"\n--- {title} ---")
    if not columns:
        print("(no columns returned)")
        return
    str_rows = [["" if v is None else str(v) for v in row] for row in rows]
    widths = [
        max(len(col), *(len(r[idx]) for r in str_rows)) if str_rows else len(col)
        for idx, col in enumerate(columns)
    ]
    header = " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns))
    sep = "-+-".join("-" * w for w in widths)
    print(header)
    print(sep)
    for row in str_rows:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(columns))))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Phase 2 SQLite loader & analytics runner."""
    parser = argparse.ArgumentParser(
        description="Build the 3NF SQLite database from cached JSON and run analytical SQL queries."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory containing cached raw JSON pages.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help="Output path for the SQLite database.",
    )
    parser.add_argument(
        "--skip-analytics",
        action="store_true",
        help="Only load the database without printing analytical SQL results.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    studies_by_area = load_all_cached_studies(raw_dir=args.raw_dir)
    row_counts = load_studies_to_sqlite(studies_by_area, db_path=args.db_path)

    print("\n" + "=" * 72)
    print(f"3NF SQLITE DATABASE LOADED: {args.db_path}")
    print("=" * 72)
    for table_name, count in row_counts.items():
        print(f"  - {table_name:<18}: {count:>7,} rows")
    print("=" * 72)

    if not args.skip_analytics:
        print("\n" + "=" * 72)
        print("ANALYTICAL SQL RESULTS (CTEs + WINDOW FUNCTIONS)")
        print("=" * 72)
        for res in run_analytics_queries(db_path=args.db_path):
            print_table(res["title"], res["columns"], res["rows"])

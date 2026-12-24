"""Data Quality (QC) audit module for cached ClinicalTrials.gov v2 JSON pages.

Inspects raw cached study pages without silently dropping records, reporting:
  - Within-area and cross-area duplicate ``nctId`` counts (e.g., neuro-oncology overlap)
  - Missingness rates for key design, date, and outcome fields
  - Enrollment type distribution (``ACTUAL`` vs ``ESTIMATED``) for leakage awareness
  - Top 10 raw ``whyStopped`` reasons among ``TERMINATED`` / ``WITHDRAWN`` trials
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, THERAPEUTIC_QUERIES
from src.fetch_trials import extract_nct_id, extract_overall_status, load_cached_pages

STOPPED_STATUSES: frozenset[str] = frozenset({"TERMINATED", "WITHDRAWN"})

RECRUITMENT_KEYWORDS_PATTERN: re.Pattern[str] = re.compile(
    r"\b("
    r"accrual|recruit\w*|enroll\w*|enrol\w*|patient\w*|subject\w*|"
    r"participant\w*|slow|low\s+rate|insufficient\s+(?:patient|subject|sample|number)"
    r")\b",
    flags=re.IGNORECASE,
)


def load_all_cached_studies(
    raw_dir: Path = RAW_DATA_DIR,
    areas: tuple[str, ...] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load cached study lists for each configured therapeutic area."""
    area_names = areas or tuple(THERAPEUTIC_QUERIES.keys())
    return {area: load_cached_pages(area, raw_dir) for area in area_names}


def deduplicate_studies(
    studies_by_area: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Deduplicate studies by ``nctId`` while logging every duplicate occurrence.

    Args:
        studies_by_area: Mapping of therapeutic area to raw study list.

    Returns:
        Tuple of:
          - ``unique_studies``: dict mapping ``nctId`` -> ``{"study": dict, "areas": list[str]}``
          - ``dedup_report``: detailed counts of missing IDs, within-area duplicates,
            and cross-area overlaps.
    """
    unique_studies: dict[str, dict[str, Any]] = {}
    within_area_duplicates: dict[str, int] = defaultdict(int)
    missing_nct_id_count = 0
    total_raw_records = 0

    for area, studies in studies_by_area.items():
        seen_in_area: set[str] = set()
        for study in studies:
            total_raw_records += 1
            nct_id = extract_nct_id(study)
            if not nct_id:
                missing_nct_id_count += 1
                continue

            if nct_id in seen_in_area:
                within_area_duplicates[area] += 1
                continue
            seen_in_area.add(nct_id)

            if nct_id not in unique_studies:
                unique_studies[nct_id] = {"study": study, "areas": [area]}
            else:
                unique_studies[nct_id]["areas"].append(area)

    cross_area_ids = sorted(
        nct_id for nct_id, entry in unique_studies.items() if len(entry["areas"]) > 1
    )

    dedup_report = {
        "total_raw_records": total_raw_records,
        "unique_nct_ids": len(unique_studies),
        "missing_nct_id_records": missing_nct_id_count,
        "within_area_duplicates": dict(within_area_duplicates),
        "cross_area_duplicate_nct_ids": len(cross_area_ids),
        "cross_area_sample_nct_ids": cross_area_ids[:10],
    }
    return unique_studies, dedup_report


def _is_missing_text(value: Any) -> bool:
    """Return True if a text value is None or blank whitespace."""
    return not isinstance(value, str) or not value.strip()


def run_qc_audit(
    studies_by_area: dict[str, list[dict[str, Any]]],
    top_n_reasons: int = 10,
) -> dict[str, Any]:
    """Run a comprehensive Data Quality audit on raw cached studies.

    Args:
        studies_by_area: Mapping of therapeutic area to raw study records.
        top_n_reasons: Number of top ``whyStopped`` reasons to return.

    Returns:
        Structured QC audit dictionary.
    """
    unique_studies, dedup_report = deduplicate_studies(studies_by_area)
    total_unique = len(unique_studies)

    missing_counts: Counter[str] = Counter()
    enrollment_type_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    area_tag_counts: Counter[str] = Counter()
    why_stopped_counter: Counter[str] = Counter()

    stopped_total = 0
    stopped_missing_why = 0
    stopped_recruitment_related = 0

    for entry in unique_studies.values():
        study = entry["study"]
        areas = entry["areas"]
        area_label = "+".join(sorted(areas))
        area_tag_counts[area_label] += 1

        ps = study.get("protocolSection", {})
        status_mod = ps.get("statusModule", {})
        design_mod = ps.get("designModule", {})
        loc_mod = ps.get("contactsLocationsModule", {})
        elig_mod = ps.get("eligibilityModule", {})

        status = extract_overall_status(study)
        status_counts[status] += 1

        # 1. enrollmentInfo & enrollment count/type
        enrollment_info = design_mod.get("enrollmentInfo")
        if not isinstance(enrollment_info, dict) or enrollment_info.get("count") is None:
            missing_counts["enrollmentInfo"] += 1
            enrollment_type_counts["MISSING"] += 1
        else:
            enroll_type = enrollment_info.get("type") or "UNSPECIFIED"
            enrollment_type_counts[enroll_type] += 1

        # 2. phases
        phases = design_mod.get("phases")
        if not isinstance(phases, list) or len(phases) == 0:
            missing_counts["phases"] += 1

        # 3. locations
        locations = loc_mod.get("locations")
        if not isinstance(locations, list) or len(locations) == 0:
            missing_counts["locations"] += 1

        # 4. eligibilityCriteria
        if _is_missing_text(elig_mod.get("eligibilityCriteria")):
            missing_counts["eligibilityCriteria"] += 1

        # 5. Start & completion dates (per AGENTS.md integrity rules)
        start_date = status_mod.get("startDateStruct", {}).get("date")
        if _is_missing_text(start_date):
            missing_counts["startDate"] += 1

        completion_date = status_mod.get("completionDateStruct", {}).get("date")
        if _is_missing_text(completion_date):
            missing_counts["completionDate"] += 1

        # 6. whyStopped (overall + specifically among TERMINATED/WITHDRAWN)
        why_stopped = status_mod.get("whyStopped")
        if _is_missing_text(why_stopped):
            missing_counts["whyStopped_all_trials"] += 1

        if status in STOPPED_STATUSES:
            stopped_total += 1
            if _is_missing_text(why_stopped):
                stopped_missing_why += 1
            else:
                cleaned_reason = " ".join(why_stopped.strip().split())
                why_stopped_counter[cleaned_reason] += 1
                if RECRUITMENT_KEYWORDS_PATTERN.search(cleaned_reason):
                    stopped_recruitment_related += 1

    def _rate(count: int, denom: int) -> dict[str, Any]:
        pct = round((count / denom) * 100, 2) if denom else 0.0
        return {"missing_count": count, "denominator": denom, "missing_pct": pct}

    missingness = {
        "enrollmentInfo": _rate(missing_counts["enrollmentInfo"], total_unique),
        "phases": _rate(missing_counts["phases"], total_unique),
        "locations": _rate(missing_counts["locations"], total_unique),
        "eligibilityCriteria": _rate(missing_counts["eligibilityCriteria"], total_unique),
        "startDate": _rate(missing_counts["startDate"], total_unique),
        "completionDate": _rate(missing_counts["completionDate"], total_unique),
        "whyStopped_all_trials": _rate(missing_counts["whyStopped_all_trials"], total_unique),
        "whyStopped_stopped_trials_only": _rate(stopped_missing_why, stopped_total),
    }

    stopped_with_reason = stopped_total - stopped_missing_why
    recruitment_share_pct = (
        round((stopped_recruitment_related / stopped_with_reason) * 100, 2)
        if stopped_with_reason
        else 0.0
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deduplication": dedup_report,
        "unique_studies_by_area_tag": dict(sorted(area_tag_counts.items())),
        "unique_studies_by_status": dict(sorted(status_counts.items())),
        "enrollment_info_types": dict(sorted(enrollment_type_counts.items())),
        "missingness": missingness,
        "stopped_trials_summary": {
            "total_stopped_trials": stopped_total,
            "with_why_stopped_text": stopped_with_reason,
            "missing_why_stopped_text": stopped_missing_why,
            "recruitment_keyword_matches": stopped_recruitment_related,
            "recruitment_keyword_share_of_stated_reasons_pct": recruitment_share_pct,
            "top_why_stopped_reasons": [
                {"reason": reason, "count": count}
                for reason, count in why_stopped_counter.most_common(top_n_reasons)
            ],
        },
    }


def print_qc_report(report: dict[str, Any]) -> None:
    """Print a plain-English Data Quality report to stdout."""
    dedup = report["deduplication"]
    miss = report["missingness"]
    stopped = report["stopped_trials_summary"]

    print("\n" + "=" * 72)
    print("DATA QUALITY (QC) AUDIT REPORT — CLINICALTRIALS.GOV CACHED JSON")
    print("=" * 72)

    print("\n1. Record Counts & Deduplication")
    print(f"   - Total raw study records inspected : {dedup['total_raw_records']:,}")
    print(f"   - Unique trials (by nctId)          : {dedup['unique_nct_ids']:,}")
    print(f"   - Records missing nctId             : {dedup['missing_nct_id_records']:,}")
    print(
        f"   - Cross-area duplicate nctIds       : {dedup['cross_area_duplicate_nct_ids']:,}"
        " (e.g., neuro-oncology trials matched by both queries)"
    )
    if dedup["within_area_duplicates"]:
        print(f"   - Within-area duplicates            : {dedup['within_area_duplicates']}")
    if dedup["cross_area_sample_nct_ids"]:
        sample_str = ", ".join(dedup["cross_area_sample_nct_ids"][:5])
        print(f"   - Sample overlapping nctIds         : {sample_str}")

    print("\n2. Unique Trial Distribution")
    print("   By Therapeutic Tag:")
    for tag, count in report["unique_studies_by_area_tag"].items():
        print(f"     - {tag:<24}: {count:>5,}")
    print("   By Final Status:")
    total_unique = dedup["unique_nct_ids"]
    for status, count in report["unique_studies_by_status"].items():
        pct = (count / total_unique * 100) if total_unique else 0.0
        print(f"     - {status:<24}: {count:>5,} ({pct:5.1f}%)")

    print("\n3. Field Missingness Rates (across unique trials)")
    field_labels = [
        ("enrollmentInfo", "enrollmentInfo (count)"),
        ("phases", "phases"),
        ("locations", "locations (site list)"),
        ("eligibilityCriteria", "eligibilityCriteria"),
        ("startDate", "startDateStruct.date"),
        ("completionDate", "completionDateStruct.date"),
        ("whyStopped_all_trials", "whyStopped (all trials)"),
        ("whyStopped_stopped_trials_only", "whyStopped (TERMINATED/WITHDRAWN only)"),
    ]
    for key, label in field_labels:
        stats = miss[key]
        print(
            f"   - {label:<40}: {stats['missing_count']:>5,} / {stats['denominator']:>5,} "
            f"({stats['missing_pct']:5.2f}%)"
        )

    print("\n4. Enrollment Type Breakdown (Leakage Awareness Check)")
    for enroll_type, count in report["enrollment_info_types"].items():
        pct = (count / total_unique * 100) if total_unique else 0.0
        print(f"   - {enroll_type:<24}: {count:>5,} ({pct:5.1f}%)")

    print("\n5. Terminated & Withdrawn Trials — Why Stopped Analysis")
    print(f"   - Total TERMINATED + WITHDRAWN trials : {stopped['total_stopped_trials']:,}")
    print(f"   - Trials with stated whyStopped text  : {stopped['with_why_stopped_text']:,}")
    print(
        f"   - Mentioning recruitment/accrual/enrollment keywords: "
        f"{stopped['recruitment_keyword_matches']:,} "
        f"({stopped['recruitment_keyword_share_of_stated_reasons_pct']:.1f}% of stated reasons)"
    )
    print("\n   Top 10 Raw 'whyStopped' Reasons:")
    for rank, item in enumerate(stopped["top_why_stopped_reasons"], start=1):
        print(f"     {rank:>2}. [{item['count']:>3}x] {item['reason']}")
    print("=" * 72 + "\n")


def save_qc_report(
    report: dict[str, Any],
    output_path: Path = PROCESSED_DATA_DIR / "qc_audit_summary.json",
) -> Path:
    """Persist the structured QC audit report as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the QC audit script."""
    parser = argparse.ArgumentParser(
        description="Run Data Quality (QC) audit on cached ClinicalTrials.gov v2 JSON pages."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory containing cached raw JSON pages.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_DIR / "qc_audit_summary.json",
        help="Output path for the JSON QC audit summary.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    studies_by_area = load_all_cached_studies(raw_dir=args.raw_dir)
    audit_report = run_qc_audit(studies_by_area)
    saved_path = save_qc_report(audit_report, output_path=args.output)
    print_qc_report(audit_report)
    print(f"Saved structured QC audit report to: {saved_path}")

"""ClinicalTrials.gov REST API v2 ingestion module with local JSON caching.

Fetches balanced samples of Oncology and Neurology (Nervous System Diseases)
Phase I-III interventional trials with final outcomes (COMPLETED, TERMINATED,
WITHDRAWN), using cursor-based ``pageToken`` pagination and polite rate-limiting.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import (
    ADVANCED_FILTER,
    API_BASE_URL,
    DEFAULT_PAGE_SIZE,
    DEFAULT_STUDIES_PER_AREA,
    RATE_LIMIT_SECONDS,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    TARGET_STATUSES,
    THERAPEUTIC_QUERIES,
)


def build_query_params(
    condition_query: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    page_token: str | None = None,
) -> dict[str, Any]:
    """Construct ClinicalTrials.gov API v2 query parameters.

    Args:
        condition_query: Condition search expression (e.g., ``"Oncology"``).
        page_size: Number of studies to request per page (max 1000).
        page_token: Optional ``nextPageToken`` cursor from the previous page.

    Returns:
        Dictionary of URL query parameters for ``/api/v2/studies``.
    """
    params: dict[str, Any] = {
        "query.cond": condition_query,
        "filter.overallStatus": ",".join(TARGET_STATUSES),
        "filter.advanced": ADVANCED_FILTER,
        "pageSize": page_size,
        "countTotal": "true",
    }
    if page_token:
        params["pageToken"] = page_token
    return params


def fetch_page(
    session: requests.Session,
    params: dict[str, Any],
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch a single page from ClinicalTrials.gov API v2 with retry backoff.

    Args:
        session: Reusable ``requests.Session`` object.
        params: Query parameter dictionary.
        timeout: Request timeout in seconds.
        max_retries: Maximum retry attempts on transient HTTP/network errors.

    Returns:
        Parsed JSON response dictionary.

    Raises:
        requests.HTTPError: If the API returns a non-retryable or persistent error.
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(API_BASE_URL, params=params, timeout=timeout)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                backoff = 1.5 * attempt
                time.sleep(backoff)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
            else:
                raise
    raise RuntimeError("Unreachable retry state") from last_exc


def load_cached_pages(area_name: str, raw_dir: Path) -> list[dict[str, Any]]:
    """Load previously cached raw JSON page files for a therapeutic area.

    Args:
        area_name: Therapeutic area key (e.g., ``"oncology"``).
        raw_dir: Directory containing cached ``{area_name}_page_*.json`` files.

    Returns:
        Flattened list of raw study dictionaries across all cached pages.
    """
    page_files = sorted(raw_dir.glob(f"{area_name}_page_*.json"))
    studies: list[dict[str, Any]] = []
    for page_file in page_files:
        with page_file.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        studies.extend(payload.get("studies", []))
    return studies


def fetch_therapeutic_area(
    area_name: str,
    condition_query: str,
    max_studies: int = DEFAULT_STUDIES_PER_AREA,
    page_size: int = DEFAULT_PAGE_SIZE,
    output_dir: Path = RAW_DATA_DIR,
    force_refresh: bool = False,
    rate_limit_seconds: float = RATE_LIMIT_SECONDS,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch and cache raw study pages for a single therapeutic area.

    Uses locally cached JSON pages when present unless ``force_refresh=True``.

    Args:
        area_name: Normalized area label (e.g., ``"oncology"``).
        condition_query: ClinicalTrials.gov condition query string.
        max_studies: Maximum number of studies to collect for this area.
        page_size: Number of studies requested per API page.
        output_dir: Directory where raw JSON pages are saved.
        force_refresh: If True, re-fetch from the API and overwrite cached files.
        rate_limit_seconds: Delay in seconds between consecutive API requests.
        session: Optional ``requests.Session`` (useful for testing/mocking).

    Returns:
        Tuple of (list of raw study dicts, area ingestion metadata dict).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_pages = sorted(output_dir.glob(f"{area_name}_page_*.json"))

    if existing_pages and not force_refresh:
        cached_studies = load_cached_pages(area_name, output_dir)
        meta = {
            "area": area_name,
            "condition_query": condition_query,
            "source": "cache",
            "pages_loaded": len(existing_pages),
            "studies_fetched": len(cached_studies),
        }
        return cached_studies, meta

    if force_refresh:
        for old_file in existing_pages:
            old_file.unlink()

    own_session = session is None
    active_session = session or requests.Session()
    active_session.headers.setdefault(
        "User-Agent", "ClinicalTrialAttritionAnalyzer/1.0 (Portfolio Research Project)"
    )

    studies: list[dict[str, Any]] = []
    page_token: str | None = None
    page_num = 0
    api_total_count: int | None = None

    try:
        while len(studies) < max_studies:
            remaining = max_studies - len(studies)
            current_page_size = min(page_size, remaining)
            params = build_query_params(
                condition_query=condition_query,
                page_size=current_page_size,
                page_token=page_token,
            )
            payload = fetch_page(active_session, params)
            if api_total_count is None and "totalCount" in payload:
                api_total_count = payload["totalCount"]

            page_studies = payload.get("studies", [])
            if not page_studies:
                break

            page_num += 1
            page_path = output_dir / f"{area_name}_page_{page_num:03d}.json"
            with page_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

            studies.extend(page_studies)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

            if len(studies) < max_studies and rate_limit_seconds > 0:
                time.sleep(rate_limit_seconds)
    finally:
        if own_session:
            active_session.close()

    meta = {
        "area": area_name,
        "condition_query": condition_query,
        "source": "api",
        "api_total_available": api_total_count,
        "pages_saved": page_num,
        "studies_fetched": len(studies),
    }
    return studies, meta


def extract_nct_id(study: dict[str, Any]) -> str | None:
    """Safely extract ``nctId`` from a ClinicalTrials.gov v2 study record."""
    return (
        study.get("protocolSection", {})
        .get("identificationModule", {})
        .get("nctId")
    )


def extract_overall_status(study: dict[str, Any]) -> str:
    """Safely extract ``overallStatus`` from a ClinicalTrials.gov v2 study record."""
    return (
        study.get("protocolSection", {})
        .get("statusModule", {})
        .get("overallStatus")
        or "UNKNOWN"
    )


def summarize_ingestion(
    studies_by_area: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute ingestion counts by therapeutic area, status, and unique NCT IDs.

    Args:
        studies_by_area: Mapping of therapeutic area name to list of study dicts.

    Returns:
        Summary dictionary suitable for console printing or JSON serialization.
    """
    total_fetched = 0
    all_nct_ids: list[str] = []
    overall_status_counts: Counter[str] = Counter()
    area_breakdown: dict[str, dict[str, Any]] = {}

    for area, studies in studies_by_area.items():
        status_counts: Counter[str] = Counter()
        area_ncts: set[str] = set()
        for study in studies:
            status = extract_overall_status(study)
            status_counts[status] += 1
            overall_status_counts[status] += 1
            nct_id = extract_nct_id(study)
            if nct_id:
                all_nct_ids.append(nct_id)
                area_ncts.add(nct_id)

        total_fetched += len(studies)
        area_breakdown[area] = {
            "total": len(studies),
            "unique_nct_ids": len(area_ncts),
            "by_status": dict(sorted(status_counts.items())),
        }

    unique_nct_count = len(set(all_nct_ids))
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records_fetched": total_fetched,
        "unique_nct_ids": unique_nct_count,
        "duplicate_records_across_queries": len(all_nct_ids) - unique_nct_count,
        "overall_by_status": dict(sorted(overall_status_counts.items())),
        "by_therapeutic_area": area_breakdown,
    }


def print_ingestion_summary(summary: dict[str, Any]) -> None:
    """Print a readable ingestion summary to stdout."""
    print("\n" + "=" * 68)
    print("CLINICALTRIALS.GOV API v2 INGESTION SUMMARY")
    print("=" * 68)
    print(f"Total study records fetched : {summary['total_records_fetched']:,}")
    print(f"Unique NCT IDs              : {summary['unique_nct_ids']:,}")
    print(
        f"Overlap / duplicate records : {summary['duplicate_records_across_queries']:,}"
    )

    print("\nBreakdown by Therapeutic Area:")
    for area, stats in summary["by_therapeutic_area"].items():
        print(
            f"  - {area.title():<12}: {stats['total']:,} fetched "
            f"({stats['unique_nct_ids']:,} unique)"
        )
        for status, count in stats["by_status"].items():
            pct = (count / stats["total"] * 100) if stats["total"] else 0.0
            print(f"      {status:<12}: {count:>5,} ({pct:5.1f}%)")

    print("\nCombined Status Breakdown (raw fetched records):")
    total = summary["total_records_fetched"]
    for status, count in summary["overall_by_status"].items():
        pct = (count / total * 100) if total else 0.0
        print(f"  - {status:<12}: {count:>5,} ({pct:5.1f}%)")
    print("=" * 68 + "\n")


def run_ingestion(
    max_studies_per_area: int = DEFAULT_STUDIES_PER_AREA,
    page_size: int = DEFAULT_PAGE_SIZE,
    output_dir: Path = RAW_DATA_DIR,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run full Phase 1 ingestion across all configured therapeutic areas."""
    studies_by_area: dict[str, list[dict[str, Any]]] = {}
    area_metadata: list[dict[str, Any]] = []

    for area_name, condition_query in THERAPEUTIC_QUERIES.items():
        print(
            f"Ingesting '{area_name}' (query.cond='{condition_query}', "
            f"target={max_studies_per_area})..."
        )
        studies, meta = fetch_therapeutic_area(
            area_name=area_name,
            condition_query=condition_query,
            max_studies=max_studies_per_area,
            page_size=page_size,
            output_dir=output_dir,
            force_refresh=force_refresh,
        )
        studies_by_area[area_name] = studies
        area_metadata.append(meta)
        print(
            f"  -> Loaded {meta['studies_fetched']:,} studies via {meta['source']}"
            + (
                f" (API total available: {meta['api_total_available']:,})"
                if meta.get("api_total_available") is not None
                else ""
            )
        )

    summary = summarize_ingestion(studies_by_area)
    summary["area_metadata"] = area_metadata

    manifest_path = output_dir / "ingestion_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print_ingestion_summary(summary)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="Fetch Oncology & Neurology Phase I-III trials from ClinicalTrials.gov API v2."
    )
    parser.add_argument(
        "--max-studies",
        type=int,
        default=DEFAULT_STUDIES_PER_AREA,
        help=f"Maximum studies to fetch per therapeutic area (default: {DEFAULT_STUDIES_PER_AREA}).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=f"Number of studies per API page (default: {DEFAULT_PAGE_SIZE}).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore locally cached JSON pages and re-fetch from the API.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ingestion(
        max_studies_per_area=args.max_studies,
        page_size=args.page_size,
        force_refresh=args.force_refresh,
    )

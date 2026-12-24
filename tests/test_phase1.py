"""Unit tests for Phase 1 ingestion, caching, deduplication, and QC auditing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from src.fetch_trials import (
    build_query_params,
    extract_nct_id,
    extract_overall_status,
    fetch_therapeutic_area,
    summarize_ingestion,
)
from src.qc_audit import deduplicate_studies, run_qc_audit


def _make_study(
    nct_id: str | None = "NCT00000001",
    status: str = "COMPLETED",
    why_stopped: str | None = None,
    enrollment_count: int | None = 100,
    enrollment_type: str | None = "ACTUAL",
    phases: list[str] | None = None,
    locations: list[dict[str, Any]] | None = None,
    eligibility_criteria: str | None = "Inclusion Criteria:\n- Age >= 18",
    start_date: str | None = "2020-01-01",
    completion_date: str | None = "2022-01-01",
) -> dict[str, Any]:
    """Build a minimal ClinicalTrials.gov v2 study payload for testing."""
    ident_mod: dict[str, Any] = {}
    if nct_id is not None:
        ident_mod["nctId"] = nct_id

    status_mod: dict[str, Any] = {"overallStatus": status}
    if why_stopped is not None:
        status_mod["whyStopped"] = why_stopped
    if start_date is not None:
        status_mod["startDateStruct"] = {"date": start_date}
    if completion_date is not None:
        status_mod["completionDateStruct"] = {"date": completion_date}

    design_mod: dict[str, Any] = {}
    if phases is not None:
        design_mod["phases"] = phases
    if enrollment_count is not None:
        enroll: dict[str, Any] = {"count": enrollment_count}
        if enrollment_type is not None:
            enroll["type"] = enrollment_type
        design_mod["enrollmentInfo"] = enroll

    loc_mod: dict[str, Any] = {}
    if locations is not None:
        loc_mod["locations"] = locations

    elig_mod: dict[str, Any] = {}
    if eligibility_criteria is not None:
        elig_mod["eligibilityCriteria"] = eligibility_criteria

    return {
        "protocolSection": {
            "identificationModule": ident_mod,
            "statusModule": status_mod,
            "designModule": design_mod,
            "contactsLocationsModule": loc_mod,
            "eligibilityModule": elig_mod,
        }
    }


class TestFetchTrials(unittest.TestCase):
    """Tests for API parameter building, pagination, caching, and summarization."""

    def test_build_query_params_with_and_without_token(self) -> None:
        params_first = build_query_params("Oncology", page_size=100)
        self.assertEqual(params_first["query.cond"], "Oncology")
        self.assertEqual(params_first["pageSize"], 100)
        self.assertIn("COMPLETED", params_first["filter.overallStatus"])
        self.assertNotIn("pageToken", params_first)

        params_next = build_query_params("Oncology", page_size=100, page_token="tok_123")
        self.assertEqual(params_next["pageToken"], "tok_123")

    def test_fetch_therapeutic_area_pagination_and_caching(self) -> None:
        page1 = {
            "totalCount": 3,
            "studies": [_make_study("NCT1"), _make_study("NCT2")],
            "nextPageToken": "page_2_token",
        }
        page2 = {
            "studies": [_make_study("NCT3")],
        }

        mock_resp_1 = MagicMock()
        mock_resp_1.status_code = 200
        mock_resp_1.json.return_value = page1

        mock_resp_2 = MagicMock()
        mock_resp_2.status_code = 200
        mock_resp_2.json.return_value = page2

        mock_session = MagicMock()
        mock_session.headers = {}
        mock_session.get.side_effect = [mock_resp_1, mock_resp_2]

        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir)
            studies, meta = fetch_therapeutic_area(
                area_name="oncology",
                condition_query="Oncology",
                max_studies=5,
                page_size=2,
                output_dir=raw_dir,
                force_refresh=False,
                rate_limit_seconds=0.0,
                session=mock_session,
            )

            self.assertEqual(len(studies), 3)
            self.assertEqual(meta["source"], "api")
            self.assertEqual(meta["pages_saved"], 2)
            self.assertTrue((raw_dir / "oncology_page_001.json").exists())
            self.assertTrue((raw_dir / "oncology_page_002.json").exists())
            self.assertEqual(mock_session.get.call_count, 2)

            # Second call should load from cache without calling the API again.
            cached_studies, cached_meta = fetch_therapeutic_area(
                area_name="oncology",
                condition_query="Oncology",
                max_studies=5,
                page_size=2,
                output_dir=raw_dir,
                force_refresh=False,
                rate_limit_seconds=0.0,
                session=mock_session,
            )
            self.assertEqual(len(cached_studies), 3)
            self.assertEqual(cached_meta["source"], "cache")
            self.assertEqual(mock_session.get.call_count, 2)

    def test_extractors_and_summarize_ingestion(self) -> None:
        s1 = _make_study("NCT100", status="COMPLETED")
        s2 = _make_study("NCT200", status="TERMINATED")
        s2_dup = _make_study("NCT200", status="TERMINATED")

        self.assertEqual(extract_nct_id(s1), "NCT100")
        self.assertEqual(extract_overall_status(s2), "TERMINATED")

        summary = summarize_ingestion({"oncology": [s1, s2], "neurology": [s2_dup]})
        self.assertEqual(summary["total_records_fetched"], 3)
        self.assertEqual(summary["unique_nct_ids"], 2)
        self.assertEqual(summary["duplicate_records_across_queries"], 1)


class TestQcAudit(unittest.TestCase):
    """Tests for deduplication logging and Data Quality audit metrics."""

    def test_deduplicate_studies_logs_all_duplicate_types(self) -> None:
        studies_by_area = {
            "oncology": [
                _make_study("NCT001"),
                _make_study("NCT001"),  # within-area duplicate
                _make_study("NCT002"),  # cross-area overlap
                _make_study(None),  # missing nctId
            ],
            "neurology": [
                _make_study("NCT002"),  # cross-area overlap
                _make_study("NCT003"),
            ],
        }

        unique_studies, report = deduplicate_studies(studies_by_area)
        self.assertEqual(len(unique_studies), 3)
        self.assertEqual(report["total_raw_records"], 6)
        self.assertEqual(report["missing_nct_id_records"], 1)
        self.assertEqual(report["within_area_duplicates"], {"oncology": 1})
        self.assertEqual(report["cross_area_duplicate_nct_ids"], 1)
        self.assertEqual(report["cross_area_sample_nct_ids"], ["NCT002"])
        self.assertEqual(unique_studies["NCT002"]["areas"], ["oncology", "neurology"])

    def test_run_qc_audit_missingness_and_why_stopped(self) -> None:
        studies_by_area = {
            "oncology": [
                _make_study(
                    nct_id="NCT1",
                    status="COMPLETED",
                    enrollment_count=50,
                    enrollment_type="ACTUAL",
                    phases=["PHASE2"],
                    locations=[{"country": "United States"}],
                    eligibility_criteria="Inclusion...",
                ),
                _make_study(
                    nct_id="NCT2",
                    status="TERMINATED",
                    why_stopped="Slow accrual",
                    enrollment_count=None,
                    phases=[],
                    locations=[],
                    eligibility_criteria="   ",
                    start_date=None,
                    completion_date=None,
                ),
            ],
            "neurology": [
                _make_study(
                    nct_id="NCT3",
                    status="WITHDRAWN",
                    why_stopped="Slow   accrual",
                    enrollment_count=0,
                    enrollment_type="ACTUAL",
                    phases=["PHASE1"],
                    locations=[{"country": "Germany"}],
                ),
                _make_study(
                    nct_id="NCT4",
                    status="TERMINATED",
                    why_stopped=None,
                    enrollment_count=20,
                    enrollment_type="ESTIMATED",
                    phases=["PHASE3"],
                    locations=[{"country": "France"}],
                ),
            ],
        }

        audit = run_qc_audit(studies_by_area, top_n_reasons=5)
        miss = audit["missingness"]

        self.assertEqual(miss["enrollmentInfo"]["missing_count"], 1)
        self.assertEqual(miss["phases"]["missing_count"], 1)
        self.assertEqual(miss["locations"]["missing_count"], 1)
        self.assertEqual(miss["eligibilityCriteria"]["missing_count"], 1)
        self.assertEqual(miss["startDate"]["missing_count"], 1)
        self.assertEqual(miss["completionDate"]["missing_count"], 1)
        self.assertEqual(miss["whyStopped_stopped_trials_only"]["missing_count"], 1)
        self.assertEqual(miss["whyStopped_stopped_trials_only"]["denominator"], 3)

        stopped = audit["stopped_trials_summary"]
        self.assertEqual(stopped["total_stopped_trials"], 3)
        self.assertEqual(stopped["with_why_stopped_text"], 2)
        self.assertEqual(stopped["recruitment_keyword_matches"], 2)
        self.assertEqual(
            stopped["top_why_stopped_reasons"][0],
            {"reason": "Slow accrual", "count": 2},
        )


if __name__ == "__main__":
    unittest.main()

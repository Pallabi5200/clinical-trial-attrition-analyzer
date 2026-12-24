"""Unit tests for Phase 2 3NF SQLite schema, ETL loader, and analytical SQL queries."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.load_db import (
    is_recruitment_related_stop,
    load_studies_to_sqlite,
    normalize_primary_phase,
    run_analytics_queries,
)


def _build_full_study(
    nct_id: str,
    status: str = "COMPLETED",
    why_stopped: str | None = None,
    phases: list[str] | None = None,
    sponsor_name: str = "Acme Bio",
    sponsor_class: str = "INDUSTRY",
    conditions: list[str] | None = None,
    interventions: list[dict[str, str]] | None = None,
    locations: list[dict[str, str]] | None = None,
    enrollment_count: int | None = 120,
    enrollment_type: str | None = "ACTUAL",
) -> dict[str, Any]:
    """Construct a rich ClinicalTrials.gov v2 study payload for Phase 2 tests."""
    status_mod: dict[str, Any] = {
        "overallStatus": status,
        "startDateStruct": {"date": "2020-01"},
        "completionDateStruct": {"date": "2022-06"},
        "studyFirstSubmitDate": "2019-12-01",
    }
    if why_stopped is not None:
        status_mod["whyStopped"] = why_stopped

    design_mod: dict[str, Any] = {
        "studyType": "INTERVENTIONAL",
        "phases": phases if phases is not None else ["PHASE2"],
    }
    if enrollment_count is not None:
        design_mod["enrollmentInfo"] = {
            "count": enrollment_count,
            "type": enrollment_type or "ACTUAL",
        }

    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct_id,
                "briefTitle": f"Trial {nct_id}",
            },
            "statusModule": status_mod,
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": sponsor_name, "class": sponsor_class}
            },
            "designModule": design_mod,
            "conditionsModule": {"conditions": conditions or ["Glioblastoma"]},
            "armsInterventionsModule": {
                "interventions": interventions
                or [{"type": "DRUG", "name": "Drug X"}]
            },
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion:\n- Adults >= 18",
                "sex": "ALL",
                "minimumAge": "18 Years",
                "healthyVolunteers": False,
            },
            "contactsLocationsModule": {
                "locations": locations
                if locations is not None
                else [{"facility": "Site A", "city": "Boston", "state": "MA", "country": "United States"}]
            },
        }
    }


class TestPhase2Database(unittest.TestCase):
    """Tests for 3NF normalization, deduplication, recruitment flagging, and SQL analytics."""

    def test_normalize_primary_phase(self) -> None:
        self.assertEqual(normalize_primary_phase(["PHASE2", "PHASE1"]), ("PHASE1|PHASE2", "PHASE1/PHASE2"))
        self.assertEqual(normalize_primary_phase(["PHASE3"]), ("PHASE3", "PHASE3"))
        self.assertEqual(normalize_primary_phase([]), (None, "UNKNOWN"))

    def test_is_recruitment_related_stop(self) -> None:
        self.assertEqual(is_recruitment_related_stop("TERMINATED", "Slow accrual of patients"), 1)
        self.assertEqual(is_recruitment_related_stop("WITHDRAWN", "Unable to enroll subjects"), 1)
        self.assertEqual(is_recruitment_related_stop("TERMINATED", "Sponsor business decision"), 0)
        self.assertEqual(is_recruitment_related_stop("COMPLETED", "Slow accrual"), 0)

    def test_3nf_load_deduplication_foreign_keys_and_analytics(self) -> None:
        overlap_study = _build_full_study(
            nct_id="NCT001",
            status="TERMINATED",
            why_stopped="Poor accrual at participating sites",
            phases=["PHASE2"],
            sponsor_name="Acme Bio",
            sponsor_class="INDUSTRY",
            conditions=["Glioblastoma", "Brain Tumor"],
            interventions=[
                {"type": "DRUG", "name": "Drug A"},
                {"type": "DRUG", "name": "Placebo"},
            ],
            locations=[
                {"facility": "Hospital 1", "city": "Boston", "state": "MA", "country": "United States"},
                {"facility": "Hospital 2", "city": "Toronto", "state": "ON", "country": "Canada"},
            ],
        )
        onc_completed = _build_full_study(
            nct_id="NCT002",
            status="COMPLETED",
            phases=["PHASE3"],
            sponsor_name="Acme Bio",
            sponsor_class="INDUSTRY",
            locations=[],  # 0 sites bucket
        )
        neuro_withdrawn = _build_full_study(
            nct_id="NCT003",
            status="WITHDRAWN",
            why_stopped="Sponsor business priorities changed",
            phases=["PHASE1"],
            sponsor_name="National Institute of Neurological Disorders",
            sponsor_class="NIH",
            locations=[{"facility": "NIH Clinic", "city": "Bethesda", "state": "MD", "country": "United States"}],
        )

        studies_by_area = {
            "oncology": [overlap_study, onc_completed],
            "neurology": [overlap_study, neuro_withdrawn],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test_trials.db"
            counts = load_studies_to_sqlite(studies_by_area, db_path=db_path)

            # Verify 3NF row counts
            self.assertEqual(counts["trials"], 3)
            self.assertEqual(counts["sponsors"], 2)  # Acme Bio shared across 2 trials
            self.assertEqual(counts["conditions"], 4)  # 2 + 1 + 1
            self.assertEqual(counts["interventions"], 4)  # 2 + 1 + 1
            self.assertEqual(counts["locations"], 3)  # 2 + 0 + 1
            self.assertGreaterEqual(counts["qc_audit_log"], 10)

            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")

                # Verify cross-area deduplication tag and recruitment flag
                row = conn.execute(
                    "SELECT therapeutic_area, is_early_attrition, is_recruitment_stopped "
                    "FROM trials WHERE nct_id = 'NCT001'"
                ).fetchone()
                self.assertEqual(row, ("neurology+oncology", 1, 1))

                row_nct3 = conn.execute(
                    "SELECT is_early_attrition, is_recruitment_stopped "
                    "FROM trials WHERE nct_id = 'NCT003'"
                ).fetchone()
                self.assertEqual(row_nct3, (1, 0))

                # Verify FK constraint rejects orphan child rows
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(
                        "INSERT INTO conditions (nct_id, condition_name) VALUES ('NCT_MISSING', 'Cancer')"
                    )
            finally:
                conn.close()

            # Verify all 4 analytical SQL queries execute cleanly
            results = run_analytics_queries(db_path=db_path)
            self.assertEqual(len(results), 4)
            self.assertIn("area_attrition_rank", results[0]["columns"])
            self.assertIn("portfolio_share_pct", results[1]["columns"])
            self.assertIn("site_bucket", results[2]["columns"])
            self.assertIn("attrition_rank", results[3]["columns"])


if __name__ == "__main__":
    unittest.main()

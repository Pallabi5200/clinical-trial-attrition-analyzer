"""Unit tests for Phase 3 eligibility regex extraction, leakage checks, and ML pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.load_db import load_studies_to_sqlite
from src.model_attrition import (
    FORBIDDEN_LEAKY_COLUMNS,
    assert_no_data_leakage,
    load_prelaunch_dataset,
    parse_eligibility_criteria,
    train_and_evaluate,
)


def _synthetic_study(
    idx: int,
    status: str,
    sponsor_class: str,
    phase: str,
    n_sites: int,
    eligibility_text: str,
    why_stopped: str | None = None,
) -> dict[str, Any]:
    """Generate a synthetic ClinicalTrials.gov v2 study record for ML pipeline tests."""
    locations = [
        {"facility": f"Site {j}", "city": "City", "state": "ST", "country": f"Country_{j % 3}"}
        for j in range(n_sites)
    ]
    status_mod: dict[str, Any] = {
        "overallStatus": status,
        "startDateStruct": {"date": "2020-01"},
        "completionDateStruct": {"date": "2022-01"},
    }
    if why_stopped is not None:
        status_mod["whyStopped"] = why_stopped

    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": f"NCT{idx:08d}",
                "briefTitle": f"Synthetic Study {idx}",
            },
            "statusModule": status_mod,
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": f"Sponsor {idx % 4}", "class": sponsor_class}
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": [phase],
                "enrollmentInfo": {"count": 5 if status != "COMPLETED" else 200, "type": "ACTUAL"},
            },
            "conditionsModule": {"conditions": ["Condition A"]},
            "armsInterventionsModule": {"interventions": [{"type": "DRUG", "name": "Drug Z"}]},
            "eligibilityModule": {
                "eligibilityCriteria": eligibility_text,
                "sex": "ALL",
                "minimumAge": "18 Years",
                "healthyVolunteers": False,
            },
            "contactsLocationsModule": {"locations": locations},
        }
    }


class TestEligibilityRegexParsing(unittest.TestCase):
    """Tests for regex extraction of eligibility criteria complexity."""

    def test_standard_inclusion_and_exclusion_sections(self) -> None:
        text = """
        Inclusion Criteria:
        - Age >= 18 years
        - Histologically confirmed EGFR mutation positive NSCLC
        - ECOG performance status 0-1

        Exclusion Criteria:
        - Prior systemic chemotherapy
        - Active brain metastases
        """
        feats = parse_eligibility_criteria(text)
        self.assertEqual(feats["inclusion_count"], 3)
        self.assertEqual(feats["exclusion_count"], 2)
        self.assertEqual(feats["total_criteria_count"], 5)
        self.assertAlmostEqual(feats["exclusion_ratio"], 0.4)
        self.assertEqual(feats["has_biomarker_req"], 1)
        self.assertGreater(feats["eligibility_char_len"], 100)

    def test_numbered_criteria_and_missing_text(self) -> None:
        numbered = "Inclusion Criteria:\n1. Adults\n2. Informed consent\nExclusion Criteria:\n1. Pregnant"
        feats = parse_eligibility_criteria(numbered)
        self.assertEqual(feats["inclusion_count"], 2)
        self.assertEqual(feats["exclusion_count"], 1)
        self.assertEqual(feats["has_biomarker_req"], 0)

        empty_feats = parse_eligibility_criteria(None)
        self.assertEqual(empty_feats["total_criteria_count"], 0)
        self.assertEqual(empty_feats["eligibility_char_len"], 0)
        self.assertEqual(empty_feats["exclusion_ratio"], 0.0)


class TestDataLeakagePrevention(unittest.TestCase):
    """Strict unit tests ensuring post-hoc columns can never enter ML features."""

    def test_assert_no_data_leakage_blocks_forbidden_columns(self) -> None:
        # Clean pre-launch features pass
        assert_no_data_leakage(["primary_phase", "sponsor_class", "site_count", "inclusion_count"])

        # Every forbidden post-hoc column must raise ValueError
        for leaky_col in FORBIDDEN_LEAKY_COLUMNS:
            with self.assertRaises(ValueError):
                assert_no_data_leakage(["primary_phase", leaky_col])


class TestMLPipelineEndToEnd(unittest.TestCase):
    """End-to-end test of SQLite loading -> leakage check -> GridSearchCV training."""

    def test_train_and_evaluate_on_synthetic_db(self) -> None:
        onc_studies = []
        neuro_studies = []
        for i in range(1, 31):
            is_stopped = i % 3 == 0
            status = "TERMINATED" if is_stopped else "COMPLETED"
            elig = (
                "Inclusion Criteria:\n- Age >= 18\n- Biomarker positive\n"
                "Exclusion Criteria:\n- Prior therapy\n- Organ failure\n- Pregnancy"
                if is_stopped
                else "Inclusion Criteria:\n- Age >= 18\nExclusion Criteria:\n- Allergy"
            )
            study = _synthetic_study(
                idx=i,
                status=status,
                sponsor_class="OTHER" if is_stopped else "INDUSTRY",
                phase="PHASE2" if i % 2 == 0 else "PHASE3",
                n_sites=1 if is_stopped else 12,
                eligibility_text=elig,
                why_stopped="Slow accrual" if is_stopped else None,
            )
            if i <= 15:
                onc_studies.append(study)
            else:
                neuro_studies.append(study)

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "mini.db"
            load_studies_to_sqlite(
                {"oncology": onc_studies, "neurology": neuro_studies},
                db_path=db_path,
            )

            X, y, nct_ids = load_prelaunch_dataset(db_path=db_path)
            self.assertEqual(len(X), 30)
            self.assertEqual(len(y), 30)
            self.assertEqual(len(nct_ids), 30)
            self.assertTrue(set(X.columns).isdisjoint(FORBIDDEN_LEAKY_COLUMNS))

            summary = train_and_evaluate(
                db_path=db_path,
                test_size=0.25,
                cv_splits=3,
                random_state=42,
                save_outputs=False,
            )

            self.assertIn("logistic_regression", summary["models"])
            self.assertIn("random_forest", summary["models"])
            for model_name in ("logistic_regression", "random_forest"):
                metrics = summary["models"][model_name]
                self.assertGreaterEqual(metrics["test_roc_auc"], 0.0)
                self.assertLessEqual(metrics["test_roc_auc"], 1.0)
                self.assertGreaterEqual(metrics["test_pr_auc"], 0.0)
                self.assertLessEqual(metrics["test_pr_auc"], 1.0)
                self.assertGreater(len(metrics["permutation_importance_roc_auc"]), 0)


if __name__ == "__main__":
    unittest.main()

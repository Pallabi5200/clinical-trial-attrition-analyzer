"""Unit tests for Phase 4 Power BI star-schema exports and Streamlit risk estimator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.dashboard import fit_estimator_pipeline, predict_single_trial_risk
from src.export_powerbi import assign_site_bucket, export_powerbi_star_schema
from src.load_db import load_studies_to_sqlite
from src.model_attrition import train_and_evaluate
from tests.test_pipeline import _synthetic_study


class TestPhase4PowerBIAndDashboard(unittest.TestCase):
    """Tests for star-schema referential integrity and dashboard risk scoring."""

    def test_assign_site_bucket(self) -> None:
        self.assertEqual(assign_site_bucket(0), "0 sites (Missing)")
        self.assertEqual(assign_site_bucket(1), "1 site (Single-Center)")
        self.assertEqual(assign_site_bucket(4), "2-5 sites (Small Multi-Center)")
        self.assertEqual(assign_site_bucket(15), "6-20 sites (Mid Multi-Center)")
        self.assertEqual(assign_site_bucket(40), "21+ sites (Large Global/Multi-Center)")

    def test_star_schema_export_and_dashboard_estimator(self) -> None:
        onc_studies = []
        neuro_studies = []
        for i in range(1, 31):
            is_stopped = i % 3 == 0
            status = "TERMINATED" if is_stopped else "COMPLETED"
            elig = (
                "Inclusion Criteria:\n- Age >= 18\n- EGFR mutation positive\n"
                "Exclusion Criteria:\n- Prior chemo\n- Pregnancy"
                if is_stopped
                else "Inclusion Criteria:\n- Age >= 18\nExclusion Criteria:\n- Allergy"
            )
            study = _synthetic_study(
                idx=i,
                status=status,
                sponsor_class="OTHER" if is_stopped else "INDUSTRY",
                phase="PHASE2" if i % 2 == 0 else "PHASE3",
                n_sites=1 if is_stopped else 15,
                eligibility_text=elig,
                why_stopped="Slow accrual" if is_stopped else None,
            )
            if i <= 15:
                onc_studies.append(study)
            else:
                neuro_studies.append(study)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "mini.db"
            processed_dir = tmp_path / "processed"
            powerbi_dir = processed_dir / "powerbi"

            load_studies_to_sqlite(
                {"oncology": onc_studies, "neurology": neuro_studies},
                db_path=db_path,
            )
            train_and_evaluate(
                db_path=db_path,
                test_size=0.25,
                cv_splits=3,
                random_state=42,
                save_outputs=True,
                output_dir=processed_dir,
            )

            counts = export_powerbi_star_schema(
                db_path=db_path,
                processed_dir=processed_dir,
                output_dir=powerbi_dir,
            )

            self.assertEqual(counts["fact_trials.csv"], 30)
            self.assertGreater(counts["dim_sponsor.csv"], 0)
            self.assertGreater(counts["dim_phase.csv"], 0)
            self.assertGreater(counts["dim_therapeutic_area.csv"], 0)
            self.assertEqual(counts["dim_model_metrics.csv"], 2)

            # Verify Star-Schema FK referential integrity
            fact = pd.read_csv(powerbi_dir / "fact_trials.csv")
            dim_sponsor = pd.read_csv(powerbi_dir / "dim_sponsor.csv")
            dim_phase = pd.read_csv(powerbi_dir / "dim_phase.csv")
            dim_area = pd.read_csv(powerbi_dir / "dim_therapeutic_area.csv")

            self.assertTrue(fact["nct_id"].is_unique)
            self.assertTrue(dim_sponsor["sponsor_id"].is_unique)
            self.assertTrue(set(fact["sponsor_id"]).issubset(set(dim_sponsor["sponsor_id"])))
            self.assertTrue(set(fact["phase_id"]).issubset(set(dim_phase["phase_id"])))
            self.assertTrue(set(fact["area_id"]).issubset(set(dim_area["area_id"])))

            # Verify dashboard estimator pipeline & single-trial prediction
            model = fit_estimator_pipeline(
                predictions_csv=processed_dir / "trial_risk_predictions.csv",
                random_state=42,
            )
            pred = predict_single_trial_risk(
                model,
                therapeutic_area="oncology",
                primary_phase="PHASE2",
                sponsor_class="OTHER",
                site_count=1,
                country_count=1,
                inclusion_count=10,
                exclusion_count=15,
                has_biomarker_req=1,
            )
            self.assertGreaterEqual(pred["probability"], 0.0)
            self.assertLessEqual(pred["probability"], 1.0)
            self.assertIn(pred["risk_tier"], {"Low", "Moderate", "High"})
            self.assertGreater(len(pred["drivers"]), 0)


if __name__ == "__main__":
    unittest.main()

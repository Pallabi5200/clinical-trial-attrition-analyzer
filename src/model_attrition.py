"""Leakage-free pre-launch ML pipeline predicting clinical trial early attrition.

Predicts binary early attrition (1 = TERMINATED or WITHDRAWN, 0 = COMPLETED)
using STRICTLY pre-launch trial design features extracted from the 3NF SQLite
database (``data/clinical_trials.db``):
  - Trial design & sponsor metadata: primary_phase, sponsor_class,
    therapeutic_area, eligibility_sex, healthy_volunteers
  - Operational footprint: site_count, country_count, has_missing_locations,
    intervention_count, condition_count
  - Regex-extracted eligibility criteria complexity: inclusion_count,
    exclusion_count, total_criteria_count, exclusion_ratio,
    eligibility_char_len, has_biomarker_req

Post-hoc / leaky fields (``why_stopped``, ``is_recruitment_stopped``,
``completion_date``, ``overall_status``, ``enrollment_count``,
``enrollment_type``) are explicitly blocked via runtime assertions.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DB_PATH, PROCESSED_DATA_DIR

# Strictly forbidden post-hoc / target columns that MUST NEVER enter X.
# Note: enrollment_count is forbidden because Phase 1 QC showed 88.6% of trials
# report ACTUAL final enrollment (which reflects early termination/withdrawal).
FORBIDDEN_LEAKY_COLUMNS: frozenset[str] = frozenset(
    {
        "why_stopped",
        "is_recruitment_stopped",
        "completion_date",
        "overall_status",
        "enrollment_count",
        "enrollment_type",
        "is_early_attrition",
    }
)

CATEGORICAL_FEATURES: list[str] = [
    "primary_phase",
    "sponsor_class",
    "therapeutic_area",
    "eligibility_sex",
]

NUMERIC_FEATURES: list[str] = [
    "site_count",
    "country_count",
    "has_missing_locations",
    "intervention_count",
    "condition_count",
    "healthy_volunteers",
    "inclusion_count",
    "exclusion_count",
    "total_criteria_count",
    "exclusion_ratio",
    "eligibility_char_len",
    "has_biomarker_req",
]

ALL_PRELAUNCH_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Regex patterns for eligibility criteria complexity parsing
EXCLUSION_HEADER_RE: re.Pattern[str] = re.compile(
    r"(?:^|\n)\s*(?:\d+[.)]\s*)?(?:key\s+)?exclusion\s+criteria\b[^\n]*",
    flags=re.IGNORECASE,
)
INCLUSION_HEADER_RE: re.Pattern[str] = re.compile(
    r"(?:^|\n)\s*(?:\d+[.)]\s*)?(?:key\s+)?inclusion\s+criteria\b[^\n]*",
    flags=re.IGNORECASE,
)
CRITERION_LINE_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:[-*•–]|(?:\d{1,3}|[a-zA-Z])[.)])\s+\S+"
)
BIOMARKER_RE: re.Pattern[str] = re.compile(
    r"\b("
    r"biomarker\w*|mutation\w*|histolog\w*|genomic\w*|genetic\w*|"
    r"receptor\w*|pd-?l1|her2|egfr|braf|kras|alk|brca|mgmt|apoe|"
    r"biomolecular|immunohistochem\w*|ihc|fish\s+assay|cytogenetic\w*"
    r")\b",
    flags=re.IGNORECASE,
)


def _count_criteria_items(section_text: str) -> int:
    """Count individual criteria items inside an inclusion or exclusion block."""
    if not section_text or not section_text.strip():
        return 0
    lines = [ln.strip() for ln in section_text.splitlines() if ln.strip()]
    bulleted = sum(1 for ln in lines if CRITERION_LINE_RE.match(ln))
    if bulleted > 0:
        return bulleted
    # Fallback for unbulleted prose blocks: count non-header lines >= 15 chars
    return sum(1 for ln in lines if len(ln) >= 15)


def parse_eligibility_criteria(text: str | None) -> dict[str, int | float]:
    """Extract structured complexity features from free-text eligibility criteria.

    Args:
        text: Raw ``eligibilityCriteria`` text from ClinicalTrials.gov.

    Returns:
        Dictionary with ``inclusion_count``, ``exclusion_count``,
        ``total_criteria_count``, ``exclusion_ratio``, ``eligibility_char_len``,
        and ``has_biomarker_req``.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "inclusion_count": 0,
            "exclusion_count": 0,
            "total_criteria_count": 0,
            "exclusion_ratio": 0.0,
            "eligibility_char_len": 0,
            "has_biomarker_req": 0,
        }

    cleaned = text.strip()
    char_len = len(cleaned)
    has_biomarker = 1 if BIOMARKER_RE.search(cleaned) else 0

    excl_match = EXCLUSION_HEADER_RE.search(cleaned)
    incl_match = INCLUSION_HEADER_RE.search(cleaned)

    if excl_match:
        incl_start = incl_match.end() if (incl_match and incl_match.start() < excl_match.start()) else 0
        incl_block = cleaned[incl_start : excl_match.start()]
        excl_block = cleaned[excl_match.end() :]
        inclusion_count = _count_criteria_items(incl_block)
        exclusion_count = _count_criteria_items(excl_block)
    elif incl_match:
        incl_block = cleaned[incl_match.end() :]
        inclusion_count = _count_criteria_items(incl_block)
        exclusion_count = 0
    else:
        inclusion_count = _count_criteria_items(cleaned)
        exclusion_count = 0

    total_criteria = inclusion_count + exclusion_count
    exclusion_ratio = round(exclusion_count / total_criteria, 4) if total_criteria > 0 else 0.0

    return {
        "inclusion_count": int(inclusion_count),
        "exclusion_count": int(exclusion_count),
        "total_criteria_count": int(total_criteria),
        "exclusion_ratio": float(exclusion_ratio),
        "eligibility_char_len": int(char_len),
        "has_biomarker_req": int(has_biomarker),
    }


def assert_no_data_leakage(feature_columns: Iterable[str]) -> None:
    """Raise ``ValueError`` if any post-hoc or target column appears in features."""
    leaky_found = sorted(set(feature_columns).intersection(FORBIDDEN_LEAKY_COLUMNS))
    if leaky_found:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! Forbidden post-hoc columns found in feature matrix: {leaky_found}"
        )


def load_prelaunch_dataset(
    db_path: Path = DB_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load strictly pre-launch features and binary target from the 3NF SQLite DB.

    Returns:
        Tuple of ``(X, y, nct_ids)`` where ``X`` contains ONLY pre-launch features
        and ``y`` is ``is_early_attrition`` (1 = TERMINATED/WITHDRAWN, 0 = COMPLETED).
    """
    query = """
        WITH loc_agg AS (
            SELECT
                nct_id,
                COUNT(location_id) AS site_count,
                COUNT(DISTINCT country) AS country_count
            FROM locations
            GROUP BY nct_id
        ),
        int_agg AS (
            SELECT
                nct_id,
                COUNT(intervention_id) AS intervention_count
            FROM interventions
            GROUP BY nct_id
        ),
        cond_agg AS (
            SELECT
                nct_id,
                COUNT(condition_id) AS condition_count
            FROM conditions
            GROUP BY nct_id
        )
        SELECT
            t.nct_id,
            t.is_early_attrition,
            t.primary_phase,
            s.sponsor_class,
            t.therapeutic_area,
            COALESCE(t.eligibility_sex, 'UNKNOWN') AS eligibility_sex,
            t.healthy_volunteers,
            t.eligibility_criteria,
            COALESCE(la.site_count, 0) AS site_count,
            COALESCE(la.country_count, 0) AS country_count,
            COALESCE(ia.intervention_count, 0) AS intervention_count,
            COALESCE(ca.condition_count, 0) AS condition_count
        FROM trials t
        INNER JOIN sponsors s ON t.sponsor_id = s.sponsor_id
        LEFT JOIN loc_agg la ON t.nct_id = la.nct_id
        LEFT JOIN int_agg ia ON t.nct_id = ia.nct_id
        LEFT JOIN cond_agg ca ON t.nct_id = ca.nct_id
        ORDER BY t.nct_id;
    """
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    # Regex-parse eligibility criteria complexity
    elig_features = df["eligibility_criteria"].apply(parse_eligibility_criteria).apply(pd.Series)
    df = pd.concat([df, elig_features], axis=1)
    df["has_missing_locations"] = (df["site_count"] == 0).astype(int)

    X = df[ALL_PRELAUNCH_FEATURES].copy()
    y = df["is_early_attrition"].astype(int).copy()
    nct_ids = df["nct_id"].copy()

    # Strict leakage guard before returning
    assert_no_data_leakage(X.columns)
    return X, y, nct_ids


def build_model_pipelines(
    random_state: int = 42,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Create scikit-learn Pipelines and hyperparameter grids for model comparison."""
    # Preprocessing inside Pipeline guarantees imputers/scalers/encoders are fit
    # strictly inside each CV training fold (zero preprocessing leakage).
    lr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    rf_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    lr_pipeline = Pipeline(
        steps=[
            ("preprocess", lr_preprocessor),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    # scikit-learn >= 1.10 deprecated `C` in favor of `alpha = 1 / C`.
    # Detect cleanly so the pipeline stays warning-free across sklearn versions.
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in lr_params:
        lr_grid: dict[str, list[Any]] = {
            "clf__alpha": [0.1, 1.0, 10.0, 100.0],
        }
    else:
        lr_grid = {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
        }

    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", rf_preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid: dict[str, list[Any]] = {
        "clf__n_estimators": [150, 300],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_leaf": [5, 15],
    }

    return {
        "logistic_regression": (lr_pipeline, lr_grid),
        "random_forest": (rf_pipeline, rf_grid),
    }


def _extract_native_importances(
    model_name: str,
    fitted_pipeline: Pipeline,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Extract model-native feature weights (LR coefficients or RF Gini importances)."""
    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocess"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = list(preprocessor.get_feature_names_out())

    if model_name == "logistic_regression":
        coefs = clf.coef_[0]
        ranked = sorted(
            zip(feature_names, coefs),
            key=lambda pair: abs(pair[1]),
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": name,
                "coefficient": round(float(val), 4),
                "direction": "increases_risk" if val > 0 else "decreases_risk",
            }
            for name, val in ranked
        ]

    importances = clf.feature_importances_
    ranked = sorted(
        zip(feature_names, importances),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_n]
    return [
        {"feature": name, "gini_importance": round(float(val), 4)}
        for name, val in ranked
    ]


def train_and_evaluate(
    db_path: Path = DB_PATH,
    test_size: float = 0.20,
    cv_splits: int = 5,
    random_state: int = 42,
    save_outputs: bool = True,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Train and compare Logistic Regression vs. Random Forest with stratified GridSearchCV."""
    X, y, nct_ids = load_prelaunch_dataset(db_path=db_path)
    assert_no_data_leakage(X.columns)

    X_train, X_test, y_train, y_test, nct_train, nct_test = train_test_split(
        X,
        y,
        nct_ids,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    candidates = build_model_pipelines(random_state=random_state)

    model_results: dict[str, dict[str, Any]] = {}
    fitted_estimators: dict[str, Pipeline] = {}

    for model_name, (pipeline, param_grid) in candidates.items():
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_model: Pipeline = grid.best_estimator_
        fitted_estimators[model_name] = best_model

        y_prob = best_model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        test_roc_auc = float(roc_auc_score(y_test, y_prob))
        test_pr_auc = float(average_precision_score(y_test, y_prob))

        # Model-agnostic permutation importance on held-out test set
        perm = permutation_importance(
            best_model,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=10,
            random_state=random_state,
            n_jobs=-1,
        )
        perm_ranked = sorted(
            zip(X_test.columns, perm.importances_mean, perm.importances_std),
            key=lambda item: item[1],
            reverse=True,
        )

        model_results[model_name] = {
            "best_params": grid.best_params_,
            "cv_roc_auc_mean": round(float(grid.best_score_), 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
            "test_precision_at_0_5": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall_at_0_5": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1_at_0_5": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "permutation_importance_roc_auc": [
                {
                    "feature": feat,
                    "mean_drop": round(float(mean_val), 4),
                    "std": round(float(std_val), 4),
                }
                for feat, mean_val, std_val in perm_ranked
            ],
            "native_feature_importance": _extract_native_importances(model_name, best_model),
        }

    # Select champion model by holdout Test ROC-AUC
    champion_name = max(
        model_results.keys(),
        key=lambda m: model_results[m]["test_roc_auc"],
    )
    champion_model = fitted_estimators[champion_name]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_trials": int(len(X)),
            "train_trials": int(len(X_train)),
            "test_trials": int(len(X_test)),
            "positive_class_rate": round(float(y.mean()), 4),
            "prelaunch_features_used": list(X.columns),
            "forbidden_leaky_columns_excluded": sorted(FORBIDDEN_LEAKY_COLUMNS),
        },
        "cv_config": {
            "strategy": "StratifiedKFold",
            "n_splits": cv_splits,
            "scoring": "roc_auc",
        },
        "champion_model": champion_name,
        "models": model_results,
    }

    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "model_evaluation_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        # Export holdout predictions + full dataset scored risk for Phase 4 dashboard / Power BI
        pred_df = X.copy()
        pred_df.insert(0, "nct_id", nct_ids.values)
        pred_df["is_early_attrition"] = y.values
        pred_df["split"] = np.where(pred_df["nct_id"].isin(set(nct_test)), "test", "train")
        pred_df["predicted_attrition_risk"] = np.round(
            champion_model.predict_proba(X)[:, 1], 4
        )
        pred_df["risk_tier"] = pd.cut(
            pred_df["predicted_attrition_risk"],
            bins=[-0.01, 0.35, 0.55, 1.01],
            labels=["Low", "Moderate", "High"],
        )
        pred_path = output_dir / "trial_risk_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

    return summary


def print_evaluation_report(summary: dict[str, Any]) -> None:
    """Print a clean, interview-ready model comparison and feature importance report."""
    ds = summary["dataset"]
    print("\n" + "=" * 76)
    print("PHASE 3: LEAKAGE-FREE PRE-LAUNCH ATTRITION CLASSIFIER EVALUATION")
    print("=" * 76)
    print(
        f"Dataset: {ds['total_trials']:,} trials "
        f"(Train: {ds['train_trials']:,} | Holdout Test: {ds['test_trials']:,} | "
        f"Positive Rate: {ds['positive_class_rate']*100:.2f}%)"
    )
    print(f"Pre-launch features ({len(ds['prelaunch_features_used'])}): {', '.join(ds['prelaunch_features_used'])}")
    print(f"Excluded leaky cols  : {', '.join(ds['forbidden_leaky_columns_excluded'])}")

    print("\nModel Comparison (5-Fold Stratified GridSearchCV, Scoring = ROC-AUC):")
    print(
        f"  {'Model':<22} | {'CV ROC-AUC':>10} | {'Test ROC-AUC':>12} | "
        f"{'Test PR-AUC':>11} | {'Recall@0.5':>10} | {'Best Params'}"
    )
    print("  " + "-" * 96)
    for name, m in summary["models"].items():
        print(
            f"  {name:<22} | {m['cv_roc_auc_mean']:>10.4f} | {m['test_roc_auc']:>12.4f} | "
            f"{m['test_pr_auc']:>11.4f} | {m['test_recall_at_0_5']:>10.4f} | {m['best_params']}"
        )

    champ = summary["champion_model"]
    print(f"\nChampion Model (by Holdout Test ROC-AUC): {champ}")

    print(f"\nTop 8 Pre-Launch Features by Holdout Permutation Importance ({champ}):")
    for rank, item in enumerate(
        summary["models"][champ]["permutation_importance_roc_auc"][:8], start=1
    ):
        print(
            f"  {rank:>2}. {item['feature']:<24} "
            f"(ROC-AUC drop: {item['mean_drop']:+.4f} +/- {item['std']:.4f})"
        )

    print("\nTop 8 Standardized Coefficients (Logistic Regression — Direction of Risk):")
    for rank, item in enumerate(
        summary["models"]["logistic_regression"]["native_feature_importance"][:8], start=1
    ):
        print(
            f"  {rank:>2}. {item['feature']:<42} "
            f"coef={item['coefficient']:+.4f} ({item['direction']})"
        )
    print("=" * 76 + "\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Phase 3 ML training script."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate leakage-free pre-launch clinical trial attrition models."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help="Path to the 3NF SQLite database.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write JSON/CSV evaluation outputs to data/processed/.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eval_summary = train_and_evaluate(
        db_path=args.db_path,
        save_outputs=not args.no_save,
    )
    print_evaluation_report(eval_summary)

"""Shared configuration constants and paths for the Clinical Trial Attrition Analyzer."""

from pathlib import Path

# Project directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
POWERBI_DIR: Path = PROCESSED_DATA_DIR / "powerbi"
SQL_DIR: Path = PROJECT_ROOT / "sql"
DB_PATH: Path = DATA_DIR / "clinical_trials.db"
SCHEMA_PATH: Path = SQL_DIR / "schema.sql"
ANALYTICS_SQL_PATH: Path = SQL_DIR / "analytics_queries.sql"

# ClinicalTrials.gov REST API v2 configuration
API_BASE_URL: str = "https://clinicaltrials.gov/api/v2/studies"

# Note: ClinicalTrials.gov indexes conditions using MeSH terms rather than
# medical specialty names. Querying "Neurology" literally returns only ~19 trials,
# whereas the MeSH top-level category "Nervous System Diseases" returns >14,000
# Phase I-III interventional trials with final outcomes.
THERAPEUTIC_QUERIES: dict[str, str] = {
    "oncology": "Oncology",
    "neurology": "Nervous System Diseases",
}

TARGET_STATUSES: tuple[str, ...] = ("COMPLETED", "TERMINATED", "WITHDRAWN")

ADVANCED_FILTER: str = (
    "AREA[StudyType]INTERVENTIONAL AND "
    "(AREA[Phase]PHASE1 OR AREA[Phase]PHASE2 OR AREA[Phase]PHASE3)"
)

DEFAULT_STUDIES_PER_AREA: int = 1800
DEFAULT_PAGE_SIZE: int = 200
RATE_LIMIT_SECONDS: float = 0.4
REQUEST_TIMEOUT_SECONDS: int = 30

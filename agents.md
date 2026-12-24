# Project Rules & Architecture Guidelines

## Role & Collaboration Style
- I am the project architect and analyst; you are my implementation partner.
- Build **one phase at a time**. Do not jump ahead to modeling or dashboards until I confirm the current phase works and its tests pass.
- Before writing complex logic (SQL window functions, regex parsing of eligibility criteria, or ML feature pipelines), explain the design choice in plain English with a brief rationale.
- Keep code modular, readable, and interview-ready (clean functions, type hints, docstrings, no monolithic scripts).

## Environment & Tech Stack
- OS: Windows 11 (use PowerShell-compatible commands and `pathlib` for cross-platform file paths).
- Python 3.12+ inside a local `venv`.
- Core stack: `requests`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `sqlite3`, `plotly`, `streamlit`, `unittest`. (Optional: `shap` if lightweight; otherwise use permutation/tree feature importance).
- No paid APIs, no cloud databases, no heavy deep-learning dependencies.

## Data & ML Integrity Rules
- **Never silently drop bad data.** Log missing enrollment counts, missing start/completion dates, and duplicate `nct_id`s into a Data Quality (QC) audit summary.
- Cache raw API JSON responses locally under `data/raw/` so we do not repeatedly hit the ClinicalTrials.gov API.
- Use **3NF relational design** in SQLite (`trials`, `sponsors`, `conditions`, `interventions`, `locations`, `qc_audit_log`).
- **Strict Data Leakage Prevention:** Never use post-outcome fields (such as `whyStopped`, actual completion date, or actual final enrollment if it reflects early termination) as input features when predicting trial termination risk. Clearly document which features are known *at trial launch* vs. *post-hoc*.

## Testing & Documentation
- Write `unittest` unit tests for API parsing, deduplication, eligibility regex extraction, and ML pipeline leakage checks.
- Keep `README.md` updated at the end of each phase with exact PowerShell run commands and key analytical findings.
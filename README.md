# Clinical Trial Recruitment Bottleneck & Attrition Analyzer

[![Run Unit Tests (CI)](https://github.com/Pallabi5200/clinical-trial-attrition-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Pallabi5200/clinical-trial-attrition-analyzer/actions/workflows/ci.yml)
[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?logo=streamlit&logoColor=white)](https://clinical-trial-attrition-analyzer.streamlit.app/)

**Live Interactive Dashboard:** https://clinical-trial-attrition-analyzer.streamlit.app/

A portfolio-grade end-to-end data engineering, SQL analytics, and leakage-free machine learning project analyzing early trial termination and recruitment bottlenecks across **Oncology** vs. **Neurology** Phase I–III interventional clinical trials using real-world data from the **ClinicalTrials.gov REST API v2**.

---

## Project Structure

```text
clinical-trial-attrition-analyzer/
├── agents.md                # Architecture & ML integrity rules
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignores venv/, data/raw/*.json, *.db
├── README.md                # Project documentation & phase findings
├── .github/
│   └── workflows/
│       └── ci.yml           # Phase 4: GitHub Actions CI running unittest on push
├── src/
│   ├── __init__.py
│   ├── config.py            # Shared paths, API constants, MeSH query settings
│   ├── fetch_trials.py      # Phase 1: API v2 pagination & local JSON caching
│   ├── qc_audit.py          # Phase 1: Data Quality (QC) audit & whyStopped analysis
│   ├── load_db.py           # Phase 2: 3NF SQLite ETL loader & analytics SQL runner
│   ├── model_attrition.py   # Phase 3: Eligibility regex & leakage-free ML classifier
│   └── export_powerbi.py    # Phase 4: Star-schema CSV exporter for Power BI
├── data/
│   ├── raw/                 # Cached raw JSON pages (gitignored)
│   ├── processed/           # QC audit JSON, ML metrics JSON, predictions & powerbi/ CSVs
│   └── clinical_trials.db   # Phase 2: 3NF SQLite database (gitignored)
├── sql/
│   ├── schema.sql           # Phase 2: 3NF relational schema & indexes
│   └── analytics_queries.sql# Phase 2: CTE + window-function analytical SQL queries
├── tests/
│   ├── __init__.py
│   ├── test_phase1.py       # Unit tests for ingestion, caching, dedup & QC audit
│   ├── test_phase2.py       # Unit tests for 3NF schema, FK integrity & SQL analytics
│   ├── test_pipeline.py     # Unit tests for eligibility regex, leakage & ML pipeline
│   └── test_phase4.py       # Unit tests for Power BI star schema & risk estimator
└── app/
    └── dashboard.py         # Phase 4: Two-tab Streamlit + Plotly interactive app
```

---

## Phase 1: Setup, Ingestion & Data Quality Audit (Completed)

### PowerShell Run Commands (Windows 11)

```powershell
# 1. Create and activate the virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Phase 1 unit tests
python -m unittest discover -s tests -v

# 4. Fetch & cache Oncology and Neurology studies (1,800 per area, cached under data/raw/)
python -m src.fetch_trials

# (Optional) Force a fresh API pull ignoring cached pages:
# python -m src.fetch_trials --force-refresh

# 5. Run the Data Quality (QC) audit report
python -m src.qc_audit
```

### Key Phase 1 Analytical & Data Quality Findings

1. **MeSH Taxonomy Discovery (Neurology Query):**
   - Querying `query.cond="Neurology"` directly returns only **19** trials because ClinicalTrials.gov indexes conditions using MeSH disease categories rather than medical specialty names.
   - Using the MeSH top-level category `"Nervous System Diseases"` yields **14,356** eligible Phase I–III interventional trials (compared to **40,197** for `"Oncology"`).

2. **Sample & Cross-Area Overlap (Deduplication):**
   - **3,600** raw study records fetched (**1,800** Oncology, **1,800** Neurology), yielding **3,508 unique `nctId`s**.
   - **92 cross-area duplicates** (e.g., neuro-oncology / CNS tumor trials like `NCT00002751`, `NCT00002759`, `NCT00002876`) appeared in both queries and are explicitly logged rather than silently dropped.
   - **0** within-area duplicates and **0** records missing `nctId`.

3. **Early Attrition Gap (Oncology vs. Neurology):**
   - **Oncology:** `71.4%` Completed | `22.1%` Terminated | `6.4%` Withdrawn (**28.6%** combined early attrition).
   - **Neurology:** `80.7%` Completed | `14.4%` Terminated | `4.9%` Withdrawn (**19.3%** combined early attrition).
   - **Unique Combined Dataset (3,508 trials):** `76.2%` Completed (2,674) | `18.1%` Terminated (636) | `5.6%` Withdrawn (198).

4. **Field Missingness Audit (across 3,508 unique trials):**
   - `phases`: **0.00%** (0 / 3,508)
   - `eligibilityCriteria`: **0.03%** (1 / 3,508)
   - `startDateStruct.date`: **0.83%** (29 / 3,508)
   - `enrollmentInfo` (count): **2.42%** (85 / 3,508)
   - `completionDateStruct.date`: **4.62%** (162 / 3,508)
   - `locations` (site list): **6.70%** (235 / 3,508)
   - `whyStopped` (all trials): **79.08%** (expected, as completed trials have no stop reason)
   - `whyStopped` (`TERMINATED` / `WITHDRAWN` only): **11.99%** (100 / 834)

5. **Critical ML Leakage Warning (`enrollmentInfo.type`):**
   - **88.6%** (3,109 / 3,508) of trials report `ACTUAL` enrollment rather than `ESTIMATED` (`5.2%`), `UNSPECIFIED` (`3.8%`), or `MISSING` (`2.4%`).
   - Because `ACTUAL` enrollment on terminated/withdrawn trials reflects early stoppage (often `0` for withdrawn trials), raw `enrollmentInfo.count` **must not** be used directly as a pre-launch ML feature in Phase 3.

6. **Recruitment Bottleneck Signal (`whyStopped`):**
   - Of **734** stopped trials with stated reasons, **310 (42.2%)** explicitly mention recruitment, accrual, or enrollment bottlenecks.
   - Five of the top 10 raw `whyStopped` strings are case/wording variants of slow, low, or poor accrual (`Slow accrual`, `low accrual`, `Poor accrual`, `Slow Accrual`, `Low accrual`), alongside sponsor/business decisions.

---

## Phase 2: 3NF SQLite Schema, ETL Loader & Analytical SQL (Completed)

### PowerShell Run Commands (Windows 11)

```powershell
# 1. Run all Phase 1 + Phase 2 unit tests (3NF schema, FK enforcement, dedup, SQL queries)
python -m unittest discover -s tests -v

# 2. Build data/clinical_trials.db from cached JSON and execute analytical SQL queries
python -m src.load_db

# (Optional) Build database only without printing SQL tables:
# python -m src.load_db --skip-analytics
```

### 3NF Database Summary (`data/clinical_trials.db`)
- `sponsors`: **1,514** unique sponsors (separating `sponsor_class` from `trials` to eliminate transitive dependency)
- `trials`: **3,508** unique trials deduplicated by `nct_id`, with `is_early_attrition` and `is_recruitment_stopped` flags
- `conditions`: **7,244** trial-condition rows (1-to-many)
- `interventions`: **7,605** trial-intervention rows (1-to-many)
- `locations`: **49,261** clinical site rows across countries (1-to-many)
- `qc_audit_log`: **18** structured QC, deduplication, and leakage audit metrics

### Key Phase 2 SQL Analytical Findings (CTEs + `DENSE_RANK()` + `SUM() OVER`)
1. **Academic (`OTHER`) vs. Pharma (`INDUSTRY`) Recruitment Gap:**
   - Academic/hospital sponsors (`OTHER`, 47.7% of portfolio) suffer **27.30%** early attrition, and **50.77%** of their stopped trials cite recruitment/accrual bottlenecks—largely because top academic centers average only **1.0–2.7 sites** per trial.
   - Industry sponsors (`INDUSTRY`, 43.4% of portfolio) have lower attrition (**21.42%**) and only **19.63%** of their stops cite recruitment, backed by large multi-center footprints (**21–54 sites** on average among top pharma sponsors).
2. **Multi-Center Footprint Strongly Reduces Attrition & Recruitment Failure:**
   - `0 sites (Missing)`: **40.00%** attrition (frequently withdrawn before site activation).
   - `1 site (Single-Center)`: **23.55%** attrition (**43.85%** of stops cite recruitment).
   - `21+ sites (Large Global/Multi-Center, avg 6.91 countries)`: **18.69%** attrition (**24.00%** of stops cite recruitment—nearly half the single-center rate).
3. **Phase II / Transition "Valley of Death":**
   - In Oncology, `PHASE1/PHASE2` (**33.99%**), `PHASE2/PHASE3` (**31.25%**), and `PHASE2` (**29.84%**) rank highest in early attrition.
   - In `neurology+oncology` (CNS/brain tumor overlap), **85.71%** of stopped `PHASE2` trials cite recruitment bottlenecks.

---

## Phase 3: Eligibility Regex Parsing & Leakage-Free ML Classifier (Completed)

### PowerShell Run Commands (Windows 11)

```powershell
# 1. Run all unit tests (Phase 1 + Phase 2 + Phase 3 regex, leakage & ML pipeline)
python -m unittest discover -s tests -v

# 2. Train & compare Logistic Regression vs. Random Forest (5-fold stratified GridSearchCV)
python -m src.model_attrition
```

### Strict Data Leakage Prevention
- **Allowed Pre-Launch Features (16):** `primary_phase`, `sponsor_class`, `therapeutic_area`, `eligibility_sex`, `site_count`, `country_count`, `has_missing_locations`, `intervention_count`, `condition_count`, `healthy_volunteers`, plus regex-parsed eligibility complexity (`inclusion_count`, `exclusion_count`, `total_criteria_count`, `exclusion_ratio`, `eligibility_char_len`, `has_biomarker_req`).
- **Explicitly Blocked Post-Hoc Columns:** `why_stopped`, `is_recruitment_stopped`, `completion_date`, `overall_status`, `enrollment_count`, `enrollment_type` (verified at runtime by `assert_no_data_leakage()` and unit-tested in `tests/test_pipeline.py`).
- All imputers, scalers, and one-hot encoders run inside `scikit-learn` `Pipeline` objects so preprocessing is fit strictly inside each CV training fold.

### Key Phase 3 ML Findings (3,508 Trials | 80/20 Stratified Split | Positive Rate: 23.77%)
| Model | 5-Fold CV ROC-AUC | Holdout Test ROC-AUC | Holdout Test PR-AUC | Recall @ 0.5 |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (`class_weight='balanced'`) | `0.6191` | `0.6183` | `0.3866` | `55.7%` |
| **Random Forest (Champion)** (`class_weight='balanced'`) | **`0.6321`** | **`0.6540`** | **`0.4012`** | `49.7%` |

- **Strong Lift Over Baseline Without Leakage:** Random Forest achieves **0.6540 ROC-AUC** and **0.4012 PR-AUC** (`+69%` lift over the `0.2377` random-baseline PR-AUC) using *only* Day-1 trial design features—realistic for clinical trials where post-launch drug efficacy and safety are unknown at launch.
- **Top Pre-Launch Risk Drivers (Holdout Permutation Importance + LR Direction):**
  1. **Sponsor Class (`sponsor_class`):** Academic (`OTHER`) trials carry significantly higher attrition risk (`coef = +0.1731`), while `NIH`-backed trials carry lower risk (`coef = -0.0913`).
  2. **Eligibility Complexity (`eligibility_char_len`, `inclusion_count`, `exclusion_count`, `exclusion_ratio`):** Longer, more restrictive eligibility protocols directly increase early attrition risk (`coef = +0.1076`).
  3. **Therapeutic Area (`therapeutic_area`):** Oncology increases risk (`coef = +0.1041`) relative to Neurology (`coef = -0.1460`).
  4. **Operational Footprint (`country_count`, `site_count`, `has_missing_locations`):** Larger multi-center footprints reduce risk (`coef = -0.1601`), while missing/unactivated site listings strongly increase risk (`coef = +0.2053`).
- **Artifacts Exported for Phase 4 (Streamlit & Power BI):** `data/processed/model_evaluation_summary.json` and `data/processed/trial_risk_predictions.csv`.

---

## Phase 4: Interactive Streamlit Dashboard, Power BI Star-Schema Exports & GitHub Actions CI (Completed)

### PowerShell Run Commands (Windows 11)

```powershell
# 1. Export clean star-schema CSVs to data/processed/powerbi/
python -m src.export_powerbi

# 2. Run the full 14-test unittest suite (Phases 1–4)
python -m unittest discover -s tests -v

# 3. Launch the interactive two-tab Streamlit + Plotly dashboard
streamlit run app/dashboard.py
```

### Phase 4 Deliverables
1. **Two-Tab Interactive Dashboard (`app/dashboard.py`):**
   - **Tab 1 — Recruitment Bottlenecks & Operational Trends:** Dynamic sidebar filters (Therapeutic Area, Sponsor Class, Trial Phase), executive KPI cards, and 4 interactive Plotly charts (Attrition by Phase & Area, Multi-Center Site Footprint vs. Recruitment-Stop Share, Sponsor Class Attrition, and Protocol Eligibility Complexity).
   - **Tab 2 — Interactive Trial Termination Risk Estimator:** Users configure a pre-launch trial (therapeutic area, phase, sponsor class, planned site/country counts, inclusion/exclusion criteria counts, biomarker screening, healthy volunteers) and receive a live predicted attrition probability gauge, risk tier (`Low`/`Moderate`/`High`), plain-English operational risk drivers, and Phase 3 global permutation importance + model benchmark table.
2. **Power BI Star-Schema Exports (`data/processed/powerbi/`):**
   - `fact_trials.csv` (**3,508 rows**, PK: `nct_id`, FKs: `sponsor_id`, `phase_id`, `area_id`)
   - `dim_sponsor.csv` (**1,514 rows**, PK: `sponsor_id`)
   - `dim_phase.csv` (**5 rows**, PK: `phase_id`, includes `phase_sort_order`)
   - `dim_therapeutic_area.csv` (**3 rows**, PK: `area_id`)
   - `dim_location_country.csv` (**7,153 rows**, FK: `nct_id`, ready for Power BI geographic maps)
   - `dim_model_metrics.csv` (**2 rows**, Logistic Regression vs. Random Forest KPIs)
3. **Automated CI (`.github/workflows/ci.yml`):**
   - Runs `python -m unittest discover -s tests -v` automatically on every `push` and `pull_request` to `main` on Python 3.12 (`ubuntu-latest`).

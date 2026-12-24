# Clinical Trial Recruitment Bottleneck & Attrition Analyzer

A portfolio-grade end-to-end data engineering, SQL analytics, and leakage-free machine learning project analyzing early trial termination and recruitment bottlenecks across **Oncology** vs. **Neurology** Phase I–III interventional clinical trials using real-world data from the **ClinicalTrials.gov REST API v2**.

---

## Project Structure

```text
clinical-trial-attrition-analyzer/
├── agents.md                # Architecture & ML integrity rules
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignores venv/, data/raw/*.json, *.db
├── README.md                # Project documentation & phase findings
├── src/
│   ├── __init__.py
│   ├── config.py            # Shared paths, API constants, MeSH query settings
│   ├── fetch_trials.py      # Phase 1: API v2 pagination & local JSON caching
│   └── qc_audit.py          # Phase 1: Data Quality (QC) audit & whyStopped analysis
├── data/
│   ├── raw/                 # Cached raw JSON pages (gitignored)
│   └── processed/           # Structured QC audit JSON & clean analytical exports
├── sql/                     # Phase 2: 3NF SQLite schema & analytical SQL queries
├── tests/
│   ├── __init__.py
│   └── test_phase1.py       # Unit tests for ingestion, caching, dedup & QC audit
└── app/                     # Phase 4: Streamlit + Plotly dashboard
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

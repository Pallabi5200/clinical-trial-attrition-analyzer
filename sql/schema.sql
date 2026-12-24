-- =============================================================================
-- 3NF Relational Schema for Clinical Trial Recruitment Bottleneck & Attrition
-- Database: SQLite 3 (data/clinical_trials.db)
-- =============================================================================
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS locations;
DROP TABLE IF EXISTS interventions;
DROP TABLE IF EXISTS conditions;
DROP TABLE IF EXISTS trials;
DROP TABLE IF EXISTS sponsors;
DROP TABLE IF EXISTS qc_audit_log;

-- 1. Sponsors (Lookup / Parent Table)
-- Separates sponsor_class from trials so sponsor_class depends solely on
-- sponsor_id (eliminating transitive dependency for strict 3NF).
CREATE TABLE sponsors (
    sponsor_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    sponsor_name  TEXT NOT NULL UNIQUE,
    sponsor_class TEXT NOT NULL DEFAULT 'UNKNOWN'
);

-- 2. Trials (Core Entity Table — 1 row per unique nct_id)
CREATE TABLE trials (
    nct_id                 TEXT PRIMARY KEY,
    brief_title            TEXT,
    therapeutic_area       TEXT NOT NULL,  -- 'oncology', 'neurology', 'neurology+oncology'
    study_type             TEXT,
    overall_status         TEXT NOT NULL,  -- 'COMPLETED', 'TERMINATED', 'WITHDRAWN'
    is_early_attrition     INTEGER NOT NULL CHECK (is_early_attrition IN (0, 1)),
    phase_raw              TEXT,           -- e.g. 'PHASE1|PHASE2'
    primary_phase          TEXT NOT NULL,  -- 'PHASE1', 'PHASE1/PHASE2', 'PHASE2', 'PHASE2/PHASE3', 'PHASE3'
    sponsor_id             INTEGER NOT NULL,
    enrollment_count       INTEGER,        -- NOTE: Post-hoc when enrollment_type='ACTUAL' (do not leak into ML!)
    enrollment_type        TEXT,           -- 'ACTUAL', 'ESTIMATED', 'UNSPECIFIED', 'MISSING'
    start_date             TEXT,
    completion_date        TEXT,           -- NOTE: Post-hoc outcome field (exclude from pre-launch ML)
    study_first_submit_date TEXT,
    eligibility_criteria   TEXT,
    eligibility_sex        TEXT,
    minimum_age            TEXT,
    healthy_volunteers     INTEGER CHECK (healthy_volunteers IN (0, 1) OR healthy_volunteers IS NULL),
    why_stopped            TEXT,           -- NOTE: Post-hoc outcome field (exclude from pre-launch ML)
    is_recruitment_stopped INTEGER NOT NULL DEFAULT 0 CHECK (is_recruitment_stopped IN (0, 1)),
    FOREIGN KEY (sponsor_id) REFERENCES sponsors(sponsor_id)
);

-- 3. Conditions (1-to-Many child table of trials — satisfies 1NF & 3NF)
CREATE TABLE conditions (
    condition_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id         TEXT NOT NULL,
    condition_name TEXT NOT NULL,
    UNIQUE (nct_id, condition_name),
    FOREIGN KEY (nct_id) REFERENCES trials(nct_id) ON DELETE CASCADE
);

-- 4. Interventions (1-to-Many child table of trials)
CREATE TABLE interventions (
    intervention_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id            TEXT NOT NULL,
    intervention_type TEXT NOT NULL DEFAULT 'UNKNOWN',
    intervention_name TEXT NOT NULL,
    UNIQUE (nct_id, intervention_type, intervention_name),
    FOREIGN KEY (nct_id) REFERENCES trials(nct_id) ON DELETE CASCADE
);

-- 5. Locations (1-to-Many child table of trials — clinical sites & countries)
CREATE TABLE locations (
    location_id INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id      TEXT NOT NULL,
    facility    TEXT,
    city        TEXT,
    state       TEXT,
    country     TEXT,
    FOREIGN KEY (nct_id) REFERENCES trials(nct_id) ON DELETE CASCADE
);

-- 6. QC Audit Log (Data Quality & Lineage Tracking — never silently drop bad data)
CREATE TABLE qc_audit_log (
    audit_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp_utc TEXT NOT NULL,
    check_category    TEXT NOT NULL,
    metric_name       TEXT NOT NULL,
    metric_value      TEXT NOT NULL,
    notes             TEXT
);

-- Indexes for fast joins and analytical aggregations
CREATE INDEX idx_trials_sponsor_id       ON trials(sponsor_id);
CREATE INDEX idx_trials_status           ON trials(overall_status);
CREATE INDEX idx_trials_therapeutic_area ON trials(therapeutic_area);
CREATE INDEX idx_trials_primary_phase    ON trials(primary_phase);
CREATE INDEX idx_conditions_nct_id       ON conditions(nct_id);
CREATE INDEX idx_interventions_nct_id    ON interventions(nct_id);
CREATE INDEX idx_locations_nct_id        ON locations(nct_id);
CREATE INDEX idx_locations_country       ON locations(country);

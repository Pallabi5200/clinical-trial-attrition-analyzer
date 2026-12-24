-- =============================================================================
-- Analytical SQL Queries (CTEs + Window Functions: DENSE_RANK(), SUM() OVER)
-- Database: data/clinical_trials.db
-- =============================================================================

-- QUERY: 1. Attrition Rates by Therapeutic Area and Phase (with Window Share & Rank)
WITH phase_stats AS (
    SELECT
        therapeutic_area,
        primary_phase,
        COUNT(*) AS total_trials,
        SUM(is_early_attrition) AS stopped_trials,
        SUM(is_recruitment_stopped) AS recruitment_stopped_trials,
        ROUND(100.0 * SUM(is_early_attrition) / COUNT(*), 2) AS attrition_rate_pct,
        ROUND(
            100.0 * SUM(is_recruitment_stopped) / NULLIF(SUM(is_early_attrition), 0),
            2
        ) AS pct_stops_citing_recruitment
    FROM trials
    GROUP BY therapeutic_area, primary_phase
)
SELECT
    therapeutic_area,
    primary_phase,
    total_trials,
    ROUND(
        100.0 * total_trials / SUM(total_trials) OVER (PARTITION BY therapeutic_area),
        2
    ) AS area_trial_share_pct,
    stopped_trials,
    attrition_rate_pct,
    recruitment_stopped_trials,
    pct_stops_citing_recruitment,
    DENSE_RANK() OVER (
        PARTITION BY therapeutic_area
        ORDER BY attrition_rate_pct DESC
    ) AS area_attrition_rank
FROM phase_stats
ORDER BY therapeutic_area, area_attrition_rank, total_trials DESC;

-- QUERY: 2. Attrition Rates by Sponsor Class (with Portfolio Share & Rank)
WITH sponsor_class_stats AS (
    SELECT
        s.sponsor_class,
        COUNT(t.nct_id) AS total_trials,
        SUM(t.is_early_attrition) AS stopped_trials,
        SUM(t.is_recruitment_stopped) AS recruitment_stopped_trials,
        ROUND(100.0 * SUM(t.is_early_attrition) / COUNT(t.nct_id), 2) AS attrition_rate_pct,
        ROUND(
            100.0 * SUM(t.is_recruitment_stopped) / NULLIF(SUM(t.is_early_attrition), 0),
            2
        ) AS pct_stops_citing_recruitment
    FROM trials t
    INNER JOIN sponsors s ON t.sponsor_id = s.sponsor_id
    GROUP BY s.sponsor_class
)
SELECT
    sponsor_class,
    total_trials,
    ROUND(100.0 * total_trials / SUM(total_trials) OVER (), 2) AS portfolio_share_pct,
    stopped_trials,
    attrition_rate_pct,
    recruitment_stopped_trials,
    pct_stops_citing_recruitment,
    DENSE_RANK() OVER (ORDER BY attrition_rate_pct DESC) AS attrition_rank
FROM sponsor_class_stats
ORDER BY attrition_rank, total_trials DESC;

-- QUERY: 3. Attrition Rates by Clinical Site Count Buckets (Multi-Center Footprint)
WITH trial_site_counts AS (
    SELECT
        t.nct_id,
        t.is_early_attrition,
        t.is_recruitment_stopped,
        COUNT(l.location_id) AS site_count,
        COUNT(DISTINCT l.country) AS country_count
    FROM trials t
    LEFT JOIN locations l ON t.nct_id = l.nct_id
    GROUP BY t.nct_id, t.is_early_attrition, t.is_recruitment_stopped
),
bucketed_trials AS (
    SELECT
        CASE
            WHEN site_count = 0 THEN '0 sites (Missing)'
            WHEN site_count = 1 THEN '1 site (Single-Center)'
            WHEN site_count BETWEEN 2 AND 5 THEN '2-5 sites (Small Multi-Center)'
            WHEN site_count BETWEEN 6 AND 20 THEN '6-20 sites (Mid Multi-Center)'
            ELSE '21+ sites (Large Global/Multi-Center)'
        END AS site_bucket,
        CASE
            WHEN site_count = 0 THEN 0
            WHEN site_count = 1 THEN 1
            WHEN site_count BETWEEN 2 AND 5 THEN 2
            WHEN site_count BETWEEN 6 AND 20 THEN 3
            ELSE 4
        END AS bucket_order,
        is_early_attrition,
        is_recruitment_stopped,
        country_count
    FROM trial_site_counts
),
bucket_summary AS (
    SELECT
        site_bucket,
        bucket_order,
        COUNT(*) AS total_trials,
        SUM(is_early_attrition) AS stopped_trials,
        SUM(is_recruitment_stopped) AS recruitment_stopped_trials,
        ROUND(AVG(country_count), 2) AS avg_countries,
        ROUND(100.0 * SUM(is_early_attrition) / COUNT(*), 2) AS attrition_rate_pct,
        ROUND(
            100.0 * SUM(is_recruitment_stopped) / NULLIF(SUM(is_early_attrition), 0),
            2
        ) AS pct_stops_citing_recruitment
    FROM bucketed_trials
    GROUP BY site_bucket, bucket_order
)
SELECT
    site_bucket,
    total_trials,
    ROUND(100.0 * total_trials / SUM(total_trials) OVER (), 2) AS portfolio_share_pct,
    avg_countries,
    stopped_trials,
    attrition_rate_pct,
    recruitment_stopped_trials,
    pct_stops_citing_recruitment,
    DENSE_RANK() OVER (ORDER BY attrition_rate_pct DESC) AS attrition_rank
FROM bucket_summary
ORDER BY bucket_order;

-- QUERY: 4. Top 15 High-Volume Sponsors (>= 15 Trials) Ranked by Early Attrition Rate
WITH trial_sites AS (
    SELECT
        nct_id,
        COUNT(location_id) AS site_count
    FROM locations
    GROUP BY nct_id
),
sponsor_metrics AS (
    SELECT
        s.sponsor_name,
        s.sponsor_class,
        COUNT(t.nct_id) AS total_trials,
        SUM(t.is_early_attrition) AS stopped_trials,
        SUM(t.is_recruitment_stopped) AS recruitment_stopped_trials,
        ROUND(100.0 * SUM(t.is_early_attrition) / COUNT(t.nct_id), 2) AS attrition_rate_pct,
        ROUND(AVG(COALESCE(ts.site_count, 0)), 1) AS avg_sites
    FROM trials t
    INNER JOIN sponsors s ON t.sponsor_id = s.sponsor_id
    LEFT JOIN trial_sites ts ON t.nct_id = ts.nct_id
    GROUP BY s.sponsor_id, s.sponsor_name, s.sponsor_class
    HAVING COUNT(t.nct_id) >= 15
),
ranked_sponsors AS (
    SELECT
        sponsor_name,
        sponsor_class,
        total_trials,
        ROUND(100.0 * total_trials / SUM(total_trials) OVER (), 2) AS share_of_top_sponsors_pct,
        stopped_trials,
        attrition_rate_pct,
        recruitment_stopped_trials,
        avg_sites,
        DENSE_RANK() OVER (ORDER BY attrition_rate_pct DESC) AS attrition_rank
    FROM sponsor_metrics
)
SELECT *
FROM ranked_sponsors
ORDER BY attrition_rank, total_trials DESC
LIMIT 15;

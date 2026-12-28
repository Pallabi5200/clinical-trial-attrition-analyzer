"""Two-tab Streamlit + Plotly dashboard for Clinical Trial Attrition Analysis.

Tab 1: Recruitment Bottlenecks & Operational Trends (Oncology vs. Neurology)
Tab 2: Interactive Trial Termination Risk Estimator (Leakage-Free Pre-Launch Model)

Run locally from PowerShell:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Ensure project root is importable when launched via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import POWERBI_DIR, PROCESSED_DATA_DIR
from src.model_attrition import (
    ALL_PRELAUNCH_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    assert_no_data_leakage,
)

SITE_BUCKET_ORDER: list[str] = [
    "0 sites (Missing)",
    "1 site (Single-Center)",
    "2-5 sites (Small Multi-Center)",
    "6-20 sites (Mid Multi-Center)",
    "21+ sites (Large Global/Multi-Center)",
]


def load_dashboard_data(
    powerbi_dir: Path = POWERBI_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load star-schema CSVs and ML evaluation summary for the dashboard."""
    fact = pd.read_csv(powerbi_dir / "fact_trials.csv")
    dim_sponsor = pd.read_csv(powerbi_dir / "dim_sponsor.csv")
    dim_phase = pd.read_csv(powerbi_dir / "dim_phase.csv")
    dim_area = pd.read_csv(powerbi_dir / "dim_therapeutic_area.csv")

    merged = (
        fact.merge(dim_sponsor, on="sponsor_id", how="left")
        .merge(dim_phase, on="phase_id", how="left")
        .merge(dim_area, on="area_id", how="left")
    )

    summary_path = processed_dir / "model_evaluation_summary.json"
    eval_summary: dict[str, Any] = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as fh:
            eval_summary = json.load(fh)

    return merged, eval_summary


def fit_estimator_pipeline(
    predictions_csv: Path = PROCESSED_DATA_DIR / "trial_risk_predictions.csv",
    random_state: int = 42,
) -> Pipeline:
    """Fit the leakage-free champion Random Forest pipeline for interactive scoring."""
    df = pd.read_csv(predictions_csv)
    X = df[ALL_PRELAUNCH_FEATURES].copy()
    y = df["is_early_attrition"].astype(int).copy()
    assert_no_data_leakage(X.columns)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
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
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=10,
                    min_samples_leaf=15,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def predict_single_trial_risk(
    model: Pipeline,
    *,
    therapeutic_area: str,
    primary_phase: str,
    sponsor_class: str,
    site_count: int,
    country_count: int,
    inclusion_count: int,
    exclusion_count: int,
    eligibility_char_len: int | None = None,
    has_biomarker_req: int = 0,
    healthy_volunteers: int = 0,
    intervention_count: int = 2,
    condition_count: int = 1,
    eligibility_sex: str = "ALL",
) -> dict[str, Any]:
    """Score a user-configured pre-launch trial and explain key risk drivers."""
    total_criteria = max(int(inclusion_count) + int(exclusion_count), 0)
    exclusion_ratio = round(exclusion_count / total_criteria, 4) if total_criteria > 0 else 0.0
    estimated_char_len = (
        int(eligibility_char_len)
        if eligibility_char_len is not None
        else max(total_criteria * 115, 200)
    )
    has_missing_locations = 1 if site_count <= 0 else 0

    input_row = pd.DataFrame(
        [
            {
                "primary_phase": primary_phase,
                "sponsor_class": sponsor_class,
                "therapeutic_area": therapeutic_area,
                "eligibility_sex": eligibility_sex,
                "site_count": int(site_count),
                "country_count": int(country_count),
                "has_missing_locations": has_missing_locations,
                "intervention_count": int(intervention_count),
                "condition_count": int(condition_count),
                "healthy_volunteers": int(healthy_volunteers),
                "inclusion_count": int(inclusion_count),
                "exclusion_count": int(exclusion_count),
                "total_criteria_count": total_criteria,
                "exclusion_ratio": exclusion_ratio,
                "eligibility_char_len": estimated_char_len,
                "has_biomarker_req": int(has_biomarker_req),
            }
        ]
    )
    assert_no_data_leakage(input_row.columns)

    prob = float(model.predict_proba(input_row)[0, 1])
    if prob < 0.35:
        tier = "Low"
    elif prob < 0.55:
        tier = "Moderate"
    else:
        tier = "High"

    # Plain-English operational risk driver callouts grounded in Phase 2 & 3 findings
    drivers: list[str] = []
    if site_count == 0:
        drivers.append(
            "**Missing/Unactivated Sites (0 sites):** Historically carries a **40.0%** early attrition rate."
        )
    elif site_count == 1:
        drivers.append(
            "**Single-Center Footprint (1 site):** Single-center trials show **43.9%** of stops citing recruitment bottlenecks."
        )
    elif site_count >= 21:
        drivers.append(
            "**Large Multi-Center Footprint (21+ sites):** Broad site network historically cuts attrition to **18.7%**."
        )

    if sponsor_class == "OTHER":
        drivers.append(
            "**Academic / Hospital Sponsor (`OTHER`):** Highest historical attrition (**27.3%**) with **50.8%** of stops citing accrual."
        )
    elif sponsor_class == "INDUSTRY":
        drivers.append(
            "**Industry Sponsor (`INDUSTRY`):** Lower historical attrition (**21.4%**) and fewer recruitment-driven stops (**19.6%**)."
        )
    elif sponsor_class == "NIH":
        drivers.append(
            "**NIH-Backed Sponsor (`NIH`):** Lower historical attrition (**18.0%**) relative to portfolio average."
        )

    if therapeutic_area == "oncology":
        drivers.append(
            "**Oncology Indication:** Higher baseline early attrition (**28.6%**) than Neurology (**19.3%**)."
        )
    elif therapeutic_area == "neurology":
        drivers.append(
            "**Neurology Indication:** Lower baseline early attrition (**19.3%**) than Oncology (**28.6%**)."
        )

    if total_criteria >= 20 or estimated_char_len >= 2500:
        drivers.append(
            f"**High Eligibility Complexity ({total_criteria} criteria, ~{estimated_char_len:,} chars):** Longer protocols significantly increase screening friction."
        )
    if exclusion_ratio >= 0.60 and exclusion_count >= 8:
        drivers.append(
            f"**Restrictive Exclusion Ratio ({exclusion_ratio*100:.0f}%):** Heavy exclusion filtering narrows the eligible patient pool."
        )
    if has_biomarker_req:
        drivers.append(
            "**Biomarker / Genetic Screening Required:** Molecularly defined patient cohorts increase pre-screening time."
        )
    if healthy_volunteers:
        drivers.append(
            "**Healthy Volunteers Allowed:** Broad recruitment pool significantly reduces early termination risk."
        )

    if not drivers:
        drivers.append(
            "**Balanced Trial Design:** No extreme single-center or protocol-complexity bottlenecks detected."
        )

    return {
        "probability": round(prob, 4),
        "risk_tier": tier,
        "drivers": drivers,
        "input_features": input_row.iloc[0].to_dict(),
    }


@st.cache_data
def _cached_load_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    return load_dashboard_data()


@st.cache_resource
def _cached_model() -> Pipeline:
    return fit_estimator_pipeline()


def render_dashboard() -> None:
    """Render the full two-tab Streamlit + Plotly dashboard."""
    st.set_page_config(
        page_title="Clinical Trial Attrition & Recruitment Bottleneck Analyzer",
        layout="wide",
    )

    st.title("Clinical Trial Recruitment Bottleneck & Attrition Analyzer")
    st.caption(
        "Oncology vs. Neurology Phase I–III Interventional Trials (ClinicalTrials.gov API v2 | 3NF SQLite | Leakage-Free ML)"
    )

    df, eval_summary = _cached_load_data()
    model = _cached_model()

    # Sidebar global filters for Tab 1
    st.sidebar.header("Tab 1 Portfolio Filters")
    area_options = sorted(df["area_display_name"].dropna().unique().tolist())
    selected_areas = st.sidebar.multiselect(
        "Therapeutic Area", options=area_options, default=area_options
    )
    sponsor_options = sorted(df["sponsor_class"].dropna().unique().tolist())
    selected_sponsors = st.sidebar.multiselect(
        "Sponsor Class", options=sponsor_options, default=sponsor_options
    )
    phase_options = (
        df[["primary_phase", "phase_sort_order"]]
        .drop_duplicates()
        .sort_values("phase_sort_order")["primary_phase"]
        .tolist()
    )
    selected_phases = st.sidebar.multiselect(
        "Trial Phase", options=phase_options, default=phase_options
    )

    filtered = df[
        df["area_display_name"].isin(selected_areas)
        & df["sponsor_class"].isin(selected_sponsors)
        & df["primary_phase"].isin(selected_phases)
    ].copy()

    tab1, tab2 = st.tabs(
        [
            "Tab 1: Recruitment Bottlenecks & Operational Trends",
            "Tab 2: Interactive Trial Termination Risk Estimator",
        ]
    )

    # =========================================================================
    # TAB 1: RECRUITMENT BOTTLENECKS & OPERATIONAL TRENDS
    # =========================================================================
    with tab1:
        if filtered.empty:
            st.warning("No trials match the current sidebar filters. Please broaden your selection.")
        else:
            total_trials = len(filtered)
            stopped_trials = int(filtered["is_early_attrition"].sum())
            attrition_rate = (stopped_trials / total_trials) * 100
            rec_stopped = int(filtered["is_recruitment_stopped"].sum())
            rec_share = (rec_stopped / stopped_trials * 100) if stopped_trials else 0.0
            median_sites = float(filtered["site_count"].median())

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Unique Trials Analyzed", f"{total_trials:,}")
            kpi2.metric("Early Attrition Rate", f"{attrition_rate:.1f}%", f"{stopped_trials:,} stopped")
            kpi3.metric("Stops Citing Recruitment", f"{rec_share:.1f}%", f"{rec_stopped:,} trials")
            kpi4.metric("Median Clinical Sites", f"{median_sites:.0f}")

            st.divider()

            # Row 1: Attrition by Phase & Area + Site Count Buckets
            col_left, col_right = st.columns(2)

            with col_left:
                phase_agg = (
                    filtered.groupby(
                        ["area_display_name", "primary_phase", "phase_sort_order"], as_index=False
                    )
                    .agg(
                        total_trials=("nct_id", "count"),
                        stopped_trials=("is_early_attrition", "sum"),
                    )
                    .sort_values("phase_sort_order")
                )
                phase_agg["attrition_rate_pct"] = (
                    phase_agg["stopped_trials"] / phase_agg["total_trials"] * 100
                ).round(2)

                fig_phase = px.bar(
                    phase_agg,
                    x="primary_phase",
                    y="attrition_rate_pct",
                    color="area_display_name",
                    barmode="group",
                    hover_data=["total_trials", "stopped_trials"],
                    title="Early Attrition Rate (%) by Trial Phase & Therapeutic Area",
                    labels={
                        "primary_phase": "Trial Phase",
                        "attrition_rate_pct": "Early Attrition Rate (%)",
                        "area_display_name": "Therapeutic Area",
                    },
                )
                st.plotly_chart(fig_phase, use_container_width=True)

            with col_right:
                site_agg = (
                    filtered.groupby("site_bucket", as_index=False)
                    .agg(
                        total_trials=("nct_id", "count"),
                        stopped_trials=("is_early_attrition", "sum"),
                        rec_stopped=("is_recruitment_stopped", "sum"),
                    )
                )
                site_agg["attrition_rate_pct"] = (
                    site_agg["stopped_trials"] / site_agg["total_trials"] * 100
                ).round(2)
                site_agg["rec_stop_share_pct"] = (
                    site_agg["rec_stopped"] / site_agg["stopped_trials"].replace(0, pd.NA) * 100
                ).fillna(0.0).round(2)
                site_agg["site_bucket"] = pd.Categorical(
                    site_agg["site_bucket"], categories=SITE_BUCKET_ORDER, ordered=True
                )
                site_agg = site_agg.sort_values("site_bucket")

                fig_sites = go.Figure()
                fig_sites.add_trace(
                    go.Bar(
                        x=site_agg["site_bucket"],
                        y=site_agg["attrition_rate_pct"],
                        name="Early Attrition Rate (%)",
                        marker_color="#EF553B",
                    )
                )
                fig_sites.add_trace(
                    go.Scatter(
                        x=site_agg["site_bucket"],
                        y=site_agg["rec_stop_share_pct"],
                        name="% of Stops Citing Recruitment",
                        mode="lines+markers",
                        marker_color="#636EFA",
                    )
                )
                fig_sites.update_layout(
                    title="Multi-Center Footprint: Attrition vs. Recruitment-Stop Share",
                    xaxis_title="Clinical Site Count Bucket",
                    yaxis_title="Percentage (%)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_sites, use_container_width=True)

            # Row 2: Sponsor Class + Eligibility Complexity
            col_l2, col_r2 = st.columns(2)

            with col_l2:
                sponsor_agg = (
                    filtered.groupby("sponsor_class", as_index=False)
                    .agg(
                        total_trials=("nct_id", "count"),
                        stopped_trials=("is_early_attrition", "sum"),
                        rec_stopped=("is_recruitment_stopped", "sum"),
                        avg_sites=("site_count", "mean"),
                    )
                )
                sponsor_agg = sponsor_agg[sponsor_agg["total_trials"] >= 10].copy()
                sponsor_agg["attrition_rate_pct"] = (
                    sponsor_agg["stopped_trials"] / sponsor_agg["total_trials"] * 100
                ).round(2)
                sponsor_agg["rec_stop_share_pct"] = (
                    sponsor_agg["rec_stopped"] / sponsor_agg["stopped_trials"].replace(0, pd.NA) * 100
                ).fillna(0.0).round(2)
                sponsor_agg["avg_sites"] = sponsor_agg["avg_sites"].round(1)
                sponsor_agg = sponsor_agg.sort_values("attrition_rate_pct", ascending=True)

                fig_sponsor = px.bar(
                    sponsor_agg,
                    x="attrition_rate_pct",
                    y="sponsor_class",
                    orientation="h",
                    color="rec_stop_share_pct",
                    color_continuous_scale="Reds",
                    hover_data=["total_trials", "avg_sites", "rec_stop_share_pct"],
                    title="Sponsor Class Attrition (%) Colored by Recruitment-Stop Share",
                    labels={
                        "attrition_rate_pct": "Early Attrition Rate (%)",
                        "sponsor_class": "Sponsor Class (>= 10 trials)",
                        "rec_stop_share_pct": "% Recruitment Stops",
                    },
                )
                st.plotly_chart(fig_sponsor, use_container_width=True)

            with col_r2:
                elig_plot_df = filtered.copy()
                elig_plot_df["Outcome"] = elig_plot_df["is_early_attrition"].map(
                    {0: "Completed", 1: "Terminated / Withdrawn"}
                )
                fig_elig = px.box(
                    elig_plot_df,
                    x="Outcome",
                    y="total_criteria_count",
                    color="area_display_name",
                    points=False,
                    title="Protocol Eligibility Complexity (Total Criteria Count) by Outcome",
                    labels={
                        "total_criteria_count": "Total Inclusion + Exclusion Criteria",
                        "area_display_name": "Therapeutic Area",
                    },
                )
                st.plotly_chart(fig_elig, use_container_width=True)

    # =========================================================================
    # TAB 2: INTERACTIVE TRIAL TERMINATION RISK ESTIMATOR
    # =========================================================================
    with tab2:
        st.subheader("Pre-Launch Trial Termination Risk Estimator (Zero Data Leakage)")
        st.info(
            "This estimator uses **only Day-1 pre-launch protocol design features** "
            "(strictly excluding post-hoc `why_stopped`, `completion_date`, and `ACTUAL` enrollment)."
        )

        input_col, output_col = st.columns([1, 1.2])

        with input_col:
            in_area = st.selectbox(
                "Therapeutic Area",
                options=["oncology", "neurology", "neurology+oncology"],
                format_func=lambda x: {
                    "oncology": "Oncology",
                    "neurology": "Neurology (Nervous System)",
                    "neurology+oncology": "Neuro-Oncology (Overlap)",
                }[x],
            )
            in_phase = st.selectbox(
                "Trial Phase",
                options=["PHASE1", "PHASE1/PHASE2", "PHASE2", "PHASE2/PHASE3", "PHASE3"],
                index=2,
            )
            in_sponsor = st.selectbox(
                "Sponsor Class",
                options=["INDUSTRY", "OTHER", "NIH", "NETWORK", "FED", "OTHER_GOV"],
                index=1,
            )
            in_sites = st.slider("Planned Clinical Sites", min_value=0, max_value=100, value=3)
            in_countries = st.slider("Planned Countries", min_value=0, max_value=25, value=1)
            in_incl = st.slider("Inclusion Criteria Count", min_value=1, max_value=30, value=8)
            in_excl = st.slider("Exclusion Criteria Count", min_value=0, max_value=40, value=12)
            in_biomarker = st.checkbox("Requires Biomarker / Genetic Screening (e.g., EGFR, PD-L1)")
            in_healthy = st.checkbox("Accepts Healthy Volunteers")

        prediction = predict_single_trial_risk(
            model,
            therapeutic_area=in_area,
            primary_phase=in_phase,
            sponsor_class=in_sponsor,
            site_count=in_sites,
            country_count=in_countries,
            inclusion_count=in_incl,
            exclusion_count=in_excl,
            has_biomarker_req=int(in_biomarker),
            healthy_volunteers=int(in_healthy),
        )

        with output_col:
            prob_pct = prediction["probability"] * 100
            gauge_color = (
                "#2ECC71"
                if prediction["risk_tier"] == "Low"
                else "#F39C12"
                if prediction["risk_tier"] == "Moderate"
                else "#E74C3C"
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=prob_pct,
                    number={"suffix": "%"},
                    delta={"reference": 23.77, "suffix": "% vs. portfolio avg"},
                    title={"text": f"Predicted Early Attrition Risk ({prediction['risk_tier']} Tier)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {"range": [0, 35], "color": "#EAFAF1"},
                            {"range": [35, 55], "color": "#FEF9E7"},
                            {"range": [55, 100], "color": "#FDEDEC"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": 23.77,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=320, margin=dict(t=50, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown("#### Key Operational Risk Drivers for This Trial Design")
            for driver in prediction["drivers"]:
                st.markdown(f"- {driver}")

        st.divider()

        # Global Feature Importance + Model Evaluation Comparison from Phase 3 JSON
        if eval_summary:
            champ = eval_summary.get("champion_model", "random_forest")
            perm_data = eval_summary["models"][champ]["permutation_importance_roc_auc"][:10]
            perm_df = pd.DataFrame(perm_data).sort_values("mean_drop", ascending=True)

            c1, c2 = st.columns([1.3, 1])
            with c1:
                fig_imp = px.bar(
                    perm_df,
                    x="mean_drop",
                    y="feature",
                    orientation="h",
                    title=f"Global Pre-Launch Risk Drivers (Holdout Permutation Importance — {champ})",
                    labels={"mean_drop": "Holdout ROC-AUC Drop When Shuffled", "feature": "Pre-Launch Feature"},
                )
                st.plotly_chart(fig_imp, use_container_width=True)

            with c2:
                st.markdown("#### Phase 3 Model Benchmark (5-Fold Stratified GridSearchCV)")
                bench_rows = []
                for m_name, m_stats in eval_summary["models"].items():
                    bench_rows.append(
                        {
                            "Model": m_name,
                            "CV ROC-AUC": m_stats["cv_roc_auc_mean"],
                            "Test ROC-AUC": m_stats["test_roc_auc"],
                            "Test PR-AUC": m_stats["test_pr_auc"],
                            "Recall@0.5": m_stats["test_recall_at_0_5"],
                        }
                    )
                st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)
                st.caption("Random-classifier baselines: ROC-AUC = 0.5000 | PR-AUC = 0.2377")


if __name__ == "__main__":
    render_dashboard()

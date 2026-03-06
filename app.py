"""
AI Data Quality Platform
Phase 1: CSV-based MVP

Automated data quality analysis powered by Gemini AI.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import json

from modules.csv_loader import load_csv, get_sample, get_column_metadata
from modules.profiler import (
    compute_profile, get_null_distribution, get_column_type_distribution
)
from modules.ai_rule_generator import generate_rules
from modules.rule_engine import validate_rules, get_results_summary
from modules.score_engine import (
    calculate_quality_score, get_score_color, get_grade_emoji
)
from modules.ai_explainer import explain_issues
from modules.nl_rule_parser import parse_natural_language_rules
from modules.pdf_report import generate_pdf_report

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Quality Platform",
    page_icon="DQ",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Color palette & design tokens
# ---------------------------------------------------------------------------
COLORS = {
    "primary": "#4F46E5",       # Indigo-600
    "primary_light": "#6366F1", # Indigo-500
    "primary_dark": "#3730A3",  # Indigo-800
    "surface": "#0F172A",       # Slate-900
    "surface_alt": "#1E293B",   # Slate-800
    "surface_card": "#1E293B",
    "border": "rgba(148, 163, 184, 0.12)",
    "text": "#F1F5F9",          # Slate-100
    "text_muted": "#94A3B8",    # Slate-400
    "success": "#10B981",       # Emerald-500
    "warning": "#F59E0B",       # Amber-500
    "error": "#EF4444",         # Red-500
    "info": "#3B82F6",          # Blue-500
}

# ---------------------------------------------------------------------------
# Global styles
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
    /* --- Fonts & Icon Font --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');

    .material-symbols-rounded {{
        font-family: 'Material Symbols Rounded';
        font-weight: normal;
        font-style: normal;
        font-size: 20px;
        display: inline-block;
        line-height: 1;
        text-transform: none;
        letter-spacing: normal;
        word-wrap: normal;
        white-space: nowrap;
        direction: ltr;
        -webkit-font-smoothing: antialiased;
        vertical-align: middle;
    }}

    /* --- Global --- */
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .main .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }}

    /* --- Sidebar --- */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {COLORS['surface']} 0%, {COLORS['surface_alt']} 100%);
        border-right: 1px solid {COLORS['border']};
    }}
    [data-testid="stSidebar"] * {{
        color: {COLORS['text_muted']} !important;
    }}
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong {{
        color: {COLORS['text']} !important;
    }}

    /* --- Header bar --- */
    .dq-header {{
        background: linear-gradient(135deg, {COLORS['primary_dark']} 0%, {COLORS['primary']} 60%, {COLORS['primary_light']} 100%);
        padding: 1.75rem 2.25rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        color: white;
        display: flex;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 4px 24px rgba(79, 70, 229, 0.25);
    }}
    .dq-header-icon {{
        background: rgba(255,255,255,0.15);
        border-radius: 10px;
        width: 48px;
        height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .dq-header-icon .material-symbols-rounded {{
        font-size: 28px;
        color: white;
    }}
    .dq-header-text h1 {{
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.3px;
    }}
    .dq-header-text p {{
        font-size: 0.875rem;
        opacity: 0.8;
        margin: 0.15rem 0 0 0;
        font-weight: 400;
    }}

    /* --- Score display --- */
    .score-panel {{
        background: {COLORS['surface_card']};
        border-radius: 14px;
        padding: 2rem 1.5rem;
        text-align: center;
        border: 1px solid {COLORS['border']};
    }}
    .score-number {{
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.5rem 0 0.25rem 0;
        letter-spacing: -1px;
    }}
    .score-grade {{
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 0.15rem;
        color: {COLORS['text_muted']};
    }}
    .score-label {{
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 2.5px;
        color: {COLORS['text_muted']};
        font-weight: 500;
    }}

    /* --- Metric cards --- */
    .metric-card {{
        background: {COLORS['surface_card']};
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border: 1px solid {COLORS['border']};
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }}
    .metric-card .mc-icon {{
        width: 40px;
        height: 40px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .metric-card .mc-value {{
        font-size: 1.4rem;
        font-weight: 700;
        color: {COLORS['text']};
        line-height: 1.1;
    }}
    .metric-card .mc-label {{
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: {COLORS['text_muted']};
        font-weight: 500;
    }}

    /* --- Section titles --- */
    .section-title {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 1.75rem 0 0.75rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid {COLORS['border']};
    }}
    .section-title .material-symbols-rounded {{
        font-size: 22px;
        color: {COLORS['primary_light']};
    }}
    .section-title h3 {{
        font-size: 1.05rem;
        font-weight: 600;
        margin: 0;
        color: {COLORS['text']};
        letter-spacing: -0.2px;
    }}

    /* --- Rule result rows --- */
    .rule-row {{
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        padding: 0.7rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.35rem;
        font-size: 0.875rem;
        line-height: 1.5;
    }}
    .rule-row.pass {{
        background: rgba(16, 185, 129, 0.06);
        border-left: 3px solid {COLORS['success']};
    }}
    .rule-row.fail {{
        background: rgba(239, 68, 68, 0.06);
        border-left: 3px solid {COLORS['error']};
    }}
    .rule-row .material-symbols-rounded {{
        margin-top: 1px;
        flex-shrink: 0;
    }}
    .rule-row .rule-body {{
        flex: 1;
    }}
    .rule-row .rule-body strong {{
        color: {COLORS['text']};
    }}
    .rule-row .rule-body .rule-meta {{
        font-size: 0.78rem;
        color: {COLORS['text_muted']};
    }}

    /* --- Insight panel --- */
    .insight-panel {{
        background: {COLORS['surface_card']};
        border: 1px solid {COLORS['border']};
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.75rem;
    }}
    .insight-panel h4 {{
        color: {COLORS['primary_light']};
        margin: 0 0 0.4rem 0;
        font-size: 0.92rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }}
    .insight-panel p {{
        margin: 0.2rem 0;
        font-size: 0.84rem;
        line-height: 1.55;
        color: {COLORS['text_muted']};
    }}
    .insight-panel .tag-high {{
        color: {COLORS['error']};
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .insight-panel .tag-medium {{
        color: {COLORS['warning']};
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .insight-panel .tag-low {{
        color: {COLORS['success']};
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    /* --- Upload zone --- */
    .upload-zone {{
        background: {COLORS['surface_card']};
        border: 1.5px dashed rgba(99, 102, 241, 0.35);
        border-radius: 12px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin: 1.5rem 0;
        transition: border-color 0.2s ease;
    }}
    .upload-zone:hover {{
        border-color: rgba(99, 102, 241, 0.6);
    }}

    /* --- Progress bar --- */
    .stProgress > div > div {{
        background: linear-gradient(90deg, {COLORS['primary']} 0%, {COLORS['primary_light']} 100%);
    }}

    /* --- Severity dot --- */
    .sev-high {{ color: {COLORS['error']}; }}
    .sev-medium {{ color: {COLORS['warning']}; }}
    .sev-low {{ color: {COLORS['success']}; }}

    /* --- Plotly chart container tweaks --- */
    .js-plotly-plot .plotly .modebar {{
        top: 4px !important;
    }}

    /* --- Hide default Streamlit chrome --- */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Icon helper
# ---------------------------------------------------------------------------
def icon(name: str, size: int = 20, color: str = "") -> str:
    """Return a Material Symbols Rounded icon span."""
    style = f"font-size:{size}px;"
    if color:
        style += f"color:{color};"
    return f'<span class="material-symbols-rounded" style="{style}">{name}</span>'


# ---------------------------------------------------------------------------
# Component helpers
# ---------------------------------------------------------------------------
def render_header():
    st.markdown(f"""
    <div class="dq-header">
        <div class="dq-header-icon">{icon('lab_research', 28)}</div>
        <div class="dq-header-text">
            <h1>Data Quality Platform</h1>
            <p>Automated data quality analysis powered by Gemini AI</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section(title: str, icon_name: str):
    st.markdown(f"""
    <div class="section-title">
        {icon(icon_name, 22)}
        <h3>{title}</h3>
    </div>
    """, unsafe_allow_html=True)


def render_metric(label: str, value, icon_name: str, icon_bg: str):
    st.markdown(f"""
    <div class="metric-card">
        <div class="mc-icon" style="background:{icon_bg};">
            {icon(icon_name, 20, 'white')}
        </div>
        <div>
            <div class="mc-label">{label}</div>
            <div class="mc-value">{value}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def severity_icon(sev: str) -> str:
    mapping = {
        "high": f'{icon("error", 16, COLORS["error"])}',
        "medium": f'{icon("warning", 16, COLORS["warning"])}',
        "low": f'{icon("info", 16, COLORS["success"])}',
    }
    return mapping.get(sev, "")


# ---------------------------------------------------------------------------
# Analysis pipeline
# ---------------------------------------------------------------------------
def run_analysis_pipeline(df: pd.DataFrame):
    """Execute the full data quality analysis pipeline."""
    progress = st.progress(0, text="Initializing analysis pipeline...")

    progress.progress(5, text="Sampling dataset...")
    sample = get_sample(df, n=50)
    column_metadata = get_column_metadata(df)
    time.sleep(0.3)

    progress.progress(15, text="Computing data profile...")
    profile = compute_profile(df)
    time.sleep(0.3)

    progress.progress(30, text="Generating AI-powered quality rules...")
    rules, dataset_summary = generate_rules(df, sample, column_metadata)

    progress.progress(60, text="Validating rules against the full dataset...")
    validation_results = validate_rules(df, rules)
    results_summary = get_results_summary(validation_results)
    time.sleep(0.3)

    progress.progress(75, text="Calculating quality scores...")
    quality_scores = calculate_quality_score(df, profile, validation_results)
    time.sleep(0.3)

    progress.progress(85, text="Generating AI insights and explanations...")
    ai_insights = explain_issues(validation_results, quality_scores)

    progress.progress(100, text="Analysis complete")
    time.sleep(0.5)
    progress.empty()

    return {
        "profile": profile,
        "rules": rules,
        "dataset_summary": dataset_summary,
        "validation_results": validation_results,
        "results_summary": results_summary,
        "quality_scores": quality_scores,
        "ai_insights": ai_insights,
    }


# ---------------------------------------------------------------------------
# Plotly theme defaults
# ---------------------------------------------------------------------------
PLOTLY_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=COLORS["text_muted"], size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    colorway=[
        COLORS["primary_light"], COLORS["success"], COLORS["warning"],
        COLORS["error"], COLORS["info"], "#8B5CF6", "#EC4899",
    ],
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Data Quality")
    st.markdown("---")
    st.markdown("**Workflow**")
    steps = [
        ("upload_file",     "Upload CSV"),
        ("analytics",       "Dataset Sampling"),
        ("model_training",  "AI Understanding"),
        ("rule",            "Rule Generation"),
        ("checklist",       "Rule Validation"),
        ("speed",           "Quality Scoring"),
        ("search_insights", "Anomaly Detection"),
        ("lightbulb",       "AI Explanations"),
        ("dashboard",       "Dashboard"),
    ]
    for icon_name, label in steps:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;padding:3px 0;">'
            f'{icon(icon_name, 16, COLORS["text_muted"])}'
            f'<span style="font-size:0.82rem;">{label}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.markdown(
        f'<p style="font-size:0.72rem;opacity:0.4;text-align:center;">'
        f'Powered by Gemini AI</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
render_header()

# --- Upload section -------------------------------------------------------
st.markdown('<div class="upload-zone">', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Upload a CSV file to begin analysis",
    type=["csv"],
    key="csv_uploader",
    help="Supported format: .csv",
)
st.markdown('</div>', unsafe_allow_html=True)


# --- Analysis flow ---------------------------------------------------------
if uploaded_file is not None:
    try:
        df = load_csv(uploaded_file)
    except ValueError as e:
        st.error(f"Error loading file: {str(e)}")
        st.stop()

    # Preview
    with st.expander("Dataset Preview", expanded=True):
        st.dataframe(df.head(10), use_container_width=True, height=280)
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Rows", f"{len(df):,}")
        p2.metric("Columns", len(df.columns))
        p3.metric("Missing Cells", f"{int(df.isnull().sum().sum()):,}")
        p4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    # Analyze button
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        analyze_clicked = st.button(
            "Run Analysis",
            type="primary",
            use_container_width=True,
        )

    # Execute pipeline
    if analyze_clicked:
        try:
            results = run_analysis_pipeline(df)
            st.session_state["analysis_results"] = results
            st.session_state["dataframe"] = df
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            st.stop()

    # ------------------------------------------------------------------
    # Display results
    # ------------------------------------------------------------------
    if "analysis_results" in st.session_state:
        res = st.session_state["analysis_results"]
        df = st.session_state["dataframe"]

        profile = res["profile"]
        rules = res["rules"]
        dataset_summary = res["dataset_summary"]
        validation_results = res["validation_results"]
        results_summary = res["results_summary"]
        quality_scores = res["quality_scores"]
        ai_insights = res["ai_insights"]

        st.markdown("---")

        # ==============================================================
        # Section 1 — Quality Score
        # ==============================================================
        render_section("Quality Score", "verified")

        score = quality_scores["overall_score"]
        grade = quality_scores["grade"]
        color = get_score_color(score)

        sc_left, sc_right = st.columns([1, 2])

        with sc_left:
            st.markdown(f"""
            <div class="score-panel">
                <div class="score-label">Overall Score</div>
                <div class="score-number" style="color:{color};">{score}%</div>
                <div class="score-grade">Grade {grade}</div>
            </div>
            """, unsafe_allow_html=True)

        with sc_right:
            m1, m2 = st.columns(2)
            with m1:
                render_metric(
                    "Null Score",
                    f'{quality_scores["component_scores"]["null_score"]}%',
                    "data_object", "rgba(59,130,246,0.2)",
                )
                st.markdown("")
                render_metric(
                    "Duplicate Score",
                    f'{quality_scores["component_scores"]["duplicate_score"]}%',
                    "content_copy", "rgba(245,158,11,0.2)",
                )
            with m2:
                render_metric(
                    "Rule Compliance",
                    f'{quality_scores["component_scores"]["rule_score"]}%',
                    "checklist", "rgba(16,185,129,0.2)",
                )
                st.markdown("")
                render_metric(
                    "Completeness",
                    f'{quality_scores["component_scores"]["completeness_score"]}%',
                    "pie_chart", "rgba(139,92,246,0.2)",
                )

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 36, "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#334155"},
                "bar": {"color": color, "thickness": 0.7},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60],  "color": "rgba(239,68,68,0.08)"},
                    {"range": [60, 75], "color": "rgba(245,158,11,0.08)"},
                    {"range": [75, 90], "color": "rgba(234,179,8,0.08)"},
                    {"range": [90, 100],"color": "rgba(16,185,129,0.08)"},
                ],
            },
        ))
        fig_gauge.update_layout(
            **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "margin"},
            height=250,
            margin=dict(l=30, r=30, t=30, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # ==============================================================
        # Section 2 — Dataset Overview
        # ==============================================================
        render_section("Dataset Overview", "dataset")

        if dataset_summary:
            st.info(f"**AI Summary:** {dataset_summary}")

        overview = profile["overview"]
        ov1, ov2, ov3, ov4 = st.columns(4)
        ov1.metric("Total Rows", f"{overview['row_count']:,}")
        ov2.metric("Total Columns", overview["column_count"])
        ov3.metric("Missing Values", f"{overview['missing_percentage']}%")
        ov4.metric("Duplicate Rate", f"{overview['duplicate_percentage']}%")

        # ==============================================================
        # Section 3 — Data Profiling
        # ==============================================================
        render_section("Data Profiling", "query_stats")

        tab_null, tab_types, tab_details = st.tabs([
            "Null Distribution", "Column Types", "Column Details",
        ])

        with tab_null:
            null_dist = get_null_distribution(df)
            if null_dist["Null Count"].sum() > 0:
                fig_null = px.bar(
                    null_dist[null_dist["Null Count"] > 0],
                    x="Column", y="Null Count",
                    color="Null %",
                    color_continuous_scale=["#3B82F6", "#EF4444"],
                    title="Null Values by Column",
                )
                fig_null.update_layout(**PLOTLY_LAYOUT, height=380)
                st.plotly_chart(fig_null, use_container_width=True)
            else:
                st.success("No null values detected.")

        with tab_types:
            type_dist = get_column_type_distribution(df)
            fig_types = px.pie(
                type_dist, values="Count", names="Data Type",
                title="Column Type Distribution",
                color_discrete_sequence=[
                    COLORS["primary_light"], COLORS["success"],
                    COLORS["warning"], COLORS["info"], "#8B5CF6",
                ],
                hole=0.45,
            )
            fig_types.update_layout(**PLOTLY_LAYOUT, height=380)
            st.plotly_chart(fig_types, use_container_width=True)

        with tab_details:
            col_profiles = profile["columns"]
            profile_rows = []
            for col, p in col_profiles.items():
                row = {
                    "Column": col,
                    "Type": p["dtype"],
                    "Nulls": p["null_count"],
                    "Null %": p["null_percentage"],
                    "Unique": p["unique_count"],
                    "Unique %": p["unique_percentage"],
                }
                if p.get("is_numeric"):
                    row.update({
                        "Min": p.get("min", "-"),
                        "Max": p.get("max", "-"),
                        "Mean": p.get("mean", "-"),
                        "Std": p.get("std", "-"),
                    })
                else:
                    row.update({"Min": "-", "Max": "-", "Mean": "-", "Std": "-"})
                profile_rows.append(row)

            st.dataframe(
                pd.DataFrame(profile_rows),
                use_container_width=True, height=380,
            )

        # ==============================================================
        # Section 4 — AI Generated Rules
        # ==============================================================
        render_section("AI-Generated Rules", "auto_fix_high")

        st.caption(f"The AI engine generated **{len(rules)}** data quality rules for this dataset.")

        rules_df = pd.DataFrame([
            {
                "Column": r["column"],
                "Rule Type": r["rule"],
                "Description": r["description"],
                "Severity": r["severity"].upper(),
            }
            for r in rules
        ])
        st.dataframe(rules_df, use_container_width=True, height=280)

        # ==============================================================
        # Section 4b — Custom Rules (Natural Language)
        # ==============================================================
        render_section("Custom Rules", "edit_note")

        st.markdown(
            f'<p style="font-size:0.85rem;color:{COLORS["text_muted"]};margin-bottom:0.5rem;">'
            f'Define additional validation rules in plain English. '
            f'The AI will interpret them and run them against your data.</p>',
            unsafe_allow_html=True,
        )

        with st.expander("Example rules you can write", expanded=False):
            st.markdown(
                """
                - `age must be between 18 and 65`
                - `email column should be a valid email format`
                - `country should only be USA, UK, India, or Canada`
                - `pan column must be a valid Indian PAN number`
                - `signup_date should not be empty`
                - `customer_id must be unique`
                - `phone must be a valid Indian mobile number`
                - `total_spent should be greater than or equal to 0`
                """
            )

        nl_input = st.text_area(
            "Enter your custom rules (one per line)",
            height=120,
            placeholder=(
                "age must be between 18 and 65\n"
                "email should be a valid email address\n"
                "country must be one of USA, UK, India, Canada"
            ),
            key="nl_rules_input",
        )

        _, apply_col, _ = st.columns([1, 2, 1])
        with apply_col:
            apply_custom = st.button(
                "Apply Custom Rules",
                type="primary",
                use_container_width=True,
                disabled=(not nl_input or not nl_input.strip()),
            )

        # Process custom rules
        if apply_custom and nl_input and nl_input.strip():
            with st.spinner("Parsing and validating custom rules..."):
                parsed = parse_natural_language_rules(nl_input.strip(), df)
                st.session_state["custom_parsed"] = parsed

        if "custom_parsed" in st.session_state:
            parsed = st.session_state["custom_parsed"]
            custom_rules = parsed["rules"]
            parse_errors = parsed["errors"]

            if parse_errors:
                for err in parse_errors:
                    st.warning(err)

            if custom_rules:
                st.markdown(
                    f'<p style="font-size:0.85rem;color:{COLORS["text"]};'
                    f'margin:0.75rem 0 0.4rem 0;font-weight:600;">'
                    f'Parsed {len(custom_rules)} custom rule(s)</p>',
                    unsafe_allow_html=True,
                )

                custom_rules_df = pd.DataFrame([
                    {
                        "Column": r["column"],
                        "Rule Type": r["rule"],
                        "Description": r["description"],
                        "Severity": r["severity"].upper(),
                    }
                    for r in custom_rules
                ])
                st.dataframe(custom_rules_df, use_container_width=True)

                # Validate custom rules
                custom_results = validate_rules(df, custom_rules)

                st.markdown(
                    f'<p style="font-size:0.85rem;color:{COLORS["text"]};'
                    f'margin:0.75rem 0 0.4rem 0;font-weight:600;">'
                    f'Custom Rule Results</p>',
                    unsafe_allow_html=True,
                )

                for result in custom_results:
                    cls = "pass" if result["passed"] else "fail"
                    status_ic = icon(
                        "check_circle" if result["passed"] else "cancel",
                        16,
                        COLORS["success"] if result["passed"] else COLORS["error"],
                    )
                    sev_ic = severity_icon(result["severity"])
                    st.markdown(f"""
                    <div class="rule-row {cls}">
                        {status_ic}
                        <div class="rule-body">
                            <strong>{result['column']}</strong>
                            &middot; {result['rule_type']}
                            {sev_ic}
                            &mdash; {result['description']}<br>
                            <span class="rule-meta">Pass rate: {result['pass_rate']}% &middot; {result['message']}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if not result["passed"] and result.get("invalid_values"):
                        with st.expander(f"View invalid values  |  {result['column']}"):
                            st.code(str(result["invalid_values"][:15]))

                # Merge custom results into main validation
                validation_results = validation_results + custom_results
                results_summary = get_results_summary(validation_results)

                # Recalculate scores with custom rules included
                quality_scores = calculate_quality_score(
                    df, profile, validation_results
                )
                score = quality_scores["overall_score"]
                grade = quality_scores["grade"]

            elif not parse_errors:
                st.info("No rules could be parsed. Try rephrasing.")

        # ==============================================================
        # Section 5 — Validation Results
        # ==============================================================
        render_section("Validation Results", "fact_check")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Total Rules", results_summary["total_rules"])
        r2.metric("Passed", results_summary["passed"])
        r3.metric("Failed", results_summary["failed"])
        r4.metric("Pass Rate", f"{results_summary['pass_rate']}%")

        st.markdown("")

        tab_all, tab_fail = st.tabs(["All Results", "Failed Only"])

        with tab_all:
            for result in validation_results:
                cls = "pass" if result["passed"] else "fail"
                status_icon = icon(
                    "check_circle" if result["passed"] else "cancel",
                    16,
                    COLORS["success"] if result["passed"] else COLORS["error"],
                )
                sev_ic = severity_icon(result["severity"])
                st.markdown(f"""
                <div class="rule-row {cls}">
                    {status_icon}
                    <div class="rule-body">
                        <strong>{result['column']}</strong>
                        &middot; {result['rule_type']}
                        {sev_ic}
                        &mdash; {result['description']}<br>
                        <span class="rule-meta">Pass rate: {result['pass_rate']}% &middot; {result['message']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with tab_fail:
            failed = [r for r in validation_results if not r["passed"]]
            if not failed:
                st.success("All rules passed validation.")
            else:
                for result in failed:
                    sev_ic = severity_icon(result["severity"])
                    st.markdown(f"""
                    <div class="rule-row fail">
                        {icon("cancel", 16, COLORS["error"])}
                        <div class="rule-body">
                            <strong>{result['column']}</strong>
                            &middot; {result['rule_type']}
                            {sev_ic}
                            &mdash; {result['description']}<br>
                            <span class="rule-meta">Pass rate: {result['pass_rate']}% &middot; {result['message']}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if result.get("invalid_values"):
                        with st.expander(f"View invalid values  |  {result['column']}"):
                            st.code(str(result["invalid_values"][:15]))

        # Summary bar chart
        fig_pf = px.bar(
            pd.DataFrame({
                "Status": ["Passed", "Failed"],
                "Count": [results_summary["passed"], results_summary["failed"]],
            }),
            x="Status", y="Count", color="Status",
            color_discrete_map={
                "Passed": COLORS["success"],
                "Failed": COLORS["error"],
            },
            title="Validation Summary",
        )
        fig_pf.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=False)
        st.plotly_chart(fig_pf, use_container_width=True)

        # ==============================================================
        # Section 6 — AI Insights
        # ==============================================================
        render_section("AI Insights", "psychology")

        if isinstance(ai_insights, dict):
            overall = ai_insights.get("overall_assessment", "")
            if overall:
                st.markdown(f"""
                <div class="insight-panel">
                    <h4>{icon('summarize', 18, COLORS['primary_light'])} Overall Assessment</h4>
                    <p>{overall}</p>
                </div>
                """, unsafe_allow_html=True)

            top_actions = ai_insights.get("top_priority_actions", [])
            if top_actions:
                actions_html = "".join(f"<p>&bull; {a}</p>" for a in top_actions)
                st.markdown(f"""
                <div class="insight-panel">
                    <h4>{icon('target', 18, COLORS['primary_light'])} Priority Actions</h4>
                    {actions_html}
                </div>
                """, unsafe_allow_html=True)

            explanations = ai_insights.get("explanations", [])
            if explanations:
                st.markdown(
                    f'<p style="font-size:0.92rem;font-weight:600;color:{COLORS["text"]};'
                    f'margin:1rem 0 0.5rem 0;">Detailed Issue Analysis</p>',
                    unsafe_allow_html=True,
                )
                for exp in explanations:
                    priority = exp.get("priority", "medium")
                    tag_cls = f"tag-{priority}"
                    recs = exp.get("recommendations", [])
                    recs_html = "".join(f"<p>&rarr; {r}</p>" for r in recs)

                    st.markdown(f"""
                    <div class="insight-panel">
                        <h4>
                            {icon('search', 18, COLORS['primary_light'])}
                            {exp.get('column', 'Unknown')} &mdash; {exp.get('rule_type', '')}
                        </h4>
                        <p><span class="{tag_cls}">Priority: {priority.upper()}</span></p>
                        <p><strong style="color:{COLORS['text']};">Root Cause:</strong> {exp.get('root_cause', 'N/A')}</p>
                        <p><strong style="color:{COLORS['text']};">Impact:</strong> {exp.get('impact', 'N/A')}</p>
                        <p><strong style="color:{COLORS['text']};">Recommendations:</strong></p>
                        {recs_html}
                    </div>
                    """, unsafe_allow_html=True)

        elif isinstance(ai_insights, list):
            for insight in ai_insights:
                st.markdown(f"""
                <div class="insight-panel">
                    <h4>{insight.get('title', 'Insight')}</h4>
                    <p>{insight.get('explanation', '')}</p>
                </div>
                """, unsafe_allow_html=True)

        # ==============================================================
        # Export
        # ==============================================================
        # render_section("Export", "download")

        # export_data = {
        #     "quality_scores": quality_scores,
        #     "dataset_summary": dataset_summary,
        #     "rules": rules,
        #     "validation_results": validation_results,
        #     "results_summary": results_summary,
        #     "profile_overview": profile["overview"],
        # }

        # dl1, dl2 = st.columns(2)
        # with dl1:
        #     st.download_button(
        #         label="Download Full Report (JSON)",
        #         data=json.dumps(export_data, indent=2, default=str),
        #         file_name="data_quality_report.json",
        #         mime="application/json",
        #         use_container_width=True,
        #     )
        # with dl2:
        #     results_df = pd.DataFrame(validation_results)
        #     st.download_button(
        #         label="Download Validation Results (CSV)",
        #         data=results_df.to_csv(index=False),
        #         file_name="validation_results.csv",
        #         mime="text/csv",
        #         use_container_width=True,
        #     )
        render_section("Export", "download")

        export_data = {
        "quality_scores": res["quality_scores"],
        "dataset_summary": res["dataset_summary"],
        "rules": res["rules"],
        "validation_results": res["validation_results"],
        "results_summary": res["results_summary"],
        "profile_overview": res["profile"]["overview"],
        }

        pdf_file = generate_pdf_report(export_data)

        dl1, dl2, dl3 = st.columns(3)

        with dl1:
            st.download_button(
                label="Download Full Report (JSON)",
                data=json.dumps(export_data, indent=2, default=str),
                file_name="data_quality_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with dl2:
            results_df = pd.DataFrame(validation_results)
            st.download_button(
                label="Download Validation Results (CSV)",
                data=results_df.to_csv(index=False),
                file_name="validation_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with dl3:
            st.download_button(
                label="Download PDF Report",
                data=pdf_file,
                file_name="data_quality_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

else:
    # Empty state
    st.markdown("")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown(f"""
        <div style="text-align:center;padding:3rem 1rem;">
            {icon('upload_file', 56, COLORS['text_muted'])}
            <p style="font-size:1.05rem;margin:0.75rem 0 0.25rem 0;color:{COLORS['text']};">
                Upload a CSV file to get started</p>
            <p style="font-size:0.82rem;color:{COLORS['text_muted']};">
                The AI engine will automatically analyze your data quality</p>
        </div>
        """, unsafe_allow_html=True)

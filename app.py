# app.py
# Interactive Dashboard for English Assessment (CSV Upload)
# Run: streamlit run app.py

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="English Assessment Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 English Assessment Analytics Dashboard")
st.caption(
    "Upload a .csv file, explore results with interactive filters, and get automated insights for executive decision-making."
)

# -----------------------------
# Expected schema
# -----------------------------
REQUIRED_COLS = [
    "Full Name",
    "Total Score",
    "Score: Reading",
    "Score: Writing",
    "Score: Listening",
    "Score: Speaking",
]

SKILL_COLS = [
    "Score: Reading",
    "Score: Writing",
    "Score: Listening",
    "Score: Speaking",
]

# -----------------------------
# Helpers
# -----------------------------
def _normalize_cols(cols):
    return [c.strip() if isinstance(c, str) else c for c in cols]

def validate_and_prepare(df: pd.DataFrame):
    """Validate required columns, coerce numerics, and clean."""
    df = df.copy()
    df.columns = _normalize_cols(df.columns)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {missing}"

    # Coerce numerics
    for c in ["Total Score"] + SKILL_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Basic format checks
    if df["Full Name"].isna().all():
        return None, "Column 'Full Name' has no valid values."

    # Drop fully empty rows
    df = df.dropna(how="all")

    # Warn if many NaNs in numeric columns
    nan_ratio = df[["Total Score"] + SKILL_COLS].isna().mean().max()
    if nan_ratio > 0.25:
        return None, (
            "Too many invalid numeric values. Please ensure score columns are numeric. "
            f"(Max NaN ratio: {nan_ratio:.0%})"
        )

    return df, None

def safe_mean(series: pd.Series):
    if series.dropna().empty:
        return np.nan
    return float(series.mean())

def safe_median(series: pd.Series):
    if series.dropna().empty:
        return np.nan
    return float(series.median())

def safe_std(series: pd.Series):
    if series.dropna().empty:
        return np.nan
    return float(series.std(ddof=1))

def fmt(x, decimals=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{decimals}f}"

def make_score_bands(series: pd.Series, low_cut: float, high_cut: float):
    s = series.copy()
    bands = pd.cut(
        s,
        bins=[-np.inf, low_cut, high_cut, np.inf],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    return bands

def automated_insights(df: pd.DataFrame, low_cut: float, high_cut: float):
    out = []

    overall_mean = safe_mean(df["Total Score"])
    overall_std = safe_std(df["Total Score"])
    overall_median = safe_median(df["Total Score"])

    skill_means = {c: safe_mean(df[c]) for c in SKILL_COLS}
    skill_order = sorted(
        skill_means.items(),
        key=lambda x: (np.nan_to_num(x[1], nan=-np.inf)),
        reverse=True,
    )
    strongest = skill_order[0]
    weakest = skill_order[-1]

    dept = df.groupby("Full Name", dropna=False)["Total Score"].mean().sort_values(ascending=True)
    urgent = dept.head(3)

    cv = np.nan
    if overall_mean and not np.isnan(overall_mean) and overall_mean != 0:
        cv = overall_std / overall_mean if overall_std and not np.isnan(overall_std) else np.nan

    bands = make_score_bands(df["Total Score"], low_cut, high_cut)
    low_share = float((bands == "Low").mean()) if bands.notna().any() else np.nan

    zero_counts = {c: int((df[c] == 0).sum()) for c in ["Total Score"] + SKILL_COLS}

    out.append(f"**Overall performance:** Average Total Score = **{fmt(overall_mean)}**, Median = **{fmt(overall_median)}**, SD = **{fmt(overall_std)}**.")
    out.append(
        f"**Skill profile:** Strongest = **{strongest[0].replace('Score: ','')}** ({fmt(strongest[1])}), "
        f"Weakest = **{weakest[0].replace('Score: ','')}** ({fmt(weakest[1])})."
    )

    if urgent.size > 0:
        urg_list = ", ".join([f"{idx} ({fmt(val)})" for idx, val in urgent.items()])
        out.append(f"**Departments needing urgent support (lowest mean Total):** {urg_list}.")

    if not np.isnan(cv):
        level = "Low" if cv < 0.15 else "Moderate" if cv < 0.30 else "High"
        out.append(f"**Score inequality:** CV = **{fmt(cv,3)}** → **{level} dispersion** across participants.")

    if not np.isnan(low_share):
        out.append(f"**Risk signal:** **{low_share:.0%}** of records fall in the **Low** band (≤ {low_cut}).")

    zero_flags = [k for k, v in zero_counts.items() if v > 0]
    if zero_flags:
        z = ", ".join([f"{k}={zero_counts[k]}" for k in zero_flags])
        out.append(f"**Data/learning alert:** Zero scores detected → {z}. (May indicate absence, missing test parts, or data entry issues.)")

    return out

def strategic_recommendations(df: pd.DataFrame, low_cut: float, high_cut: float, cefr_mode: bool):
    skill_means = df[SKILL_COLS].mean(numeric_only=True).sort_values()
    weakest_skill = skill_means.index[0] if not skill_means.empty else None

    dept_rank = df.groupby("Full Name")["Total Score"].mean().sort_values()
    priority_depts = list(dept_rank.head(5).index)

    roadmap = [
        "### 1-Year English Skill Development Roadmap",
        "**Q1 (Diagnose & Align)**",
        "- Confirm test blueprint and scoring validity; standardize data collection.",
        "- Run short diagnostics by skill; identify learners in Low band.",
        "- Launch micro-learning (10–15 mins) twice/week focusing on weakest skill.",
        "",
        "**Q2 (Build Core Skills)**",
        "- Skill bootcamps for priority groups (Low band + priority departments).",
        "- Peer practice circles (Speaking/Listening) and writing clinics (Writing).",
        "- Add formative checks every 2–3 weeks.",
        "",
        "**Q3 (Apply to Work Context)**",
        "- Task-based English aligned to university roles (email, meetings, service desk).",
        "- Department challenges (gamified) to sustain engagement.",
        "- Coaching for outliers (very low / inconsistent patterns).",
        "",
        "**Q4 (Validate & Certify)**",
        "- Re-assess with parallel forms; compare improvement by department and skill.",
        "- Showcase best practices; build internal trainer pool.",
        "- Institutionalize as annual cycle with dashboard monitoring.",
    ]

    priority = [
        "### Priority Target Groups",
        f"- **Low band (≤ {low_cut})** participants: intensive support + frequent practice.",
        "- **Bottom departments** by mean Total Score: " + (", ".join(priority_depts) if priority_depts else "—"),
    ]

    design = [
        "### Training Design Recommendations",
        "- **Blended**: micro-learning + live practice sessions.",
        "- **Skill-specific tracks**: Reading for comprehension strategies; Writing for templates & feedback; Listening/Speaking via role-play.",
        "- **Formative assessment**: short quizzes + rubric-based speaking/writing feedback.",
        "- **Work-integrated tasks**: real emails, meeting minutes, student service scripts.",
        "- **Data loop**: re-check dashboard monthly; adapt content based on skill gaps.",
    ]

    cefr = []
    if cefr_mode:
        cefr = [
            "### CEFR Alignment (Optional)",
            "If you map score ranges to CEFR bands (e.g., A2/B1/B2), the dashboard can:",
            "- Show % learners per CEFR band",
            "- Identify departments with lowest CEFR distribution",
            "- Track band movement across re-assessments.",
            "**Note:** CEFR mapping depends on the test vendor’s official conversion table.",
        ]

    weak = f"**Primary organizational skill gap:** {weakest_skill.replace('Score: ','') if weakest_skill else '—'}"
    return "\n".join([weak, "", *roadmap, "", *priority, "", *design, "", *cefr]).strip()

# -----------------------------
# Sidebar: Upload + settings
# -----------------------------
with st.sidebar:
    st.header("1️⃣ Upload CSV")
    up = st.file_uploader("Upload .csv", type=["csv"], accept_multiple_files=False)

    st.divider()
    st.header("Settings")

    st.markdown("**Score bands (for High/Medium/Low distribution)**")
    low_cut = st.number_input("Low cutoff (≤)", value=50.0, step=1.0)
    high_cut = st.number_input("High cutoff (≥)", value=75.0, step=1.0)

    cefr_mode = st.checkbox("Enable CEFR section (requires your mapping)", value=False)

    st.divider()
    st.header("2️⃣ Filters")

# -----------------------------
# Load data
# -----------------------------
DEFAULT_PATH = "sample.csv"

raw_df = None

if up is not None:
    try:
        raw_df = pd.read_csv(up)
    except Exception:
        up.seek(0)
        raw_df = pd.read_csv(io.BytesIO(up.read()), encoding_errors="ignore")
else:
    try:
        raw_df = pd.read_csv(DEFAULT_PATH)
        st.info("No file uploaded yet — showing the bundled sample CSV. Upload to replace.")
    except Exception:
        raw_df = None

if raw_df is None:
    st.warning("Please upload a CSV file to begin.")
    st.stop()

df, err = validate_and_prepare(raw_df)
if err:
    st.error("❌ Upload validation failed")
    st.write(err)

    st.markdown("**Expected columns:**")
    st.code("\n".join(REQUIRED_COLS), language="text")
    st.markdown("**Tip:** Check for typos or extra spaces in column headers.")
    st.stop()

# -----------------------------
# Sidebar Filters
# -----------------------------
with st.sidebar:
    dept_list = sorted([x for x in df["Full Name"].dropna().unique().tolist()])
    selected_depts = st.multiselect(
        "Select department(s)",
        options=dept_list,
        default=dept_list,
    )

    min_score = float(np.nanmin(df["Total Score"].values)) if df["Total Score"].notna().any() else 0.0
    max_score = float(np.nanmax(df["Total Score"].values)) if df["Total Score"].notna().any() else 100.0
    score_range = st.slider(
        "Total Score range",
        min_value=float(np.floor(min_score)),
        max_value=float(np.ceil(max_score)),
        value=(float(np.floor(min_score)), float(np.ceil(max_score))),
        step=1.0,
    )

    skill_focus = st.multiselect(
        "Skills to analyze",
        options=[c.replace("Score: ", "") for c in SKILL_COLS],
        default=[c.replace("Score: ", "") for c in SKILL_COLS],
    )

    if st.button("Reset filters"):
        st.session_state.clear()
        st.rerun()

fdf = df.copy()
if selected_depts:
    fdf = fdf[fdf["Full Name"].isin(selected_depts)]
fdf = fdf[(fdf["Total Score"].isna()) | ((fdf["Total Score"] >= score_range[0]) & (fdf["Total Score"] <= score_range[1]))]

skill_cols_selected = [f"Score: {s}" for s in skill_focus]

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "3️⃣ Executive Overview",
        "4️⃣ Department Analysis",
        "5️⃣ Skill Gap Analysis",
        "6️⃣ Correlation & Impact",
        "7️⃣–8️⃣ Insights & Strategy",
    ]
)

# -----------------------------
# Tab 1
# -----------------------------
with tab1:
    st.subheader("Executive KPI Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    avg_total = safe_mean(fdf["Total Score"])
    med_total = safe_median(fdf["Total Score"])
    hi_total = float(fdf["Total Score"].max()) if fdf["Total Score"].notna().any() else np.nan
    lo_total = float(fdf["Total Score"].min()) if fdf["Total Score"].notna().any() else np.nan
    sd_total = safe_std(fdf["Total Score"])

    with c1:
        st.metric("Avg Total", fmt(avg_total))
    with c2:
        st.metric("Median", fmt(med_total))
    with c3:
        st.metric("Highest", fmt(hi_total))
    with c4:
        st.metric("Lowest", fmt(lo_total))
    with c5:
        st.metric("Std Dev", fmt(sd_total))

    st.markdown("#### Average by Skill")
    s_cols = st.columns(4)
    for i, col in enumerate(SKILL_COLS):
        with s_cols[i]:
            st.metric(col.replace("Score: ", "Avg "), fmt(safe_mean(fdf[col])))

    g1, g2, g3 = st.columns([1.2, 1.2, 1.0])

    with g1:
        st.markdown("#### Radar: Skill Profile")
        radar_skills = SKILL_COLS
        radar_vals = [safe_mean(fdf[c]) for c in radar_skills]

        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=radar_vals + radar_vals[:1],
                theta=[c.replace("Score: ", "") for c in radar_skills] + [radar_skills[0].replace("Score: ", "")],
                fill="toself",
                name="Avg",
            )
        )
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            showlegend=False,
            margin=dict(l=30, r=30, t=30, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    with g2:
        st.markdown("#### Histogram: Total Score Distribution")
        hist_df = fdf.dropna(subset=["Total Score"])
        fig = px.histogram(hist_df, x="Total Score", nbins=20)
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with g3:
        st.markdown("#### Score Bands (Low/Medium/High)")
        bands = make_score_bands(fdf["Total Score"], low_cut, high_cut)
        band_counts = bands.value_counts(dropna=True).reindex(["Low", "Medium", "High"]).fillna(0).astype(int)
        band_df = band_counts.reset_index()
        band_df.columns = ["Band", "Count"]
        fig = px.bar(band_df, x="Band", y="Count")
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("#### Data Preview")
    st.dataframe(fdf.head(50), use_container_width=True)

# -----------------------------
# Tab 2
# -----------------------------
with tab2:
    st.subheader("Department Analysis")

    dept_stats = (
        fdf.groupby("Full Name")[["Total Score"] + SKILL_COLS]
        .mean(numeric_only=True)
        .sort_values("Total Score", ascending=False)
    )

    if dept_stats.empty:
        st.warning("No data after filtering.")
        st.stop()

    st.markdown("#### Ranking by Average Total Score")
    rank_df = dept_stats[["Total Score"]].reset_index().rename(columns={"Total Score": "Avg Total"})
    rank_df.insert(0, "Rank", range(1, len(rank_df) + 1))
    st.dataframe(rank_df, use_container_width=True)

    top3 = rank_df.head(3)
    bottom3 = rank_df.tail(3)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Top 3")
        st.dataframe(top3, use_container_width=True)
    with c2:
        st.markdown("#### Bottom 3")
        st.dataframe(bottom3, use_container_width=True)

    st.markdown("#### Bar Chart: Average Scores by Department")
    fig = px.bar(
        dept_stats.reset_index(),
        x="Full Name",
        y="Total Score",
        title=None,
    )
    fig.update_layout(xaxis_title="Department", yaxis_title="Avg Total Score", margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Heatmap: Skill Gap by Department (Avg)")
    heat = dept_stats[SKILL_COLS].copy()
    heat_gap = heat.apply(lambda r: r.max() - r, axis=1)
    heat_gap.columns = [c.replace("Score: ", "Gap: ") for c in heat_gap.columns]

    fig = px.imshow(
        heat_gap,
        labels=dict(x="Skill", y="Department", color="Gap"),
        aspect="auto",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Tab 3
# -----------------------------
with tab3:
    st.subheader("Skill Gap Analysis")

    skill_means = fdf[SKILL_COLS].mean(numeric_only=True).sort_values(ascending=False)
    comp_df = skill_means.reset_index()
    comp_df.columns = ["Skill", "Avg"]
    comp_df["Skill"] = comp_df["Skill"].str.replace("Score: ", "", regex=False)

    c1, c2 = st.columns([1.0, 1.2])

    with c1:
        st.markdown("#### Average by Skill")
        fig = px.bar(comp_df, x="Skill", y="Avg")
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        if not skill_means.empty:
            weakest_skill = skill_means.index[-1].replace("Score: ", "")
            st.info(f"Weakest skill (lowest mean): **{weakest_skill}**")

    with c2:
        st.markdown("#### Boxplot: Score Spread & Outliers")
        long = fdf.melt(id_vars=["Full Name"], value_vars=SKILL_COLS, var_name="Skill", value_name="Score")
        long["Skill"] = long["Skill"].str.replace("Score: ", "", regex=False)
        fig = px.box(long, x="Skill", y="Score", points="outliers")
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Outlier & Zero-Score Checks")

    outlier_rows = []
    for c in SKILL_COLS:
        s = fdf[c].dropna()
        if s.empty:
            continue
        q1, q3 = np.percentile(s, 25), np.percentile(s, 75)
        iqr = q3 - q1
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        mask = (fdf[c] < lo) | (fdf[c] > hi)
        tmp = fdf.loc[mask, ["Full Name", "Total Score"] + SKILL_COLS].copy()
        tmp["Outlier Skill"] = c.replace("Score: ", "")
        outlier_rows.append(tmp)

    outliers = pd.concat(outlier_rows, axis=0) if outlier_rows else pd.DataFrame()
    zcounts = {c: int((fdf[c] == 0).sum()) for c in ["Total Score"] + SKILL_COLS}

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Zero-score counts**")
        zdf = pd.DataFrame({"Metric": list(zcounts.keys()), "Count": list(zcounts.values())})
        zdf["Metric"] = zdf["Metric"].str.replace("Score: ", "", regex=False)
        st.dataframe(zdf, use_container_width=True)

    with c2:
        st.markdown("**Outlier records (IQR rule)**")
        if outliers.empty:
            st.write("No outliers detected (by IQR rule) for the current filters.")
        else:
            st.dataframe(outliers.head(200), use_container_width=True)

# -----------------------------
# Tab 4
# -----------------------------
with tab4:
    st.subheader("Correlation & Impact Analysis")

    corr_df = fdf[SKILL_COLS + ["Total Score"]].corr(numeric_only=True)

    c1, c2 = st.columns([1.0, 1.2])

    with c1:
        st.markdown("#### Correlation Matrix")
        fig = px.imshow(corr_df, text_auto=True, aspect="auto")
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        if "Total Score" in corr_df.columns:
            rel = corr_df["Total Score"].drop("Total Score").sort_values(ascending=False)
            best_skill = rel.index[0].replace("Score: ", "") if not rel.empty else "—"
            best_val = float(rel.iloc[0]) if not rel.empty else np.nan
            st.info(f"Skill most associated with Total Score: **{best_skill}** (r = {fmt(best_val,3)})")

    with c2:
        st.markdown("#### Scatter: Skill vs Total Score")
        pick = st.selectbox(
            "Choose skill",
            options=[c.replace("Score: ", "") for c in SKILL_COLS],
            index=0,
        )
        xcol = f"Score: {pick}"
        tmp = fdf.dropna(subset=[xcol, "Total Score"])
        fig = px.scatter(tmp, x=xcol, y="Total Score", hover_data=["Full Name"])
        fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Tab 5
# -----------------------------
with tab5:
    st.subheader("Automated Insights")
    insights = automated_insights(fdf, low_cut=low_cut, high_cut=high_cut)
    for s in insights:
        st.markdown(f"- {s}")

    st.divider()
    st.subheader("Strategic Recommendation")
    st.markdown(strategic_recommendations(fdf, low_cut=low_cut, high_cut=high_cut, cefr_mode=cefr_mode))

    st.divider()
    st.subheader("Export")
    st.caption("Download the filtered dataset for reporting.")
    csv_bytes = fdf.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download filtered CSV",
        data=csv_bytes,
        file_name="english_assessment_filtered.csv",
        mime="text/csv",
    )

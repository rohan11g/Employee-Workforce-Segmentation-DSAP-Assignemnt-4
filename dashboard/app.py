"""
Workforce Analytics Dashboard (Streamlit + Plotly)

Run from the project root:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import build_dashboard_data  # noqa: E402

# Set this to False after you replace data/employee_dataset.csv with a REAL dataset.
SYNTHETIC_DATA = True
K_CLUSTERS = 3

st.set_page_config(page_title="Workforce Analytics", page_icon="📊", layout="wide")


def _new_streamlit():
    """Newer Streamlit versions replaced use_container_width=True with width="stretch"."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except Exception:
        return False


def show(fig, container=st):
    """Draw a Plotly chart at full width (works on old and new Streamlit)."""
    if _new_streamlit():
        container.plotly_chart(fig, width="stretch")
    else:
        container.plotly_chart(fig, use_container_width=True)


def show_df(data):
    """Draw a table at full width (works on old and new Streamlit)."""
    if _new_streamlit():
        st.dataframe(data, width="stretch")
    else:
        st.dataframe(data, use_container_width=True)

# ---------- light styling ----------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1300px;}
      div[data-testid="stMetric"] {background:#f4f7f9; border:1px solid #dde5ea;
            border-radius:10px; padding:14px 16px;}
      div[data-testid="stMetricLabel"] p {color:#51606b; font-size:0.85rem;}
      h1, h2, h3 {color:#14343f;}
    </style>
    """,
    unsafe_allow_html=True,
)

SEG_COLORS = {
    "Early-Career Segment": "#2a9d8f",
    "Experienced & Established Employees": "#264653",
    "High-Performing Employees": "#e9a23b",
}
RISK_ORDER = ["Low (0-1 flags)", "Medium (2 flags)", "High (3+ flags)"]
RISK_COLORS = {"Low (0-1 flags)": "#6a994e", "Medium (2 flags)": "#f2c14e", "High (3+ flags)": "#d1495b"}


@st.cache_data(show_spinner="Running clustering and PCA ...")
def load_everything():
    return build_dashboard_data(str(ROOT / "data" / "employee_dataset.csv"), k=K_CLUSTERS)


df_all, profile, hprofile, extra = load_everything()

# ---------- header ----------
st.title("Workforce Analytics Dashboard")
st.caption("Employee segmentation with K-Means, Hierarchical Clustering and PCA")
if SYNTHETIC_DATA:
    st.warning("The data in this dashboard is **synthetic** (computer-generated). "
               "The results demonstrate the method and are not findings about real employees.")

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
dept_options = sorted(df_all["Department"].unique())
seg_options = sorted(df_all["Segment"].unique())
sel_depts = st.sidebar.multiselect("Department", dept_options, default=dept_options)
sel_segs = st.sidebar.multiselect("Employee segment (K-Means)", seg_options, default=seg_options)
st.sidebar.caption("Filters apply to every chart except the scree plot and the elbow/silhouette "
                   "table, which describe the whole workforce.")

df = df_all[df_all["Department"].isin(sel_depts) & df_all["Segment"].isin(sel_segs)]
if df.empty:
    st.error("No employees match the selected filters. Select at least one department and one segment.")
    st.stop()

# ---------- KPI row ----------
attr_rate = (df["Attrition"] == "Yes").mean() * 100
high_risk_share = (df["RiskGroup"] == "High (3+ flags)").mean() * 100
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total employees", f"{len(df):,}")
c2.metric("Employee clusters", f"{df['Segment'].nunique()} of {K_CLUSTERS}")
c3.metric("Attrition rate", f"{attr_rate:.1f}%")
c4.metric("High risk-flag share (3+ flags)", f"{high_risk_share:.1f}%")
c5.metric("Average job satisfaction", f"{df['JobSatisfaction'].mean():.2f} / 4")

st.write("")
tab_over, tab_seg, tab_hier, tab_pca, tab_risk, tab_dept = st.tabs(
    ["Overview", "K-Means segments", "Hierarchical summary", "PCA", "Retention risk", "Departments"])

# ======================= OVERVIEW =======================
with tab_over:
    left, right = st.columns(2)
    dept_counts = df["Department"].value_counts().reset_index()
    dept_counts.columns = ["Department", "Employees"]
    fig = px.bar(dept_counts, x="Employees", y="Department", orientation="h",
                 title="Department distribution", color_discrete_sequence=["#2a6f97"])
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=360)
    show(fig, left)

    perf = df["PerfGroup"].value_counts().reset_index()
    perf.columns = ["Performance group", "Employees"]
    fig = px.pie(perf, names="Performance group", values="Employees", hole=0.5,
                 title="Employee performance distribution",
                 color="Performance group",
                 color_discrete_map={"High (rating 4)": "#e9a23b", "Average (rating 3)": "#2a6f97",
                                     "Low (rating 1-2)": "#d1495b"})
    fig.update_layout(height=360)
    show(fig, right)

    left, right = st.columns(2)
    fig = px.histogram(df, x="Age", nbins=20, title="Age distribution", color_discrete_sequence=["#2a6f97"])
    fig.update_layout(height=320, yaxis_title="Employees")
    show(fig, left)
    fig = px.histogram(df, x="MonthlyIncome", nbins=30, title="Monthly income distribution",
                       color_discrete_sequence=["#468faf"])
    fig.update_layout(height=320, yaxis_title="Employees")
    show(fig, right)

# ======================= K-MEANS =======================
with tab_seg:
    st.subheader("K-Means segments (K = 3)")
    left, right = st.columns([3, 2])
    fig = px.scatter(df, x="PC1", y="PC2", color="Segment", color_discrete_map=SEG_COLORS,
                     hover_data=["Department", "Age", "MonthlyIncome", "YearsAtCompany", "Attrition"],
                     opacity=0.75, title="Employee segments in PCA space")
    fig.update_layout(height=470, legend_title_text="Segment", legend=dict(orientation="h", y=-0.2))
    show(fig, left)

    seg_size = df["Segment"].value_counts().reset_index()
    seg_size.columns = ["Segment", "Employees"]
    fig = px.bar(seg_size, x="Employees", y="Segment", orientation="h", color="Segment",
                 color_discrete_map=SEG_COLORS, title="Employees per segment")
    fig.update_layout(height=470, showlegend=False, yaxis_title="")
    show(fig, right)

    st.markdown("**Segment profile (calculated on the filtered employees)**")
    prof = (df.groupby("Segment")
              .agg(Employees=("EmployeeID", "size"), Avg_Age=("Age", "mean"),
                   Avg_Income=("MonthlyIncome", "mean"), Avg_Years=("YearsAtCompany", "mean"),
                   Avg_Satisfaction=("JobSatisfaction", "mean"), Avg_Performance=("PerformanceRating", "mean"),
                   OverTime_pct=("OverTime", lambda s: (s == "Yes").mean() * 100),
                   Attrition_pct=("Attrition", lambda s: (s == "Yes").mean() * 100))
              .round(2))
    show_df(prof)
    st.caption("Segment names are assigned from the cluster averages (see the report). "
               "Silhouette score of K-Means = {:.3f}: clusters overlap, so treat them as tendencies, "
               "not hard boundaries.".format(extra["sil_km"]))

    st.markdown("**Department mix inside each segment (%)**")
    mix = (pd.crosstab(df["Segment"], df["Department"], normalize="index") * 100).round(1).reset_index()
    fig = px.bar(mix.melt(id_vars="Segment", var_name="Department", value_name="Percent"),
                 x="Segment", y="Percent", color="Department", barmode="stack",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=340)
    show(fig, st)

# ======================= HIERARCHICAL =======================
with tab_hier:
    st.subheader("Hierarchical clustering summary (Ward linkage, K = 3)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette - K-Means", f"{extra['sil_km']:.3f}")
    m2.metric("Silhouette - Hierarchical", f"{extra['sil_hc']:.3f}")
    m3.metric("Agreement (Adjusted Rand Index)", f"{extra['ari']:.2f}")

    left, right = st.columns(2)
    hs = df["Hier_Segment"].value_counts().reset_index()
    hs.columns = ["Cluster", "Employees"]
    fig = px.bar(hs, x="Employees", y="Cluster", orientation="h", color="Cluster",
                 color_discrete_map=SEG_COLORS, title="Employees per hierarchical cluster")
    fig.update_layout(height=320, showlegend=False, yaxis_title="")
    show(fig, left)

    cross = pd.crosstab(df["Segment"], df["Hier_Segment"])
    fig = px.imshow(cross, text_auto=True, color_continuous_scale="Teal",
                    title="K-Means (rows) vs Hierarchical (columns)", aspect="auto")
    fig.update_layout(height=320, xaxis_title="Hierarchical", yaxis_title="K-Means")
    show(fig, right)

    hp = hprofile.set_index("Segment_Name")[["Employees", "Avg_Age", "Avg_MonthlyIncome", "Avg_YearsAtCompany",
                                             "Avg_JobSatisfaction", "Avg_PerformanceRating", "Attrition_%"]]
    st.markdown("**Hierarchical cluster profile (whole workforce, unfiltered)**")
    show_df(hp)

    dendro = ROOT / "figures" / "hier_dendrogram.png"
    if dendro.exists():
        st.image(str(dendro), caption="Dendrogram (Ward linkage, last 30 merges, cut line = 3 clusters)")

# ======================= PCA =======================
with tab_pca:
    st.subheader("Principal Component Analysis")
    ev = extra["pca_ev"]
    scree = pd.DataFrame({"Component": [f"PC{i+1}" for i in range(len(ev))],
                          "Explained variance (%)": ev * 100,
                          "Cumulative (%)": ev.cumsum() * 100})
    left, right = st.columns(2)
    fig = px.bar(scree, x="Component", y="Explained variance (%)", title="Scree plot (whole workforce)",
                 color_discrete_sequence=["#2a6f97"])
    fig.update_layout(height=360)
    show(fig, left)
    fig = px.line(scree, x="Component", y="Cumulative (%)", markers=True, title="Cumulative explained variance")
    fig.add_hline(y=80, line_dash="dash", line_color="#d1495b", annotation_text="80%")
    fig.update_layout(height=360)
    show(fig, right)

    color_by = st.selectbox("Colour the PCA chart by", ["Segment", "Hier_Segment", "Attrition", "Department", "RiskGroup"])
    fig = px.scatter(df, x="PC1", y="PC2", color=color_by, opacity=0.75,
                     title=f"PC1 vs PC2, coloured by {color_by}")
    fig.update_layout(height=470,
                      xaxis_title=f"PC1 ({extra['pca2_ev'][0]*100:.1f}% variance)",
                      yaxis_title=f"PC2 ({extra['pca2_ev'][1]*100:.1f}% variance)")
    show(fig, st)
    st.caption("The two plotted components keep {:.1f}% of the total variation; about 6 components "
               "would be needed to keep 80%.".format(extra["pca2_ev"].sum() * 100))

# ======================= RETENTION RISK =======================
with tab_risk:
    st.subheader("Retention risk overview")
    st.markdown(
        "Each employee gets **one flag** for each of six warning signs: overtime, low satisfaction, low work-life "
        "balance, low involvement, tenure under 2 years, no promotion for 5+ years. "
        "This is a simple rule-based score, **not a prediction model**.")
    left, right = st.columns(2)
    rg = (df.groupby("RiskGroup")
            .agg(Employees=("EmployeeID", "size"), Attrition_pct=("Attrition", lambda s: (s == "Yes").mean() * 100))
            .reindex([r for r in RISK_ORDER if r in df["RiskGroup"].unique()]).reset_index())
    fig = px.bar(rg, x="RiskGroup", y="Attrition_pct", color="RiskGroup", color_discrete_map=RISK_COLORS,
                 title="Historical attrition rate by risk group", text_auto=".1f")
    fig.update_layout(height=360, showlegend=False, xaxis_title="", yaxis_title="Attrition rate (%)")
    show(fig, left)

    sr = (pd.crosstab(df["Segment"], df["RiskGroup"], normalize="index") * 100).round(1).reset_index()
    fig = px.bar(sr.melt(id_vars="Segment", var_name="RiskGroup", value_name="Percent"),
                 x="Segment", y="Percent", color="RiskGroup", color_discrete_map=RISK_COLORS,
                 category_orders={"RiskGroup": RISK_ORDER}, title="Risk groups inside each segment")
    fig.update_layout(height=360)
    show(fig, right)

    left, right = st.columns(2)
    flag_df = extra["flag_share"].reset_index()
    flag_df.columns = ["Warning sign", "Share of all employees (%)"]
    fig = px.bar(flag_df, x="Share of all employees (%)", y="Warning sign", orientation="h",
                 title="How common is each warning sign? (whole workforce)",
                 color_discrete_sequence=["#264653"])
    fig.update_layout(height=340, yaxis_title="")
    show(fig, left)

    ot = (df.groupby("OverTime")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).reset_index())
    ot.columns = ["Works overtime", "Attrition rate (%)"]
    fig = px.bar(ot, x="Works overtime", y="Attrition rate (%)", color="Works overtime",
                 color_discrete_map={"No": "#2a6f97", "Yes": "#d1495b"}, title="Overtime vs attrition",
                 text_auto=".1f")
    fig.update_layout(height=340, showlegend=False)
    show(fig, right)

    st.info("A segment is **not automatically high risk**. Compare the evidence: attrition differs between "
            "segments (chi-square p = {:.5f}), but risk flags and actual attrition do not always agree - "
            "see the report for the limitations.".format(extra["chi2"]["p_value"]))

# ======================= DEPARTMENTS =======================
with tab_dept:
    st.subheader("Department-wise analysis")
    dsum = (df.groupby("Department")
              .agg(Employees=("EmployeeID", "size"), Avg_Income=("MonthlyIncome", "mean"),
                   Avg_Satisfaction=("JobSatisfaction", "mean"), Avg_Performance=("PerformanceRating", "mean"),
                   OverTime_pct=("OverTime", lambda s: (s == "Yes").mean() * 100),
                   Attrition_pct=("Attrition", lambda s: (s == "Yes").mean() * 100))
              .round(2).reset_index())
    left, right = st.columns(2)
    fig = px.bar(dsum, x="Department", y="Attrition_pct", title="Attrition rate by department", text_auto=".1f",
                 color_discrete_sequence=["#d1495b"])
    fig.update_layout(height=340, yaxis_title="Attrition rate (%)")
    show(fig, left)
    fig = px.bar(dsum, x="Department", y="OverTime_pct", title="Overtime share by department", text_auto=".1f",
                 color_discrete_sequence=["#e9a23b"])
    fig.update_layout(height=340, yaxis_title="Employees working overtime (%)")
    show(fig, right)

    fig = px.box(df, x="Department", y="MonthlyIncome", color="Department", title="Monthly income by department",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=360, showlegend=False)
    show(fig, st)
    show_df(dsum.set_index("Department"))
    small = dsum[dsum["Employees"] < 100]["Department"].tolist()
    if small:
        st.caption("Caution: " + ", ".join(small) + " has fewer than 100 employees in the current selection, "
                   "so its percentages can change a lot from small differences.")

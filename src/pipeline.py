"""
Core analysis pipeline for Employee Workforce Segmentation.

Used by: the notebooks, the Streamlit dashboard and the report builder,
so that every deliverable shows exactly the same numbers.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

RANDOM_STATE = 42

# Columns used for clustering. Attrition is deliberately NOT used,
# so that we can check afterwards whether the clusters line up with it.
NUMERIC_FEATURES = ["Age", "MonthlyIncome", "YearsAtCompany", "JobSatisfaction",
                    "PerformanceRating", "WorkLifeBalance", "JobInvolvement",
                    "YearsSinceLastPromotion"]
BINARY_FEATURES = ["OverTime", "Gender"]          # encoded to 0/1
CATEGORICAL_FEATURES = ["Department"]             # one-hot encoded
ID_COLUMNS = ["EmployeeID"]                       # never used for clustering


def load_data(path="data/employee_dataset.csv"):
    return pd.read_csv(path)


def clean_data(df):
    """Remove duplicates and fill missing values (median for numbers)."""
    df = df.drop_duplicates().reset_index(drop=True)
    for col in NUMERIC_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def build_features(df):
    """Encode categories and scale numbers. Returns (X_scaled DataFrame, scaler)."""
    X = df[NUMERIC_FEATURES].copy()
    X["OverTime"] = (df["OverTime"] == "Yes").astype(int)
    X["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    dept = pd.get_dummies(df["Department"], prefix="Dept").astype(int)
    X = pd.concat([X, dept], axis=1)

    # Only the real numeric columns are scaled with StandardScaler;
    # 0/1 columns are left as they are.
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[NUMERIC_FEATURES] = scaler.fit_transform(X[NUMERIC_FEATURES])
    return X_scaled, scaler


def kmeans_scan(X, k_range=range(2, 11)):
    """Inertia (elbow) and silhouette for each K."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({"K": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def fit_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    return km, km.labels_


def fit_hierarchical(X, k):
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward")  # ward uses Euclidean
    return ag, ag.fit_predict(X)


def run_pca(X):
    pca = PCA(random_state=RANDOM_STATE).fit(X)
    return pca


def profile_clusters(df, label_col):
    """Business summary table for each cluster."""
    g = df.groupby(label_col)
    out = pd.DataFrame({
        "Employees": g.size(),
        "Share_%": (g.size() / len(df) * 100).round(1),
        "Avg_Age": g["Age"].mean().round(1),
        "Avg_MonthlyIncome": g["MonthlyIncome"].mean().round(0),
        "Avg_YearsAtCompany": g["YearsAtCompany"].mean().round(1),
        "Avg_JobSatisfaction": g["JobSatisfaction"].mean().round(2),
        "Avg_WorkLifeBalance": g["WorkLifeBalance"].mean().round(2),
        "Avg_JobInvolvement": g["JobInvolvement"].mean().round(2),
        "Avg_PerformanceRating": g["PerformanceRating"].mean().round(2),
        "Avg_YrsSincePromo": g["YearsSinceLastPromotion"].mean().round(1),
        "OverTime_%": (g["OverTime"].apply(lambda s: (s == "Yes").mean()) * 100).round(1),
        "Attrition_%": (g["Attrition"].apply(lambda s: (s == "Yes").mean()) * 100).round(1),
    })
    return out


# ---------------------------------------------------------------------------
# Naming clusters (rule based, decided from the data, not from label numbers)
# ---------------------------------------------------------------------------
def name_clusters(df, label_col, profile):
    """Give each cluster a business name ONLY if the numbers support it."""
    overall_perf = df["PerformanceRating"].mean()
    names = {}
    remaining = [int(i) for i in profile.index]

    # 1) clearly higher performance than the rest of the company
    top = profile["Avg_PerformanceRating"].idxmax()
    if profile.loc[top, "Avg_PerformanceRating"] - overall_perf >= 0.3:
        names[int(top)] = "High-Performing Employees"
        remaining.remove(top)

    # 2) longest tenure + highest income -> experienced group
    if remaining:
        exp = profile.loc[remaining, "Avg_YearsAtCompany"].idxmax()
        names[int(exp)] = "Experienced & Established Employees"
        remaining.remove(exp)

    # 3) the youngest / shortest tenure group -> early career
    if remaining:
        early = profile.loc[remaining, "Avg_YearsAtCompany"].idxmin()
        names[int(early)] = "Early-Career Segment"
        remaining.remove(early)

    for c in remaining:                       # anything left
        names[int(c)] = f"Segment {c}"
    return names


# ---------------------------------------------------------------------------
# Retention risk: transparent rule-based indicator count
# ---------------------------------------------------------------------------
RISK_RULES = {
    "Works overtime": lambda d: d["OverTime"] == "Yes",
    "Low job satisfaction (1-2)": lambda d: d["JobSatisfaction"] <= 2,
    "Low work-life balance (1-2)": lambda d: d["WorkLifeBalance"] <= 2,
    "Low involvement (1-2)": lambda d: d["JobInvolvement"] <= 2,
    "Short tenure (< 2 yrs)": lambda d: d["YearsAtCompany"] < 2,
    "No promotion for 5+ yrs": lambda d: d["YearsSinceLastPromotion"] >= 5,
}


def add_risk_indicators(df):
    """Adds RiskFlags (0-6) and RiskGroup (Low / Medium / High)."""
    df = df.copy()
    flags = pd.DataFrame({name: rule(df).astype(int) for name, rule in RISK_RULES.items()})
    df["RiskFlags"] = flags.sum(axis=1)
    df["RiskGroup"] = pd.cut(df["RiskFlags"], bins=[-1, 1, 2, 6],
                             labels=["Low (0-1 flags)", "Medium (2 flags)", "High (3+ flags)"])
    return df, flags


def attrition_chi2(df, label_col):
    """Chi-square test: is attrition really different between clusters?"""
    from scipy.stats import chi2_contingency
    table = pd.crosstab(df[label_col], df["Attrition"])
    chi2, p, dof, _ = chi2_contingency(table)
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof)}


# ---------------------------------------------------------------------------
# One-call helper used by the Streamlit dashboard
# ---------------------------------------------------------------------------
def build_dashboard_data(path="data/employee_dataset.csv", k=3):
    """Runs the whole analysis and returns everything the dashboard needs."""
    df = clean_data(load_data(path))
    X, _ = build_features(df)

    km, km_labels = fit_kmeans(X, k)
    df["KMeans_Cluster"] = km_labels
    profile = profile_clusters(df, "KMeans_Cluster")
    names = name_clusters(df, "KMeans_Cluster", profile)
    profile["Segment_Name"] = profile.index.map(names)
    df["Segment"] = df["KMeans_Cluster"].map(names)

    _, hc_labels = fit_hierarchical(X, k)
    df["Hier_Cluster"] = hc_labels
    hprofile = profile_clusters(df, "Hier_Cluster")
    hnames = name_clusters(df, "Hier_Cluster", hprofile)
    hprofile["Segment_Name"] = hprofile.index.map(hnames)
    df["Hier_Segment"] = df["Hier_Cluster"].map(hnames)

    pca_full = run_pca(X)
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca2.fit_transform(X)
    df["PC1"], df["PC2"] = coords[:, 0], coords[:, 1]

    df, flags = add_risk_indicators(df)
    df["RiskGroup"] = df["RiskGroup"].astype(str)
    df["PerfGroup"] = df["PerformanceRating"].map(
        lambda r: "High (rating 4)" if r >= 4 else ("Average (rating 3)" if r == 3 else "Low (rating 1-2)"))

    extra = {
        "scan": kmeans_scan(X),
        "pca_ev": pca_full.explained_variance_ratio_,
        "pca2_ev": pca2.explained_variance_ratio_,
        "sil_km": float(silhouette_score(X, km_labels)),
        "sil_hc": float(silhouette_score(X, hc_labels)),
        "ari": float(adjusted_rand_score(km_labels, hc_labels)),
        "chi2": attrition_chi2(df, "KMeans_Cluster"),
        "flag_share": (flags.mean() * 100).round(1),
    }
    return df, profile, hprofile, extra

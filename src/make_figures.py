"""
Generates every figure (PNG) and result table (CSV/JSON) used in the reports.
Run from the project root:   python src/make_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import *  # noqa

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
K_FINAL = 3


def save(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png", dpi=130)
    plt.close()


# ------------------------------------------------------------------ data
raw = load_data()
df = clean_data(raw)
X, scaler = build_features(df)

# ------------------------------------------------------------------ EDA
plt.figure(figsize=(7, 4))
order = df["Department"].value_counts().index
sns.countplot(data=df, y="Department", order=order, color="#2a6f97")
plt.title("Employees by Department"); plt.xlabel("Number of employees"); plt.ylabel("Department")
save("eda_department")

plt.figure(figsize=(7, 4))
sns.histplot(df["Age"], bins=20, kde=True, color="#2a6f97")
plt.title("Age Distribution"); plt.xlabel("Age (years)"); plt.ylabel("Employees")
save("eda_age")

plt.figure(figsize=(7, 4))
sns.histplot(df["MonthlyIncome"], bins=30, kde=True, color="#468faf")
plt.title("Monthly Income Distribution"); plt.xlabel("Monthly income"); plt.ylabel("Employees")
save("eda_income")

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="PerformanceRating", color="#2a6f97")
plt.title("Performance Rating Distribution"); plt.xlabel("Performance rating (1-4)"); plt.ylabel("Employees")
save("eda_performance")

plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Attrition", hue="Attrition", palette={"No": "#2a6f97", "Yes": "#d1495b"}, legend=False)
plt.title("Attrition Distribution"); plt.xlabel("Left the company?"); plt.ylabel("Employees")
save("eda_attrition")

plt.figure(figsize=(7, 4))
sat = pd.crosstab(df["JobSatisfaction"], df["Attrition"], normalize="index")["Yes"] * 100
sns.barplot(x=sat.index, y=sat.values, color="#2a6f97")
plt.title("Attrition Rate by Job Satisfaction"); plt.xlabel("Job satisfaction (1=low, 4=high)")
plt.ylabel("Attrition rate (%)")
save("eda_job_satisfaction")

plt.figure(figsize=(6, 4))
ot = pd.crosstab(df["OverTime"], df["Attrition"], normalize="index")["Yes"] * 100
sns.barplot(x=ot.index, y=ot.values, hue=ot.index, palette={"No": "#2a6f97", "Yes": "#d1495b"}, legend=False)
plt.title("Overtime vs Attrition"); plt.xlabel("Works overtime?"); plt.ylabel("Attrition rate (%)")
save("eda_overtime_attrition")

plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="YearsAtCompany", hue="Attrition", bins=20, multiple="stack",
             palette={"No": "#2a6f97", "Yes": "#d1495b"})
plt.title("Years at Company (split by Attrition)"); plt.xlabel("Years at company"); plt.ylabel("Employees")
save("eda_years_at_company")

plt.figure(figsize=(9, 7))
num_cols = NUMERIC_FEATURES.copy()
corr_df = df[num_cols].copy()
corr_df["OverTime"] = (df["OverTime"] == "Yes").astype(int)
corr_df["Attrition"] = (df["Attrition"] == "Yes").astype(int)
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, annot_kws={"size": 7})
plt.title("Correlation Heatmap"); save("eda_correlation")

# ------------------------------------------------------------------ K-Means
scan = kmeans_scan(X)
scan.to_csv(f"{FIG}/kmeans_scan.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(scan.K, scan.Inertia, "o-", color="#2a6f97")
ax[0].axvline(K_FINAL, ls="--", color="#d1495b", label=f"Chosen K = {K_FINAL}")
ax[0].set_title("Elbow Method"); ax[0].set_xlabel("Number of clusters (K)"); ax[0].set_ylabel("Inertia (WCSS)"); ax[0].legend()
ax[1].plot(scan.K, scan.Silhouette, "o-", color="#468faf")
ax[1].axvline(K_FINAL, ls="--", color="#d1495b", label=f"Chosen K = {K_FINAL}")
ax[1].set_title("Silhouette Score by K"); ax[1].set_xlabel("Number of clusters (K)"); ax[1].set_ylabel("Silhouette score"); ax[1].legend()
save("kmeans_elbow_silhouette")

km, km_labels = fit_kmeans(X, K_FINAL)
df["KMeans_Cluster"] = km_labels

# ------------------------------------------------------------------ Hierarchical
Z = linkage(X.values, method="ward")
plt.figure(figsize=(10, 5))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8, show_contracted=True)
cut = Z[-(K_FINAL - 1), 2] - 1e-6
plt.axhline(cut, color="#d1495b", ls="--", label=f"Cut line -> {K_FINAL} clusters")
plt.title("Dendrogram (Ward linkage, last 30 merges)")
plt.xlabel("Cluster (number of employees in brackets)"); plt.ylabel("Ward distance"); plt.legend()
save("hier_dendrogram")

ag, hc_labels = fit_hierarchical(X, K_FINAL)
df["Hier_Cluster"] = hc_labels

# ------------------------------------------------------------------ PCA
pca = run_pca(X)
ev = pca.explained_variance_ratio_
cum = ev.cumsum()
pd.DataFrame({"PC": [f"PC{i+1}" for i in range(len(ev))], "ExplainedVariance": ev,
              "CumulativeVariance": cum}).to_csv(f"{FIG}/pca_variance.csv", index=False)
n80 = int(np.argmax(cum >= 0.80) + 1)
n90 = int(np.argmax(cum >= 0.90) + 1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(range(1, len(ev) + 1), ev, "o-", color="#2a6f97")
ax[0].set_title("Scree Plot"); ax[0].set_xlabel("Principal component"); ax[0].set_ylabel("Explained variance ratio")
ax[1].plot(range(1, len(ev) + 1), cum, "o-", color="#468faf")
ax[1].axhline(0.80, ls="--", color="#d1495b", label="80% threshold")
ax[1].axhline(0.90, ls=":", color="#6a994e", label="90% threshold")
ax[1].set_title("Cumulative Explained Variance"); ax[1].set_xlabel("Number of components")
ax[1].set_ylabel("Cumulative variance"); ax[1].legend()
save("pca_scree")

from sklearn.decomposition import PCA as _PCA
pca2 = _PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca2.fit_transform(X)
df["PC1"], df["PC2"] = coords[:, 0], coords[:, 1]

# loadings (which features build PC1 / PC2)
loadings = pd.DataFrame(pca2.components_.T, index=X.columns, columns=["PC1", "PC2"]).round(3)
loadings.to_csv(f"{FIG}/pca_loadings.csv")

profile = profile_clusters(df, "KMeans_Cluster")
names = name_clusters(df, "KMeans_Cluster", profile)
df["Segment"] = df["KMeans_Cluster"].map(names)
profile["Segment_Name"] = profile.index.map(names)
profile.to_csv(f"{FIG}/cluster_profile_kmeans.csv")
hprofile = profile_clusters(df, "Hier_Cluster")
hprofile.to_csv(f"{FIG}/cluster_profile_hier.csv")

for col, fname, title in [("Segment", "pca_kmeans_scatter", "K-Means Segments in PCA Space"),
                          ("Hier_Cluster", "pca_hier_scatter", "Hierarchical Clusters in PCA Space")]:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="PC1", y="PC2", hue=col, palette="Set2", s=22, alpha=0.8)
    plt.title(title)
    plt.xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% variance)")
    plt.ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% variance)")
    plt.legend(title="Cluster", fontsize=8)
    save(fname)

# ------------------------------------------------------------------ Segmentation analysis
# cluster profile heatmap (z-scores of the averages)
heat_cols = ["Avg_Age", "Avg_MonthlyIncome", "Avg_YearsAtCompany", "Avg_JobSatisfaction",
             "Avg_WorkLifeBalance", "Avg_PerformanceRating", "Avg_YrsSincePromo", "OverTime_%", "Attrition_%"]
hm = profile[heat_cols]
hm_z = (hm - hm.mean()) / hm.std(ddof=0)
plt.figure(figsize=(13, 4))
sns.heatmap(hm_z.set_index(profile["Segment_Name"]), annot=hm.set_index(profile["Segment_Name"]).values,
            fmt=".1f", cmap="RdBu_r", center=0, annot_kws={"size": 9}, cbar_kws={"label": "Relative to other clusters"})
plt.title("Cluster Profile (numbers = real averages, colour = relative level)")
plt.ylabel(""); plt.xticks(rotation=30, ha="right")
save("cluster_profile_heatmap")

dept_mix = pd.crosstab(df["Segment"], df["Department"], normalize="index") * 100
dept_mix.round(1).to_csv(f"{FIG}/dept_mix_by_segment.csv")
dept_mix.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
plt.title("Department Mix inside each Segment"); plt.ylabel("% of segment"); plt.xlabel("Segment")
plt.xticks(rotation=15); plt.legend(title="Department", fontsize=8)
save("dept_mix_by_segment")

dept_summary = df.groupby("Department").agg(
    Employees=("EmployeeID", "size"), Avg_Age=("Age", "mean"), Avg_Income=("MonthlyIncome", "mean"),
    Avg_Satisfaction=("JobSatisfaction", "mean"), Avg_Performance=("PerformanceRating", "mean"),
    OverTime_pct=("OverTime", lambda s: (s == "Yes").mean() * 100),
    Attrition_pct=("Attrition", lambda s: (s == "Yes").mean() * 100)).round(2)
dept_summary.to_csv(f"{FIG}/department_summary.csv")

df, flags = add_risk_indicators(df)
risk_tab = df.groupby("RiskGroup", observed=True).agg(
    Employees=("EmployeeID", "size"),
    Attrition_pct=("Attrition", lambda s: (s == "Yes").mean() * 100)).round(1)
risk_tab.to_csv(f"{FIG}/risk_group_summary.csv")
risk_by_seg = (pd.crosstab(df["Segment"], df["RiskGroup"], normalize="index") * 100).round(1)
risk_by_seg.to_csv(f"{FIG}/risk_by_segment.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.barplot(x=risk_tab.index.astype(str), y=risk_tab["Attrition_pct"], color="#d1495b", ax=ax[0])
ax[0].set_title("Historical Attrition by Risk-Flag Group"); ax[0].set_xlabel("Risk group (count of risk flags)")
ax[0].set_ylabel("Attrition rate (%)")
risk_by_seg.plot(kind="bar", stacked=True, ax=ax[1], color=["#6a994e", "#f2c14e", "#d1495b"])
ax[1].set_title("Risk-Flag Groups inside each Segment"); ax[1].set_ylabel("% of segment"); ax[1].set_xlabel("Segment")
ax[1].tick_params(axis="x", rotation=15); ax[1].legend(title="Risk group", fontsize=8)
save("retention_risk")

# ------------------------------------------------------------------ results.json
sil_km = float(silhouette_score(X, km_labels))
sil_hc = float(silhouette_score(X, hc_labels))
ari = float(adjusted_rand_score(km_labels, hc_labels))
chi = attrition_chi2(df, "KMeans_Cluster")
results = {
    "n_raw_rows": int(len(raw)), "n_duplicates": int(raw.duplicated().sum()),
    "n_rows_clean": int(len(df)),
    "missing_before": {k: int(v) for k, v in raw.isna().sum().items() if v > 0},
    "n_features": int(X.shape[1]), "feature_names": list(X.columns),
    "overall_attrition_pct": round(float((df.Attrition == "Yes").mean() * 100), 1),
    "k_final": K_FINAL, "silhouette_kmeans": round(sil_km, 3), "silhouette_hier": round(sil_hc, 3),
    "ari_kmeans_vs_hier": round(ari, 3), "chi2_attrition": chi,
    "pca_explained": [round(float(x), 4) for x in ev], "pca_cumulative": [round(float(x), 4) for x in cum],
    "pca_n_for_80": n80, "pca_n_for_90": n90,
    "pca2_variance": round(float(pca2.explained_variance_ratio_.sum()), 4),
    "cluster_names": {str(k): v for k, v in names.items()},
}
json.dump(results, open(f"{FIG}/results.json", "w"), indent=2)

# save the final labelled dataset (useful for dashboard + submission)
df.drop(columns=["RiskGroup"]).assign(RiskGroup=df["RiskGroup"].astype(str)).to_csv(
    "data/employee_clustered.csv", index=False)
print(json.dumps(results, indent=2))
print(profile.T)
print(dept_summary)
print(risk_tab); print(risk_by_seg)
print(loadings)

# Employee Workforce Segmentation

Segmenting employees with **K-Means**, **Hierarchical Clustering** and **PCA**, and analysing high-risk clusters,
department-level patterns, performance groups and retention risk. ADSP Unit 4 assignment.

> ## Data disclosure
> `data/employee_dataset.csv` is **synthetic (computer-generated)** by `src/generate_synthetic_data.py`.
> It copies the column structure of the public *IBM HR Analytics Employee Attrition & Performance*
> dataset (search for that name on Kaggle). All results describe this synthetic data and are **not** findings about real employees.
> To use real data, replace the CSV with the Kaggle file (see "Using a real dataset" below).

## Project structure

```
Employee-Workforce-Segmentation/
├── data/
│   ├── employee_dataset.csv          # input data (synthetic)
│   └── employee_clustered.csv        # output: data + cluster labels, PCA coordinates, risk groups
├── notebooks/
│   ├── 01_EDA.ipynb                  # preprocessing + exploratory analysis
│   ├── 02_KMeans_Clustering.ipynb    # elbow, silhouette, final model, cluster profiles
│   ├── 03_Hierarchical_Clustering.ipynb  # dendrogram, comparison with K-Means
│   └── 04_PCA_Analysis.ipynb         # PCA + workforce segmentation analysis
├── dashboard/
│   └── app.py                        # Streamlit + Plotly dashboard
├── reports/
│   ├── Employee_Segmentation_Report.pdf
│   └── PCA_Summary.pdf
├── src/
│   ├── pipeline.py                   # shared functions (cleaning, scaling, clustering, profiling)
│   ├── generate_synthetic_data.py    # creates the synthetic dataset
│   └── make_figures.py               # regenerates all figures/ and result tables
├── figures/                          # PNG charts and CSV result tables
├── requirements.txt
└── README.md
```

## How to run

Requires Python 3.10 or newer (developed and tested on Python 3.12).

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install the libraries
pip install -r requirements.txt

# 3. launch the dashboard (run from the project root folder)
streamlit run dashboard/app.py

# 4. open the notebooks
jupyter notebook notebooks/
```

Optional: `python src/make_figures.py` regenerates every chart in `figures/` and `data/employee_clustered.csv`.

## Method in short

| Step | What was done |
|---|---|
| Preprocessing | 5 duplicates removed; 21 missing values filled with the median; OverTime/Gender encoded 0/1; Department one-hot encoded; 8 numeric columns scaled with `StandardScaler`; `EmployeeID` and `Attrition` kept out of the clustering features |
| K-Means | Elbow + silhouette for K = 2..10; **K = 3** chosen (highest silhouette, 0.187) |
| Hierarchical | Ward linkage + Euclidean distance; dendrogram cut at 3 clusters; silhouette 0.188; Adjusted Rand Index with K-Means 0.60 |
| PCA | PC1 = 28.8 %, PC2 = 11.9 % of variance; 6 components needed for 80 %; PC1 = seniority axis, PC2 = performance-vs-satisfaction axis |

## Main findings (on the synthetic data)

| Segment | Employees | Avg age | Avg income | Avg tenure | Avg performance | Attrition |
|---|---|---|---|---|---|---|
| Early-Career Segment | 867 (59 %) | 33.1 | 6,861 | 3.9 yrs | 2.97 | **19.1 %** |
| Experienced & Established Employees | 412 (28 %) | 45.1 | 10,681 | 12.2 yrs | 3.01 | **9.5 %** |
| High-Performing Employees | 191 (13 %) | 36.2 | 8,053 | 5.6 yrs | 4.00 | 15.2 % |

* Overtime workers left at 28.2 % versus 11.4 % for the rest.
* A transparent 6-flag retention-risk score separates attrition well: 11.7 % (0-1 flags) -> 18.5 % (2 flags) -> 23.6 % (3+ flags).
* A cluster is **not** automatically "high risk": the Experienced segment has the most risk flags but the lowest actual attrition.
* Department barely changes the segment mix; HR has only 67 employees so its figures are unstable.

**Limitations:** silhouette is low (about 0.19), so clusters overlap; attrition differences are associations, not
causes; the data is synthetic. See `reports/Employee_Segmentation_Report.pdf` for the full analysis.

![PCA segments](figures/pca_kmeans_scatter.png)

## Using a real dataset

1. Download the *IBM HR Analytics Employee Attrition & Performance* CSV from Kaggle.
2. Rename the file to `employee_dataset.csv` and put it in `data/`, replacing the synthetic file.
3. Add an `EmployeeID` column if missing: in the real file use `EmployeeNumber` (rename it to `EmployeeID`).
4. In `dashboard/app.py` set `SYNTHETIC_DATA = False`.
5. Re-run `python src/make_figures.py`, then re-run the notebooks. Numbers in the notebook text and the PDF reports
   describe the synthetic data and will need to be rewritten for the new results.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter.

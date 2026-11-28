"""
Synthetic Employee HR dataset generator.

IMPORTANT: The data created here is SYNTHETIC (computer generated).
It is NOT real employee data. Column names follow the public
IBM HR Analytics Employee Attrition dataset so that you can replace
data/employee_dataset.csv with the real Kaggle file without changing code.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)   # fixed seed -> same data every run
N = 1470                          # same size as the IBM HR dataset

# ---- 1. Basic profile ----
age = np.clip(rng.normal(37, 9, N).round(), 18, 60).astype(int)
gender = rng.choice(["Male", "Female"], N, p=[0.58, 0.42])
department = rng.choice(["Research & Development", "Sales", "Human Resources"],
                        N, p=[0.65, 0.30, 0.05])

roles = {
    "Research & Development": ["Research Scientist", "Laboratory Technician",
                               "Manufacturing Director", "Healthcare Representative",
                               "Research Director"],
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Human Resources": ["Human Resources", "Manager"],
}
job_role = np.array([rng.choice(roles[d]) for d in department])

# ---- 2. Career related ----
total_years = np.clip(age - 18 - rng.integers(0, 6, N), 0, 40)
years_at_company = np.clip((total_years * rng.beta(1.6, 2.4, N)).round(), 0, 40).astype(int)
years_since_promo = np.clip((years_at_company * rng.beta(1.2, 2.2, N)).round(), 0, 15).astype(int)

# ---- 3. Income depends on experience and role level ----
senior = np.isin(job_role, ["Manager", "Research Director", "Manufacturing Director"])
income = 2200 + total_years * 230 + senior * 5500 + rng.normal(0, 900, N)
income = np.clip(income, 1009, 19999).round().astype(int)

# ---- 4. Survey style (1-4) features ----
job_sat = rng.choice([1, 2, 3, 4], N, p=[0.19, 0.19, 0.31, 0.31])
wlb = rng.choice([1, 2, 3, 4], N, p=[0.05, 0.23, 0.61, 0.11])
involvement = rng.choice([1, 2, 3, 4], N, p=[0.05, 0.26, 0.59, 0.10])
performance = rng.choice([1, 2, 3, 4], N, p=[0.00, 0.02, 0.83, 0.15])
overtime = rng.choice(["Yes", "No"], N, p=[0.28, 0.72])

# ---- 5. Attrition: built from a risk score (risk factors raise the chance) ----
z = (-1.5
     + 1.1 * (overtime == "Yes")
     + 0.55 * (job_sat == 1) + 0.25 * (job_sat == 2)
     + 0.45 * (wlb == 1)
     + 0.35 * (involvement == 1)
     - 0.045 * years_at_company
     - 0.00006 * income
     + 0.06 * years_since_promo
     + 0.25 * (age < 28))
prob = 1 / (1 + np.exp(-z))
attrition = np.where(rng.random(N) < prob, "Yes", "No")

# ---- 6. Missing values in a few columns (to practise preprocessing) ----
income_series = pd.Series(income, dtype="float")
income_series[rng.choice(N, 12, replace=False)] = np.nan
sat_series = pd.Series(job_sat, dtype="float")
sat_series[rng.choice(N, 9, replace=False)] = np.nan

df = pd.DataFrame({
    "EmployeeID": np.arange(1001, 1001 + N),
    "Age": age, "Gender": gender, "Department": department, "JobRole": job_role,
    "MonthlyIncome": income_series, "YearsAtCompany": years_at_company,
    "JobSatisfaction": sat_series, "PerformanceRating": performance,
    "WorkLifeBalance": wlb, "OverTime": overtime, "JobInvolvement": involvement,
    "YearsSinceLastPromotion": years_since_promo, "Attrition": attrition,
})

# 5 duplicate rows to practise duplicate handling
df = pd.concat([df, df.sample(5, random_state=1)], ignore_index=True)

if __name__ == "__main__":
    df.to_csv("data/employee_dataset.csv", index=False)
    print("Saved data/employee_dataset.csv", df.shape)
    print("Attrition rate:", (df.Attrition == "Yes").mean().round(3))

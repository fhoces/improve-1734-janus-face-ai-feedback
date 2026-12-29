"""Steps of Tong, Jia, Luo and Fang (2021), Strategic Management Journal 42(9), from the company's records to the
deployment effect (Section 4.2) and the disclosure effect (Section 4.3). Written from the paper by the census project.
Never run on the authors' data, which are private."""
import json
import numpy as np
import pandas as pd
from scipy import stats

EMP_COLS = ["employee_id", "group", "age", "education", "prior_call_center", "tenure_months", "pre_manager_id"]
DAY_COLS = ["employee_id", "date", "amount"]


def load_settings(path):
    with open(path) as f:
        return json.load(f)


def read_inputs(folder, s):
    import os
    paths = {k: os.path.join(folder, s[k]) for k in ("employee_file", "daily_file")}
    for k, p in paths.items():
        if not os.path.exists(p):
            raise SystemExit(f"STOP: input missing: {s[k]} in the inputs folder")
    emp = pd.read_csv(paths["employee_file"])
    day = pd.read_csv(paths["daily_file"], parse_dates=["date"])
    for cols, df, name in ((EMP_COLS, emp, "employee file"), (DAY_COLS, day, "daily file")):
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise SystemExit(f"STOP: {name} lacks columns {miss}")
    if emp["employee_id"].duplicated().any():
        raise SystemExit("STOP: an employee appears twice in the employee file")
    rep = int(day.duplicated(["employee_id", "date"]).sum())
    if rep:
        raise SystemExit(f"STOP: {rep} rows repeat an employee and a day; the steps expect one row per employee and day "
                         "(several payments a day would first need a sum per day)")
    return emp, day


def employee_averages(day, s):
    """Steps 1 and 2: average daily collection amount per employee, in the experiment window and in the prior month."""
    start = pd.Timestamp(s["experiment_start"])
    end = start + pd.Timedelta(days=s["experiment_days"])
    pstart = start - pd.Timedelta(days=s["prior_days"])
    d = day.copy()
    if s["blank_amount"] == "zero":
        d["amount"] = d["amount"].fillna(0.0)
    elif s["blank_amount"] != "drop":
        raise SystemExit("STOP: blank_amount must be drop or zero")
    d = d.dropna(subset=["amount"])
    exp = d[(d["date"] >= start) & (d["date"] < end)]
    pri = d[(d["date"] >= pstart) & (d["date"] < start)]
    out = pd.DataFrame({
        "job_performance": exp.groupby("employee_id")["amount"].mean(),
        "prior_job_performance": pri.groupby("employee_id")["amount"].mean(),
        "days_experiment": exp.groupby("employee_id")["amount"].size(),
        "days_prior": pri.groupby("employee_id")["amount"].size(),
    })
    out.index.name = "employee_id"
    return out.reset_index()


def build_panel(emp, day, s):
    """One row per employee: attributes joined by employee id, the two treatment dummies."""
    avg = employee_averages(day, s)
    panel = emp.merge(avg, on="employee_id", how="left", validate="one_to_one")
    lost = panel["job_performance"].isna().sum()
    if lost:
        raise SystemExit(f"STOP: {lost} employees have no record in the experiment window")
    lost = panel["prior_job_performance"].isna().sum()
    if lost:
        raise SystemExit(f"STOP: {lost} employees have no record in the month before the experiment")
    panel["ai_generated"] = panel["group"].isin(s["deployment_groups"]).astype(int)
    panel["disclosed_ai"] = panel["group"].isin(s["disclosure_groups"]).astype(int)
    return panel


def pooled_means(group_means, group_sizes, groups_a, groups_b, pooling="employees"):
    """Step 3 on group means and sizes (dicts keyed by group): pooled mean of groups_a and of groups_b, and the percent."""
    def pool(gs):
        if pooling == "employees":
            return sum(group_means[g] * group_sizes[g] for g in gs) / sum(group_sizes[g] for g in gs)
        if pooling == "group_means":
            return sum(group_means[g] for g in gs) / len(gs)
        raise SystemExit("STOP: pooling must be employees or group_means")
    a, b = pool(groups_a), pool(groups_b)
    return a, b, 100.0 * (a / b - 1.0)


def group_table(panel):
    g = panel.groupby("group")["job_performance"]
    return g.mean().to_dict(), g.size().to_dict()


def effects(panel, s):
    m, n = group_table(panel)
    dep = s["deployment_groups"]
    dis = s["disclosure_groups"]
    rest = lambda gs: [g for g in (1, 2, 3, 4) if g not in gs]
    res = {"group_means": m, "group_sizes": n}
    res["deployment"] = pooled_means(m, n, dep, rest(dep), s["pooling"])
    res["disclosure"] = pooled_means(m, n, dis, rest(dis), s["pooling"])
    res["pairs"] = {k: 100.0 * (m[a] / m[b] - 1.0) for k, (a, b) in
                    {"G1_vs_G3": (1, 3), "G2_vs_G4": (2, 4), "G1_vs_G2": (1, 2), "G3_vs_G4": (3, 4)}.items()}
    return res


def ols_robust(y, X, kind="HC1"):
    """OLS with heteroscedasticity-robust standard errors, written out (no package fit)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    if kind == "HC0":
        w = e ** 2
    elif kind == "HC1":
        w = e ** 2 * n / (n - k)
    elif kind == "HC2":
        w = e ** 2 / (1 - h)
    elif kind == "HC3":
        w = e ** 2 / (1 - h) ** 2
    else:
        raise SystemExit("STOP: robust_se must be HC0, HC1, HC2 or HC3")
    V = XtX_inv @ (X.T * w) @ X @ XtX_inv
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), r2, n


def design(panel, treat, with_prior):
    cols = [treat] + (["prior_job_performance"] if with_prior else []) + \
           ["age", "education", "prior_call_center", "tenure_months"]
    X = panel[cols].astype(float)
    mgr = pd.get_dummies(panel["pre_manager_id"].astype(str), prefix="mgr", drop_first=True).astype(float)
    X = pd.concat([X, mgr], axis=1)
    X.insert(0, "const", 1.0)
    return X


def table2(panel, s):
    """Six columns of Table 2: (1) level, (2) log, (3) difference, for each treatment."""
    out = []
    dvs = [("level", panel["job_performance"], True),
           ("log", np.log(panel["job_performance"]), True),
           ("difference", panel["job_performance"] - panel["prior_job_performance"], False)]
    col = 0
    for treat in ("ai_generated", "disclosed_ai"):
        for name, y, with_prior in dvs:
            col += 1
            X = design(panel, treat, with_prior)
            b, se, r2, n = ols_robust(y, X.values, s["robust_se"])
            out.append({"column": col, "treatment": treat, "dependent": name, "coef": b[1], "se": se[1],
                        "r2": r2, "n": n, "n_regressors": X.shape[1]})
    return pd.DataFrame(out)


def randomization_check(panel):
    """Table 1 Panel B: one-way ANOVA across groups, chi-square for prior call-centre work."""
    rows = []
    gs = sorted(panel["group"].unique())
    for v in ("prior_job_performance", "age", "education", "tenure_months"):
        f, p = stats.f_oneway(*[panel.loc[panel["group"] == g, v] for g in gs])
        rows.append({"variable": v, "test": "ANOVA F", "statistic": f, "p_value": p})
    ct = pd.crosstab(panel["group"], panel["prior_call_center"])
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    rows.append({"variable": "prior_call_center", "test": "chi-square", "statistic": chi2, "p_value": p})
    return pd.DataFrame(rows)

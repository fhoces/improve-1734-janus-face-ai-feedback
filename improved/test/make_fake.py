"""Made-up stand-ins for the company's records (never real data). Shapes follow the paper: 265 employees in groups of
64, 69, 66, 66 (Section 3.2); ages 18 to 22, education 1 or 2, prior call-centre work about 7.5 percent, tenure 1 to 7 months,
prior performance around 9,540 (Table 1 Panel A); daily records for the month before and the 30-day experiment month, with a
few blank amounts and a few days outside both windows. The employee file is sorted by manager, the daily file by date, so a join by
row order goes wrong. The generator writes its own per-employee averages to a separate truth file.
usage: python3 test/make_fake.py <inputs folder> <truth file> [seed] [experiment start]"""
import json
import sys
import numpy as np
import pandas as pd

def main():
    out, truth_path = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1734
    start = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2019-06-01")
    rng = np.random.default_rng(seed)
    sizes = {1: 64, 2: 69, 3: 66, 4: 66}
    lift = {1: 1800.0, 2: 2300.0, 3: 400.0, 4: 900.0}   # made-up group lifts, roughly the shape of Table 1 Panel C
    groups = np.concatenate([[g] * n for g, n in sizes.items()])
    rng.shuffle(groups)
    n = len(groups)
    ids = np.array([f"E{x:05d}" for x in rng.choice(np.arange(10000, 99999), n, replace=False)])
    managers = np.array([f"M{k:02d}" for k in range(1, 9)])
    emp = pd.DataFrame({
        "employee_id": ids,
        "group": groups,
        "age": rng.integers(18, 23, n),
        "education": rng.choice([1, 2], n, p=[0.58, 0.42]),
        "prior_call_center": (rng.random(n) < 0.075).astype(int),
        "tenure_months": np.clip(np.round(rng.normal(3.2, 1.3, n)), 1, 7).astype(int),
        "pre_manager_id": rng.choice(managers, n),
    })
    mgr_eff = dict(zip(managers, rng.normal(0, 60, len(managers))))
    prior_mean = np.clip(rng.normal(9540, 1397, n), 6679, 12148)
    exp_mean = prior_mean + np.array([lift[g] for g in groups]) + np.array([mgr_eff[m] for m in emp["pre_manager_id"]]) \
        + 25 * emp["tenure_months"].to_numpy() + rng.normal(0, 120, n)
    rows, truth = [], {}
    pdates = [start - pd.Timedelta(days=30 - d) for d in range(30)]
    edates = [start + pd.Timedelta(days=d) for d in range(30)]
    odates = [start - pd.Timedelta(days=31 + d) for d in range(3)] + [start + pd.Timedelta(days=30 + d) for d in range(3)]
    for i in range(n):
        vals = {}
        for name, dates, mu in (("prior", pdates, prior_mean[i]), ("experiment", edates, exp_mean[i]), ("outside", odates, exp_mean[i] * 1.5)):
            amt = np.round(mu * rng.lognormal(-0.02, 0.2, len(dates)))
            blank = rng.random(len(dates)) < 0.01
            amt = np.where(blank, np.nan, amt)
            vals[name] = amt
            rows += [(ids[i], dt.strftime("%Y-%m-%d"), a) for dt, a in zip(dates, amt)]
        truth[ids[i]] = {"job_performance": float(np.nanmean(vals["experiment"])),
                         "prior_job_performance": float(np.nanmean(vals["prior"])),
                         "job_performance_blank_zero": float(np.nan_to_num(vals["experiment"]).mean()),
                         "group": int(groups[i])}
    day = pd.DataFrame(rows, columns=["employee_id", "date", "amount"]).sort_values(["date", "employee_id"], kind="stable")
    emp.sort_values(["pre_manager_id", "employee_id"]).to_csv(f"{out}/employees.csv", index=False)
    day.to_csv(f"{out}/daily_collections.csv", index=False, float_format="%.0f")
    with open(truth_path, "w") as f:
        json.dump(truth, f)
    print(f"made-up files: {n} employees, {len(day)} daily rows, {int(day['amount'].isna().sum())} blank amounts")

if __name__ == "__main__":
    main()

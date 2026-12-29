"""Checks of the census project's code for Tong, Jia, Luo and Fang (2021). Two kinds:
(a) steps that run on values the paper prints (group means of Section 4.1, group sizes of Section 3.2): the printed targets
    live here only, never in code/;
(b) the whole chain on made-up files (test/make_fake.py), against the generator's own values and an independent fit.
Then four planted errors (P1 to P4), each of which must make at least one check fail.
usage: python3 test/test_all.py [<output folder>]   (writes checks.txt there; default out/)"""
import copy
import os
import sys
import tempfile
import json
import subprocess
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import pipeline as P

# Printed in the paper (targets for the checks of kind a)
PRINTED_MEANS = {1: 11211.891, 2: 11881.887, 3: 9994.130, 4: 10488.515}   # Section 4.1
PRINTED_SIZES = {1: 64, 2: 69, 3: 66, 4: 66}                              # Section 3.2
PRINTED_POOLED_DEP = (11559.483, 10241.332, 12.9)                        # Section 4.2
PRINTED_POOLED_DIS = (10593.643, 11200.683, -5.4)                        # Section 4.3
PRINTED_PAIRS = {(1, 3): 12.2, (2, 4): 13.3, (1, 2): -5.6, (3, 4): -4.7}  # Section 4.1
PRINTED_PRIOR = {1: 9400.578, 2: 9564.986, 3: 9613.742, 4: 9578.530}     # Table 1 Panel B
PRINTED_PANEL_C = {1: 1811.312, 2: 2316.901, 3: 380.388, 4: 909.985}     # Table 1 Panel C


def check(rows, name, ours, target, ok):
    rows.append((name, ours, target, bool(ok)))


def printed_checks(s, pooled=P.pooled_means):
    rows = []
    rest = lambda gs: [g for g in (1, 2, 3, 4) if g not in gs]
    for label, gs, tgt in (("deployment", s["deployment_groups"], PRINTED_POOLED_DEP),
                           ("disclosure", s["disclosure_groups"], PRINTED_POOLED_DIS)):
        a, b, pc = pooled(PRINTED_MEANS, PRINTED_SIZES, gs, rest(gs), s["pooling"])
        check(rows, f"printed: pooled mean, {label}, treated side", round(a, 3), tgt[0], abs(a - tgt[0]) < 0.015)
        check(rows, f"printed: pooled mean, {label}, other side", round(b, 3), tgt[1], abs(b - tgt[1]) < 0.015)
        check(rows, f"printed: percent, {label}", round(pc, 2), tgt[2], round(pc, 1) == tgt[2])
    for (a, b), tgt in PRINTED_PAIRS.items():
        pc = 100 * (PRINTED_MEANS[a] / PRINTED_MEANS[b] - 1)
        check(rows, f"printed: percent, group {a} against group {b}", round(pc, 2), tgt, round(pc, 1) == tgt)
    for g in (1, 2, 3, 4):
        d = PRINTED_MEANS[g] - PRINTED_PRIOR[g]
        check(rows, f"printed: Table 1 Panel C group {g} = experiment mean minus prior mean", round(d, 3), PRINTED_PANEL_C[g],
              abs(d - PRINTED_PANEL_C[g]) < 0.0015)
    return rows


def fake_checks(inp, truth, s, build=P.build_panel, table2=P.table2):
    rows = []
    emp, day = P.read_inputs(inp, s)
    panel = build(emp, day, s)
    t = pd.DataFrame.from_dict(truth, orient="index")
    t.index.name = "employee_id"
    t = t.reset_index()
    m = panel.merge(t, on="employee_id", suffixes=("", "_true"))
    key = "job_performance_blank_zero" if s["blank_amount"] == "zero" else "job_performance_true"
    d1 = float(np.max(np.abs(m["job_performance"] - m[key])))
    check(rows, "made-up: largest gap, employee job performance vs generator", round(d1, 6), 0.0, d1 < 1e-6)
    d2 = float(np.max(np.abs(m["prior_job_performance"] - m["prior_job_performance_true"])))
    check(rows, "made-up: largest gap, employee prior performance vs generator", round(d2, 6), 0.0, d2 < 1e-6)
    check(rows, "made-up: group of each employee vs generator", int((m["group"] != m["group_true"]).sum()), 0,
          (m["group"] == m["group_true"]).all())
    check(rows, "made-up: employees kept", len(panel), 265, len(panel) == 265)
    # truth pooled over employees, from the generator's values only
    tv = t.set_index("employee_id")
    tcol = "job_performance_blank_zero" if s["blank_amount"] == "zero" else "job_performance"
    ai = tv[tv["group"].isin([1, 2])][tcol].mean()
    hu = tv[tv["group"].isin([3, 4])][tcol].mean()
    eff = P.effects(panel, s)
    check(rows, "made-up: deployment percent vs generator", round(eff["deployment"][2], 6), round(100 * (ai / hu - 1), 6),
          abs(eff["deployment"][2] - 100 * (ai / hu - 1)) < 1e-6)
    # independent fit with statsmodels on the generator's values joined by id
    raw = pd.read_csv(os.path.join(inp, s["employee_file"])).merge(t, on="employee_id", suffixes=("", "_true"))
    raw["ai"] = raw["group"].isin([1, 2]).astype(int)
    raw["dis"] = raw["group"].isin([1, 3]).astype(int)
    raw["log_jp"] = np.log(raw["job_performance"])
    raw["diff_jp"] = raw["job_performance"] - raw["prior_job_performance"]
    t2 = table2(panel, s).set_index("column")
    for col, f in ((1, "job_performance ~ ai + prior_job_performance"), (2, "log_jp ~ ai + prior_job_performance"),
                   (3, "diff_jp ~ ai"), (4, "job_performance ~ dis + prior_job_performance"),
                   (5, "log_jp ~ dis + prior_job_performance"), (6, "diff_jp ~ dis")):
        fit = smf.ols(f + " + age + education + prior_call_center + tenure_months + C(pre_manager_id)", raw).fit(cov_type=s["robust_se"])
        name = "ai" if col <= 3 else "dis"
        check(rows, f"made-up: Table 2 col {col} coefficient vs statsmodels", round(t2.loc[col, "coef"], 6), round(fit.params[name], 6),
              abs(t2.loc[col, "coef"] - fit.params[name]) < 1e-6)
        check(rows, f"made-up: Table 2 col {col} robust SE vs statsmodels", round(t2.loc[col, "se"], 6), round(fit.bse[name], 6),
              abs(t2.loc[col, "se"] - fit.bse[name]) < 1e-6)
    return rows


def run_suite(inp, truth, s, **kw):
    return printed_checks(s, kw.get("pooled", P.pooled_means)) + fake_checks(inp, truth, s, kw.get("build", P.build_panel),
                                                                            kw.get("table2", P.table2))


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out")
    os.makedirs(outdir, exist_ok=True)
    s = P.load_settings(os.path.join(ROOT, "code", "settings.json"))
    work = tempfile.mkdtemp()
    truth_path = os.path.join(work, "truth.json")
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), work, truth_path, "1734", s["experiment_start"]],
                   check=True, capture_output=True)
    truth = json.load(open(truth_path))
    lines = []
    base = run_suite(work, truth, s)
    allok = all(r[3] for r in base)
    lines.append("Checks on the default settings")
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}: ours {o}, target {t}" for n, o, t, ok in base]
    # option C2: blanks as zero must still agree with the generator's own zero-filled averages
    s2 = dict(s, blank_amount="zero")
    for z in [r for r in fake_checks(work, truth, s2) if "job performance vs" in r[0] or "deployment percent" in r[0]]:
        lines.append(f"{'PASS' if z[3] else 'FAIL'}  option blank_amount=zero: {z[0]}: ours {z[1]}, target {z[2]}")
        allok = allok and z[3]
    # planted errors
    lines.append("")
    lines.append("Planted errors (each must make at least one check fail)")
    start = pd.Timestamp(s["experiment_start"])
    planted = {
        "P1 wrong filter: prior month taken into the experiment window":
            dict(s=dict(s, experiment_start=(start - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), experiment_days=60)),
        "P2 wrong pooling: groups 1 and 3 against 2 and 4 for the deployment effect":
            dict(s=dict(s, deployment_groups=[1, 3])),
        "P3 wrong aggregation: mean of the two group means":
            dict(s=dict(s, pooling="group_means")),
        "P4 wrong merge key: employee attributes joined by row order":
            dict(s=s, build=lambda emp, day, ss: _row_order_build(emp, day, ss)),
        "P6 wrong regressors: prior performance kept in the difference columns (Table 2 columns 3 and 6)":
            dict(s=s, table2=_prior_in_difference),
    }
    for name, kw in planted.items():
        rows = run_suite(work, truth, kw["s"], build=kw.get("build", P.build_panel), table2=kw.get("table2", P.table2))
        failed = [r[0] for r in rows if not r[3]]
        caught = len(failed) > 0
        allok = allok and caught
        lines.append(f"{'PASS' if caught else 'FAIL'}  {name}: {len(failed)} checks fail, first: {failed[0] if failed else 'none'}")
    # P5: records with several rows for one employee and day (a shape the generator never writes) must stop the run
    split = os.path.join(work, "split")
    os.makedirs(split, exist_ok=True)
    emp0 = pd.read_csv(os.path.join(work, s["employee_file"]))
    day0 = pd.read_csv(os.path.join(work, s["daily_file"]))
    one = day0["employee_id"] == emp0["employee_id"].iloc[0]
    a, b = day0[one].copy(), day0[one].copy()
    a["amount"] = (a["amount"] * 0.6).round()
    b["amount"] = b["amount"] - a["amount"]
    emp0.to_csv(os.path.join(split, s["employee_file"]), index=False)
    pd.concat([day0[~one], a, b]).to_csv(os.path.join(split, s["daily_file"]), index=False, float_format="%.0f")
    try:
        P.read_inputs(split, s)
        stopped = False
    except SystemExit:
        stopped = True
    allok = allok and stopped
    lines.append(f"{'PASS' if stopped else 'FAIL'}  P5 several rows for one employee and day (payments not summed per day): "
                 f"{'the run stops' if stopped else 'the run goes on'}")
    lines.append("")
    lines.append("ALL PASS" if allok else "SOME CHECKS FAILED")
    with open(os.path.join(outdir, "checks.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if allok else 1)


def _row_order_build(emp, day, s):
    avg = P.employee_averages(day, s)
    panel = pd.concat([emp.reset_index(drop=True), avg.drop(columns="employee_id").reset_index(drop=True)], axis=1)
    panel["ai_generated"] = panel["group"].isin(s["deployment_groups"]).astype(int)
    panel["disclosed_ai"] = panel["group"].isin(s["disclosure_groups"]).astype(int)
    return panel


def _prior_in_difference(panel, s):
    real = P.design
    P.design = lambda pn, treat, with_prior: real(pn, treat, True)
    try:
        return P.table2(panel, s)
    finally:
        P.design = real


if __name__ == "__main__":
    main()

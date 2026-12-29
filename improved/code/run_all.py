"""One command: python3 code/run_all.py <inputs folder> [<output folder>]. Runs every step on the employee file and the daily
collection records named in code/settings.json."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 code/run_all.py <inputs folder> [<output folder>]")
    inp = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
    os.makedirs(outdir, exist_ok=True)
    s = P.load_settings(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json"))
    emp, day = P.read_inputs(inp, s)
    panel = P.build_panel(emp, day, s)
    panel.to_csv(os.path.join(outdir, "employee_panel.csv"), index=False)
    eff = P.effects(panel, s)
    t2 = P.table2(panel, s)
    t2.to_csv(os.path.join(outdir, "table2.csv"), index=False)
    rc = P.randomization_check(panel)
    rc.to_csv(os.path.join(outdir, "randomization_check.csv"), index=False)
    lines = [f"employees: {len(panel)}; by group: {eff['group_sizes']}"]
    lines += [f"group {g} mean job performance: {eff['group_means'][g]:.3f}" for g in sorted(eff["group_means"])]
    a, b, pc = eff["deployment"]
    lines.append(f"deployment effect: AI-generated {a:.3f}, human-generated {b:.3f}, percent {pc:.2f}")
    a, b, pc = eff["disclosure"]
    lines.append(f"disclosure effect: disclosed as AI {a:.3f}, disclosed as human {b:.3f}, percent {pc:.2f}")
    lines += [f"{k}: {v:.2f} percent" for k, v in eff["pairs"].items()]
    for r in t2.itertuples():
        lines.append(f"Table 2 col {r.column} ({r.treatment}, {r.dependent}): {r.coef:.3f} (SE {r.se:.3f}), R2 {r.r2:.3f}, N {r.n}")
    with open(os.path.join(outdir, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

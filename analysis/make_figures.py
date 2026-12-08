"""Build the report outputs from results/.

Usage (from the repo root, after experiments/run_all.py):  python analysis/make_figures.py
summary/  <- figures F1-F6 (PDF for the report, PNG for slides) and plain-language CSVs
tables/   <- LaTeX versions of tables T1-T4, ready to paste into the report
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import model                        # noqa: E402
from src.params import FAST, C, D_MAX, N     # noqa: E402
from src.sqp import make_starts              # noqa: E402

RES, FIG, TAB = ROOT / "results", ROOT / "summary", ROOT / "tables"
DP_BENCHMARK_FAST = 25.41   # Bortfeld et al., Sec. 4.2 (dynamic programming)

# Colours: fixed categorical order from a colour-blind-validated palette; grey = reference.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
START_COL = dict(zip(["flat", "rising", "falling", "random", "spike"],
                     [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
START_MARK = dict(zip(START_COL, ["o", "s", "^", "D", "v"]))

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11, "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.bbox": "tight",
})


# ============================================================== helpers
def load():
    return {c: json.loads((RES / f"{c}.json").read_text()) for c in ("fast", "slow")}


def best_sqp(r):
    return min(r["sqp"], key=lambda x: x["Y"])


def best_ga(r):
    return min(r["ga"], key=lambda x: x["Y"])


def save_table(df, name, caption):
    """LaTeX only; the readable CSVs are written by write_summary_csvs."""
    latex = df.to_latex(index=False, float_format="%.4f", caption=caption, label=f"tab:{name}")
    (TAB / f"{name}.tex").write_text(latex)


def save_fig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


# ============================================================== tables
def table_T1(R):
    """Headline results per tumour."""
    rows = []
    for c, r in R.items():
        s, ga, g = best_sqp(r), r["ga"], best_ga(r)
        gY = np.array([x["Y"] for x in ga])
        rows.append([c, "Standard 2 Gy x 30", f"{r['standard']['Y']:.4f}",
                     r["standard"]["oar_bed"], 2.0, np.nan, np.nan])
        if c == "fast":
            rows.append([c, "DP benchmark (paper)", f"{DP_BENCHMARK_FAST:.2f}",
                         np.nan, np.nan, np.nan, np.nan])
        rows.append([c, "SQP (best of 5 starts)", f"{s['Y']:.4f}", s["oar_bed"], s["min_d"],
                     np.mean([x["time_s"] for x in r["sqp"]]),
                     np.mean([x["nfev"] for x in r["sqp"]])])
        rows.append([c, "GA (best of 10 seeds)", f"{g['Y']:.4f}", g["oar_bed"], g["min_d"],
                     np.mean([x["time_s"] for x in ga]),
                     np.mean([x["fitness_calls"] for x in ga])])
        rows.append([c, "GA (mean +/- std, 10 seeds)",
                     f"{gY.mean():.4f} +/- {gY.std(ddof=1):.4f}",
                     np.nan, np.nan, np.nan, np.nan])
    df = pd.DataFrame(rows, columns=["Tumour", "Method", "Y", "Sum BED_O (Gy)", "Min dose (Gy)",
                                     "Mean runtime (s)", "Mean function evals"])
    save_table(df, "T1_headline", "Headline results per tumour. Runtime and function "
               "evaluations are means per run (SQP: over 5 starts; GA: over 10 seeds).")
    return df


def table_T2(R):
    """SQP multistart."""
    rows = []
    for c, r in R.items():
        for x in r["sqp"]:
            rows.append([c, x["start"], x["Y0"], x["Y"], x["nit"], x["nfev"], x["njev"],
                         f"{x['max_dd_to_best']:.1e}", x["message"]])
    df = pd.DataFrame(rows, columns=["Tumour", "Start", "Initial Y", "Final Y", "Iterations",
                                     "nfev", "njev", "Max |d - d_best| (Gy)", "Exit message"])
    save_table(df, "T2_sqp_multistart", "SQP (SLSQP) from five different starting schedules.")
    return df


def table_T3(R):
    """GA over seeds (summary per tumour, plus a per-seed CSV)."""
    rows = []
    for c, r in R.items():
        ga = r["ga"]
        Y = np.array([g["Y"] for g in ga])
        gap = np.array([g["gap_Y"] for g in ga])
        dd = np.array([g["max_dd_to_sqp"] for g in ga])
        rows.append([c, Y.min(), Y.mean(), Y.max(), best_sqp(r)["Y"], gap.min(), gap.mean(),
                     gap.max(), dd.mean(), dd.max(),
                     np.mean([g["time_s"] for g in ga]),
                     np.mean([g["fitness_calls"] for g in ga])])
    df = pd.DataFrame(rows, columns=["Tumour", "Best Y", "Mean Y", "Worst Y", "SQP Y",
                                     "Best gap", "Mean gap", "Worst gap",
                                     "Mean max|d-d_SQP| (Gy)", "Worst max|d-d_SQP| (Gy)",
                                     "Mean runtime (s)", "Mean fitness calls"])
    save_table(df, "T3_ga_seeds", "GA over 10 seeds (pop. 100, 300 generations). "
               "Gap = Y_GA - Y_SQP.")
    return df


def table_T4(R):
    """Constraint satisfaction for every reported schedule."""
    rows = []
    for c, r in R.items():
        st = r["standard"]
        rows.append([c, "Standard 2 Gy x 30", st["oar_bed"] - C, st["min_d"], max(st["d"])])
        rows += [[c, f"SQP, start {x['start']}", x["oar_bed"] - C, x["min_d"], max(x["d"])]
                 for x in r["sqp"]]
        rows += [[c, f"GA, run {x['seed'] + 1}", x["oar_bed"] - C, x["min_d"], max(x["d"])]
                 for x in r["ga"]]
    df = pd.DataFrame(rows, columns=["Tumour", "Schedule", "Sum BED_O - c (Gy)", "Min dose (Gy)",
                                     "Max dose (Gy)"])
    df["Sum BED_O - c (Gy)"] = df["Sum BED_O - c (Gy)"].map(lambda v: f"{v:.1e}")
    save_table(df, "T4_constraints", "Constraint satisfaction for every reported schedule "
               f"(feasible: Sum BED_O - c <= 0 and 0 <= dose <= {D_MAX:g} Gy every day).")
    return df


# ============================================================== figures
def fig_F1(R):
    """Optimal dose schedules, one panel per tumour."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    days = np.arange(N) + 1   # day 1..30 (report index k = day - 1)
    for ax, (c, title) in zip(axes, [("fast", "Fast-growing tumour"),
                                     ("slow", "Slow-growing tumour")]):
        r = R[c]
        ax.plot(days, r["standard"]["d"], color=GREY, ls=":", label="Standard 2 Gy")
        ax.plot(days, best_ga(r)["d"], color=ORANGE, ls="--", marker="s", ms=4,
                label="GA (best seed)")
        ax.plot(days, best_sqp(r)["d"], color=BLUE, marker="o", ms=4, label="SQP")
        ax.set(title=title, xlabel="Treatment day")
    axes[0].set_ylabel("Dose $d_k$ (Gy)")
    axes[0].legend(loc="upper left")
    save_fig(fig, "F1_schedules")


def fig_F2(R, case):
    """SQP convergence from 5 starts: Y and constraint value per iteration.

    Y can dip below Y* at intermediate iterates because SLSQP steps through
    infeasible points (constraint > 0); the lower panel shows this.
    """
    r = R[case]
    Ystar = best_sqp(r)["Y"]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
    for x in r["sqp"]:
        h, n = x["history"], x["start"]
        it = np.arange(len(h["Y"]))
        kw = dict(color=START_COL[n], marker=START_MARK[n], ms=4, lw=1.5, label=n)
        axes[0].plot(it, h["Y"], **kw)
        axes[1].plot(it, h["g"], **kw)
    axes[0].axhline(Ystar, color=INK2, lw=1, ls="--", label="Y* (optimum)")
    axes[0].set(ylabel="Objective Y", title=f"SQP convergence, {case} tumour (5 starts)")
    axes[1].axhline(0, color=INK2, lw=1, ls="--")
    axes[1].set(ylabel=r"$\sum$BED$_O$ - c (Gy)", xlabel="SLSQP iteration")
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].legend(ncol=3, loc="upper right")
    save_fig(fig, f"F2_sqp_convergence_{case}")


def fig_F3(R, case):
    """GA convergence: median over seeds with min-max band."""
    r = R[case]
    Ystar = best_sqp(r)["Y"]
    gen = np.array(r["ga"][0]["history"]["gen"])
    best = np.array([g["history"]["best_Y"] for g in r["ga"]])
    mean = np.array([g["history"]["mean_Y"] for g in r["ga"]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [(axes[0], 0.0, "Objective Y"), (axes[1], Ystar, "Y - Y$_{SQP}$ (log)")]
    for ax, shift, ylab in panels:
        for arr, col, ls, lab in [(mean, GREY, "--", "Population mean"),
                                  (best, ORANGE, "-", "Best in population")]:
            a = arr - shift
            ax.fill_between(gen, a.min(0), a.max(0), color=col, alpha=0.2, lw=0)
            ax.plot(gen, np.median(a, 0), color=col, ls=ls,
                    label=f"{lab} (median, min-max band)")
        ax.set(xlabel="Generation", ylabel=ylab)
    axes[0].axhline(Ystar, color=BLUE, lw=1.2, ls=":", label="SQP optimum")
    axes[0].set_ylim(Ystar - 0.1, Ystar + 1.5)
    axes[1].set_yscale("log")
    axes[0].legend()
    fig.suptitle(f"GA convergence, {case} tumour (10 seeds)")
    save_fig(fig, f"F3_ga_convergence_{case}")


def fig_F4():
    """Y along a straight line between two feasible schedules: d-space vs u-space."""
    starts = make_starts()
    dA, dB = starts["flat"], starts["spike"]
    uA, uB = model.u_from_d(dA), model.u_from_d(dB)
    lam = np.linspace(0, 1, 201)
    Yd = np.array([model.Y((1 - l) * dA + l * dB, FAST) for l in lam])
    Yu = np.array([model.Y_u((1 - l) * uA + l * uB, FAST) for l in lam])
    chord = (1 - lam) * Yd[0] + lam * Yd[-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(lam, chord, color=GREY, lw=1, ls=":", label="Straight chord between endpoints")
    ax.plot(lam, Yd, color=BLUE, label="Line in dose space d (concave)")
    ax.plot(lam, Yu, color=ORANGE, ls="--", label="Line in budget space u (convex)")
    ax.set(xlabel=r"Position along line $\lambda$ (0 = flat 2 Gy, 1 = spike)",
           ylabel="Objective Y", title="Convexity check, fast tumour")
    ax.legend()
    save_fig(fig, "F4_convexity")


def fig_F5(R):
    """Runtime and function evaluations per run, SQP vs GA (log scale)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x, w = np.arange(2), 0.36
    methods = [("SQP", BLUE, "sqp", "nfev"), ("GA", ORANGE, "ga", "fitness_calls")]
    for i, (m, col, runs, key_n) in enumerate(methods):
        for ax, key in [(axes[0], "time_s"), (axes[1], key_n)]:
            vals = [np.array([r[key] for r in R[c][runs]]) for c in ("fast", "slow")]
            mid = np.array([v.mean() for v in vals])
            err = np.array([mid - [v.min() for v in vals], [v.max() for v in vals] - mid])
            bars = ax.bar(x + (i - 0.5) * w, mid, w * 0.94, color=col, label=m,
                          yerr=err, capsize=3, ecolor=INK2)
            ax.bar_label(bars, labels=[f"{v:.3g}" for v in mid], padding=3, fontsize=8)
    for ax, lab in [(axes[0], "Runtime per run (s, log)"),
                    (axes[1], "Function evaluations per run (log)")]:
        ax.set_yscale("log")
        ax.set_xticks(x, ["Fast tumour", "Slow tumour"])
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    fig.suptitle("Computational cost: SQP vs GA (mean, min-max whiskers)")
    save_fig(fig, "F5_cost")


def fig_F6(R):
    """GA consistency over seeds: final gap to SQP in Y and in dose, per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    jitter = np.linspace(-0.12, 0.12, 10)
    for i, c in enumerate(("fast", "slow")):
        ga = R[c]["ga"]
        gap = np.array([g["gap_Y"] for g in ga])
        dd = np.array([g["max_dd_to_sqp"] for g in ga])
        for ax, v in [(axes[0], gap * 1e3), (axes[1], dd)]:
            ax.scatter(i + jitter, v, s=40, color=ORANGE, edgecolor="white", linewidth=1.5,
                       zorder=3, label="GA run (one seed)" if i == 0 else None)
            ax.hlines(np.median(v), i - 0.25, i + 0.25, color=INK, lw=1.5,
                      label="Median" if i == 0 else None)
    for ax, lab in [(axes[0], "GA Y minus SQP Y (x 10$^{-3}$)"),
                    (axes[1], "Largest daily dose difference\nfrom SQP schedule (Gy)")]:
        ax.set_xticks([0, 1], ["Fast tumour", "Slow tumour"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    fig.suptitle("How close each GA run gets to the SQP optimum (10 seeds per tumour)")
    save_fig(fig, "F6_ga_spread")


# ============================================================== plain-language CSVs
def write_summary_csvs(R):
    """Readable CSVs for the team: plain column names, units, rounded values."""
    method_rows, sqp_rows, ga_rows, check_rows = [], [], [], []
    sched = {"Day": np.arange(N) + 1, "Standard schedule (Gy)": np.full(N, 2.0)}
    TOL = 1e-9   # rounding tolerance for the organ budget check

    def check(c, name, d):
        d = np.asarray(d)
        used = model.oar_bed(d)
        check_rows.append([c, name, round(used, 6), C, round(max(used - C, 0.0), 9),
                           round(d.min(), 4), round(d.max(), 4), D_MAX,
                           "Yes" if used - C <= TOL and d.min() >= 0 and d.max() <= D_MAX + TOL
                           else "NO"])

    for c, r in R.items():
        T = f"{c.capitalize()}-growing"
        std_Y = r["standard"]["Y"]
        s, g = best_sqp(r), best_ga(r)
        gY = np.array([x["Y"] for x in r["ga"]])
        entries = [("Standard 2 Gy every day", std_Y, r["standard"]["d"], None, None)]
        if c == "fast":
            entries.append(("Dynamic programming (published paper)", DP_BENCHMARK_FAST, None,
                            None, None))
        entries += [
            ("SQP (best of 5 starting schedules)", s["Y"], s["d"],
             np.mean([x["time_s"] for x in r["sqp"]]), np.mean([x["nfev"] for x in r["sqp"]])),
            ("GA (best of 10 runs)", g["Y"], g["d"],
             np.mean([x["time_s"] for x in r["ga"]]),
             np.mean([x["fitness_calls"] for x in r["ga"]])),
            ("GA (average of 10 runs)", gY.mean(), None, None, None),
        ]
        for name, Yv, d, t, n in entries:
            d = None if d is None else np.asarray(d)
            method_rows.append([
                T, name, round(Yv, 4), round(std_Y - Yv, 4),
                None if d is None else round(model.oar_bed(d), 4),
                None if d is None else round(d.min(), 3),
                None if d is None else round(d.max(), 3),
                None if t is None else round(t, 4), None if n is None else round(n),
            ])
        sched[f"{T} tumour, SQP (Gy)"] = np.round(s["d"], 4)
        sched[f"{T} tumour, GA best run (Gy)"] = np.round(g["d"], 4)

        for x in r["sqp"]:
            sqp_rows.append([T, x["start"], round(x["Y0"], 4), round(x["Y"], 5), x["nit"],
                             x["nfev"], round(x["max_dd_to_best"], 6),
                             "Yes" if x["success"] else "Stopped early (see note)", x["message"]])
        for x in r["ga"]:
            ga_rows.append([T, x["seed"] + 1, round(x["Y"], 5), round(x["gap_Y"], 5),
                            round(x["max_dd_to_sqp"], 4), x["fitness_calls"],
                            round(x["time_s"], 3)])
        check(T, "Standard 2 Gy every day", r["standard"]["d"])
        for x in r["sqp"]:
            check(T, f"SQP from '{x['start']}' start", x["d"])
        for x in r["ga"]:
            check(T, f"GA run {x['seed'] + 1}", x["d"])

    pd.DataFrame(method_rows, columns=[
        "Tumour", "Method", "Score Y (lower = fewer surviving tumour cells)",
        "Improvement over standard schedule", "Organ budget used (Gy; limit 61.6)",
        "Smallest daily dose (Gy)", "Largest daily dose (Gy)", "Time per run (s)",
        "Model evaluations per run"]).to_csv(FIG / "1_headline_results.csv", index=False)
    pd.DataFrame(sched).to_csv(FIG / "2_daily_doses.csv", index=False)
    pd.DataFrame(sqp_rows, columns=[
        "Tumour", "Starting schedule", "Starting score Y", "Final score Y", "Iterations",
        "Model evaluations", "Largest dose difference from best answer (Gy)",
        "Finished normally?", "Solver message"]).to_csv(FIG / "3_sqp_starting_schedules.csv",
                                                       index=False)
    pd.DataFrame(ga_rows, columns=[
        "Tumour", "GA run", "Final score Y", "Gap to SQP score (GA minus SQP)",
        "Largest dose difference from SQP (Gy)", "Model evaluations", "Time (s)"]
                 ).to_csv(FIG / "4_ga_runs.csv", index=False)
    pd.DataFrame(check_rows, columns=[
        "Tumour", "Schedule", "Organ budget used (Gy)", "Limit (Gy)", "Over the limit by (Gy)",
        "Smallest daily dose (Gy)", "Largest daily dose (Gy)", "Daily dose limit (Gy)",
        "Safe? (organ limit met, every daily dose between 0 and 6 Gy)"]
                 ).to_csv(FIG / "5_safety_check.csv", index=False)


def main():
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    R = load()
    t1 = table_T1(R)
    table_T2(R); table_T3(R); table_T4(R)
    fig_F1(R); fig_F4(); fig_F5(R); fig_F6(R)
    for c in ("fast", "slow"):
        fig_F2(R, c); fig_F3(R, c)
    write_summary_csvs(R)
    print(t1.to_string(index=False))
    print(f"Tables -> {TAB}\nFigures -> {FIG}")


if __name__ == "__main__":
    main()

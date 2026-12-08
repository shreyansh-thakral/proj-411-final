# Radiotherapy Fractionation Optimization (SYDE/BME 411 Final Project)

Chooses 30 daily radiation doses that minimize surviving tumour cells (report Eq. 7) under an organ-at-risk BED budget (Eq. 8) and a daily dose limit of 0–6 Gy (Eq. 9). It solves the problem with **SQP** (SciPy SLSQP, 5 starts) and a **GA** (PyGAD, 10 seeds) for a fast-growing and a slow-growing tumour, then builds the report's tables and figures. Design decisions and the reasons for them are in the [implementation spec](SPEC_radiotherapy_fractionation.md) (decision log, §1).

## Run

Run from the repository root (all paths below are relative to it).

```bash
py -3.15 -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
pytest && python experiments/run_all.py && python analysis/make_figures.py   # ~30 s total
```

**Data flow:** `run_all.py` → `results/{fast,slow}.json` (raw) → `make_figures.py` → `summary/` (figures + readable CSVs) and `tables/` (LaTeX)

**For the team:** start at [`summary/report_info.md`](../summary/report_info.md), a plain-language guide to the results and the remaining report sections (hand-written; reruns do not overwrite it).

## Architecture

| File | Purpose | Key functions / objects |
|---|---|---|
| `src/params.py` | Table 1 constants, the 6 Gy daily dose limit and the two tumour cases | `N, AB_T, AB_O, ALPHA_T, GAMMA, C, D_MAX, X_INF`, `TumourCase`, `FAST`, `SLOW`, `CASES` |
| `src/model.py` | The optimization model (Eqs. 3–14), vectorized | `bed_tumour`, `bed_oar`, `weights`, `lnx_untreated`, `Y`, `grad_Y`, `oar_bed`, `grad_oar`, `constraint_g`, `grad_constraint_g`, `rescale_to_budget` (Eq. 14), `rescale_capped` (Eq. 14 with the 6 Gy cap), `u_from_d` / `d_from_u` (Eq. 13), `Y_u` |
| `src/sqp.py` | Method 1: SLSQP with analytic gradients and iteration history | `make_starts` (flat, rising, falling, random, spike; all rescaled to budget), `run_sqp` |
| `src/ga.py` | Method 2: PyGAD over the schedule *shape*, rescaled to the budget, with fitness = −Y | `GA_SETTINGS`, `shape_to_dose`, `run_ga` |
| `experiments/run_all.py` | Runs SQP × 5 starts and GA × 10 seeds for both tumours, and warns if the GA gap is above 0.5 | `main` |
| `analysis/make_figures.py` | Builds figures, readable CSVs and LaTeX tables from `results/` | `table_T1`–`table_T4`, `fig_F1`–`fig_F6`, `write_summary_csvs` |
| `tests/test_model.py` | Spec §4 acceptance tests (paper values, gradients vs finite differences, rescaling, u round trip, SQP optima) | `test_*` |

## Outputs

Figures (PDF + PNG) and readable CSVs are in `summary/`; LaTeX tables are in `tables/`.

| Output | Content | Report section / marking criterion |
|---|---|---|
| T1 `T1_headline.tex`, `1_headline_results.csv` | Y per method (standard, DP benchmark, SQP, GA), organ BED, doses, runtime, evaluations | Results: validity, efficiency |
| T2 `T2_sqp_multistart.tex`, `3_sqp_starting_schedules.csv` | SQP from each of the 5 starts | Effect of initial guess; local vs global |
| T3 `T3_ga_seeds.tex`, `4_ga_runs.csv` | GA over 10 seeds: best/mean/worst Y, gap to SQP | Multimodality; global search |
| T4 `T4_constraints.tex`, `5_safety_check.csv` | Organ budget and min dose for every schedule | Constraint satisfaction |
| `2_daily_doses.csv` | Dose on each day for each optimal schedule | Results (appendix) |
| F1 `F1_schedules` | Optimal doses vs day, both tumours | Results |
| F2 `F2_sqp_convergence_{fast,slow}` | SQP Y and constraint value per iteration, 5 starts | Convergence; initial guess |
| F3 `F3_ga_convergence_{fast,slow}` | GA best/mean Y per generation over 10 seeds | Convergence |
| F4 `F4_convexity` | Y along a line in dose space (concave) vs organ-budget space (convex) | Convexity; nature of solution |
| F5 `F5_cost` | Runtime and evaluations, SQP vs GA | Computational efficiency |
| F6 `F6_ga_spread` | Each GA seed's gap to SQP | Consistency; global search |

*AI use:* The team developed the formulation and wrote an implementation spec defining the code's architecture, methods, settings and acceptance tests, and made all key design decisions. Claude Code (Anthropic) was used to write the code from that spec; the team reviewed it and verified the results against the published values.

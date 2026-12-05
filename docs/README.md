# Radiotherapy Fractionation Optimization (SYDE/BME 411 Final Project)

Chooses 30 daily radiation doses that minimize surviving tumour cells (report Eq. 7) under an organ-at-risk BED budget (Eq. 8). It solves the problem with **SQP** (SciPy SLSQP, 5 starts) and a **GA** (PyGAD, 10 seeds) for a fast-growing and a slow-growing tumour, then builds the report's tables and figures. This `docs/` folder also holds the [report](SYDE_411_Final_Project_Preimplementation.pdf) and the [implementation spec](SPEC_radiotherapy_fractionation.md).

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
| `src/params.py` | Table 1 constants and the two tumour cases | `N, AB_T, AB_O, ALPHA_T, GAMMA, C, X_INF`, `TumourCase`, `FAST`, `SLOW`, `CASES` |
| `src/model.py` | The optimization model (Eqs. 3–14), vectorized | `bed_tumour`, `bed_oar`, `weights`, `lnx_untreated`, `Y`, `grad_Y`, `oar_bed`, `grad_oar`, `constraint_g`, `grad_constraint_g`, `rescale_to_budget` (Eq. 14), `u_from_d` / `d_from_u` (Eq. 13), `Y_u` |
| `src/sqp.py` | Method 1: SLSQP with analytic gradients and iteration history | `make_starts` (flat, rising, falling, random, spike; all rescaled to budget), `run_sqp` |
| `src/ga.py` | Method 2: PyGAD over the schedule *shape*, rescaled to the budget, with fitness = −Y | `GA_SETTINGS`, `shape_to_dose`, `run_ga` |
| `experiments/run_all.py` | Runs SQP × 5 starts and GA × 10 seeds for both tumours, and warns if the GA gap is above 0.5 | `main` |
| `analysis/make_figures.py` | Builds figures, readable CSVs and LaTeX tables from `results/` | `table_T1`–`table_T4`, `fig_F1`–`fig_F6`, `write_summary_csvs` |
| `tests/test_model.py` | Spec §4 acceptance tests (paper values, gradients vs finite differences, rescaling, u round trip, SQP optima) | `test_*` |

## Outputs

| Output | Content |
|---|---|
| `summary/F1`–`F6` (PDF + PNG) | Schedules, SQP convergence (fast + slow), GA convergence (fast + slow), convexity (d- vs u-space), cost, GA spread over seeds |
| `summary/1`–`5_*.csv` | Headline results, daily doses, SQP starts, GA runs, safety check (plain column names) |
| `tables/T1`–`T4.tex` | Headline, SQP multistart, GA over seeds, constraint satisfaction (LaTeX) |

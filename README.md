# Radiotherapy Fractionation Optimization (BME 411 Final Project)

Chooses 30 daily radiation doses that minimize surviving tumour cells (report Eq. 7) under an organ-at-risk BED limit (Eq. 8) and a daily dose limit of 0–6 Gy (Eq. 9). The problem is solved with two methods for a fast-growing and a slow-growing tumour:
- **SQP:** SciPy SLSQP with analytic gradients, from 5 different starting schedules.
- **GA:** PyGAD, 10 runs with different random seeds.

## Run

```bash
pip install -r requirements.txt      # Python 3.15.2; numpy, scipy, pygad
python run_all.py                    # ~25 s; regenerates results/fast.json and results/slow.json
```

The `results/` folder already contains the output of this command, so the results can be inspected without running anything. Results are deterministic (SQP starts use seed 0, GA runs use seeds 0–9), so rerunning reproduces the same values; only the recorded runtimes change.

## Code

| File | Purpose | Key functions |
|---|---|---|
| `src/params.py` | Report Table 1 parameters, the 6 Gy daily dose limit and the two tumour cases | `TumourCase`, `FAST`, `SLOW`, `D_MAX` |
| `src/model.py` | The model (report Eqs. 3–14) | `Y` (objective), `grad_Y`, `oar_bed` (constraint), `grad_oar`, `rescale_to_budget` (Eq. 14), `rescale_capped` (Eq. 14 with the 6 Gy cap), `u_from_d` / `d_from_u` (Eq. 13) |
| `src/sqp.py` | Method 1: SLSQP, recording each iteration | `make_starts`, `run_sqp` |
| `src/ga.py` | Method 2: GA over the schedule shape; each candidate is rescaled to the organ limit, and fitness = −Y | `GA_SETTINGS`, `run_ga` |
| `run_all.py` | Runs SQP (5 starts) and GA (10 seeds) for both tumours and saves the results | `main` |

## Output (`results/<tumour>.json`)

- `standard`: the 2 Gy × 30 schedule and its Y.
- `sqp`: one entry per starting schedule, containing:
  - final doses `d`, `Y`, organ BED and minimum dose
  - iterations, function and gradient evaluations, runtime, solver message
  - per-iteration history of Y, constraint value and step size
  - largest dose difference from the best start
- `ga`: one entry per seed, containing:
  - final doses, `Y`, organ BED, fitness calls, runtime
  - per-generation best and mean Y
  - gap to the SQP optimum, in Y and in dose

*AI use:* The team developed the formulation and wrote an implementation spec defining the code's architecture, methods, settings and acceptance tests, and made all key design decisions. Claude Code (Anthropic) was used to write the code from that spec; the team reviewed it and verified the results against the published values.

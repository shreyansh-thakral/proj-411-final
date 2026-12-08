# Implementation Spec: Radiotherapy Fractionation Optimization (BME 411 Final Project)

**Purpose of this document:** This is the implementation plan. It turns the team's report (first half, "SYDE 411 Final Project", Nov 30 2026) into code that produces every result, table and figure needed for the second half of the report.

**Deadline:** Report, code and slides are due **Tuesday Dec 8, 2026**.

---

## 0. Rules for the implementing session

1. **The report is the source of truth.** Implement the formulation exactly as in report Eqs. (1)–(14) and Table 1. Do not change parameters, add constraints or change the objective.
2. **Use libraries whenever possible.** Use Python 3.15.2 with NumPy, SciPy, PyGAD and matplotlib. Write custom code only for the problem itself (model, gradients, rescaling) and for the experiments and plots.
3. **Stop and ask the user** if something in the report seems wrong, if an acceptance test in §4 fails, or if a decision not covered here comes up. Do not quietly pick a different approach.
4. **Code is a deliverable.** It is submitted with the report, so keep it clean, commented, deterministic (fixed seeds) and runnable with one command.

---

## 1. Decision log (decided by the user)

| # | Decision | Choice |
|---|---|---|
| D1 | Language | Python 3.15.2 (the user's installed version); see §9 step 0 for the install check |
| D2 | SQP implementation | `scipy.optimize.minimize(method="SLSQP")` with analytic gradients (report Eq. 11) |
| D3 | GA implementation | `PyGAD` (library GA operators); custom code only for the fitness function and the Eq. 14 rescaling. Chosen over pymoo because pymoo does not yet list Python 3.15 support |
| D4 | Tumour cases | Both. Fast = headline result (has the DP benchmark); slow = contrast |
| D5 | SQP starts | 5 different schedules (§5.2) |
| D6 | GA runs | 10 seeds, pop 100, 300 generations (§6) |
| D7 | Extra check | SQP in u-space (convex reformulation, report App. B) as a third, optional method (§7). **Skipped, see D10** |
| D8 | Scope | No extra organs, no DP reimplementation (§11). Daily dose cap added later, see D16 |

**Decisions made during implementation (the spec below is updated to match):**

| # | Decision | Choice |
|---|---|---|
| D9 | Layout | Code sits at the repository root (no `radiotherapy_opt/` folder). README and this spec live in `docs/` |
| D10 | u-space SQP | Not built (§7 kept for reference). F4 still shows the u-space convexity curve |
| D11 | Output folders | Figures and plain-language CSVs go to `summary/` (with the hand-written team guide `report_info.md`). `tables/` holds LaTeX only |
| D12 | Extra figures | F2 and F3 are produced for both tumours; F6 (GA spread over seeds) added |
| D13 | GA history hook | Recorded with PyGAD's `on_fitness` hook (plus one final record) instead of `on_generation`: gives exact fitness-call counts and includes generation 0 |
| D14 | Extra dependency | `jinja2`, needed by pandas `DataFrame.to_latex` |
| D15 | SQP step size | Recorded as the largest absolute dose change per iteration (∞-norm) |
| D16 | Daily dose limit | The report update changed Eq. 9 to 0 ≤ d_k ≤ 6 Gy (`D_MAX`). SQP uses bounds (0, 6). Starting schedules and GA candidates use `rescale_capped`: Eq. 14, with any day above 6 Gy set to 6 and the leftover budget spread over the other days. Results unchanged (optimum peaks at 3.03 Gy) |

---

## 2. Problem definition (from report §2 and App. B)

**Variables:** d = (d_0, …, d_{N−1}), N = 30, doses in Gy.

**Parameters (Table 1):**

| Symbol | Value |
|---|---|
| N | 30 |
| [α/β]_T | 10 Gy |
| [α/β]_O | 3 Gy |
| α_T | 0.3 Gy⁻¹ |
| γ | 0.7 |
| c | 61.6 Gy |
| X_∞ | 5e12 cells |
| Slow tumour | X_0 = 4e6, b = exp(−6.92) day⁻¹ |
| Fast tumour | X_0 = 6e11, b = exp(−5.03) day⁻¹ |

**Definitions:**

- BED_T(d) = d (1 + d/[α/β]_T)
- BED_O(d) = γd (1 + γd/[α/β]_O)
- Weights: w_k = exp[−b (N−1−k)]
- **x(N−1) is the *untreated* Gompertz size at t = N−1 = 29 days** (Eq. 6 with no radiation). It is a **constant** that does not depend on d:
  ln x(N−1) = e^{−b(N−1)} ln X_0 + (1 − e^{−b(N−1)}) ln X_∞

**Objective (Eq. 7), minimize:**
Y(d) = ln x(N−1) / α_T − Σ_k w_k BED_T(d_k)

**Constraints:**
- (Eq. 8) Σ_k BED_O(d_k) ≤ c
- (Eq. 9) 0 ≤ d_k ≤ 6 Gy (daily dose limit, D16)

**Gradients (Eq. 11):**
- ∂Y/∂d_k = −w_k (1 + 2d_k/[α/β]_T)
- ∂(Σ BED_O)/∂d_k = γ (1 + 2γ d_k/[α/β]_O)

Note for scipy: SLSQP's inequality form is `g(d) ≥ 0`, so use g(d) = c − Σ BED_O(d_k) with gradient −∂BED_O/∂d_k.

---

## 3. Module design

```
<repository root>/
├── docs/
│   ├── README.md          # how to run, architecture, output → report section map
│   └── SPEC_radiotherapy_fractionation.md   # this file
├── requirements.txt       # numpy, scipy>=1.18.1, pygad, matplotlib, pandas, jinja2, pytest; pinned after §9 step 0
├── src/
│   ├── params.py          # Table 1 constants; TumourCase dataclass (slow, fast)
│   ├── model.py           # weights, lnx_untreated, Y, grad_Y, oar_bed, grad_oar,
│   │                      # rescale_to_budget (Eq. 14), d_from_u / u_from_d (Eq. 13)
│   ├── sqp.py             # SLSQP wrapper with iteration history
│   └── ga.py              # PyGAD fitness function + GA runner with per-generation history
├── experiments/
│   └── run_all.py         # runs everything for both tumours, writes results/
├── analysis/
│   └── make_figures.py    # reads results/, writes summary/ and tables/
├── tests/
│   └── test_model.py      # acceptance tests from §4
├── results/               # raw JSON outputs (schedules, histories, timings)
├── summary/               # figures (PDF for report, PNG for slides), plain-language CSVs, report_info.md
└── tables/                # LaTeX-ready tables T1–T4
```

All model functions take a `TumourCase` plus a NumPy array. Keep them vectorized and short.

---

## 4. Acceptance tests (must pass before any experiments)

These values were checked by independent computation and match the paper's numbers.

| Test | Expected |
|---|---|
| Fast, 2 Gy × 30: Y | 26.029 (±1e-3); paper says 26.03 |
| Slow, 2 Gy × 30: Y | −18.984 (±1e-3) |
| 2 Gy × 30: Σ BED_O | 61.6 (±1e-9); this is where c comes from |
| Analytic gradients vs finite differences (random d ≥ 0) | relative error < 1e-6 |
| `rescale_to_budget(s)` for random s ≥ 0 | Σ BED_O = c (±1e-9), all doses ≥ 0 |
| `d_from_u(u_from_d(d))` round trip | error < 1e-10 |
| Fast optimum (SLSQP from flat 2 Gy) | Y ≈ 25.411; paper's DP gives 25.41 |
| Slow optimum | Y ≈ −19.000 |

**Expected optimal shapes, for sanity:** In the fast case, doses rise steadily from about 1.12 Gy to 3.03 Gy. In the slow case, they rise almost flat, from about 1.86 Gy to 2.15 Gy. The organ constraint is active (fully used) at the optimum, as stated in report Lemma 5.

**Note on negative Y:** Y is negative for the slow tumour because the model predicts fewer than one surviving cell. This is expected; it is a feature of the simplified model, not a bug.

---

## 5. Method 1: SQP (SciPy SLSQP)

### 5.1 Setup
- `scipy.optimize.minimize(Y, d0, jac=grad_Y, method="SLSQP", bounds=[(0, None)]*N, constraints=[{"type": "ineq", "fun": g, "jac": grad_g}], options={"ftol": 1e-12, "maxiter": 500})`
- SLSQP builds its own quasi-Newton (BFGS-type) Hessian approximation. No hand-written Hessian is needed.

### 5.2 Starting schedules (report §4.1: "several very different starting schedules")
Every start is rescaled to use exactly the budget c (Eq. 14), so all starts are feasible and comparable.
1. `flat`: constant shape (= the 2 Gy standard schedule)
2. `rising`: linear shape, low to high
3. `falling`: linear shape, high to low
4. `random`: uniform random shape, seed 0
5. `spike`: dose concentrated on one middle day (shape: day index 15 = 1, others = 0.01). With the 6 Gy cap this becomes 6 Gy on that day and about 1.79 Gy on every other day (D16)

### 5.3 Record for each run
- Per iteration (via `callback`): Y, Σ BED_O − c (constraint value), ‖d_{k+1} − d_k‖
- Totals: iterations, function and gradient evaluations (`nfev`, `njev`), wall-clock time (`time.perf_counter`), exit status/message
- Final: d*, Y*, Σ BED_O(d*), min(d*), and max |d* − d*_best| over starts

---

## 6. Method 2: Genetic Algorithm (PyGAD)

PyGAD is pure Python (dependencies: numpy, cloudpickle), so it installs on Python 3.15.2 without compiling anything.

### 6.1 Problem definition (report §4.2: GA searches over the shape)
- Each individual is a shape s with 30 genes. Initial genes are uniform on [0, 1]. **No constraints are given to PyGAD.**
- **Fitness function** (signature `fitness_func(ga_instance, solution, solution_idx)`):
  1. Set negative genes to 0 (mutation can push a gene below 0, and Eq. 14 needs s ≥ 0). Only the shape matters, because rescaling removes the overall size, so no upper bound is needed.
  2. Compute d = t·s with t from Eq. 14 (`rescale_to_budget`). Every candidate therefore uses exactly the budget c, so no penalty is needed (report §4.2).
  3. **Return −Y(d)**, because PyGAD *maximizes* fitness.
- **Guard:** if s is all zeros after step 1 (B = 0 in Eq. 14), use d = 0, which is feasible and gives the worst possible Y = ln x(N−1)/α_T.
- Count fitness calls with a counter inside the fitness function. PyGAD may skip re-evaluating kept individuals, so count actual calls rather than assuming pop × generations.
- The GA's reported solution is the rescaled dose schedule d = t·s, not s.

### 6.2 Algorithm settings (decided with the user)
| Setting | Value | PyGAD parameter |
|---|---|---|
| Population size | 100 | `sol_per_pop=100` |
| Generations | 300 | `num_generations=300` |
| Parents per generation | 50 | `num_parents_mating=50` |
| Selection | Tournament, size 3 | `parent_selection_type="tournament"`, `K_tournament=3` |
| Crossover | Uniform | `crossover_type="uniform"` |
| Mutation | Random additive change in [−0.1, 0.1] on 10% of genes | `mutation_type="random"`, `mutation_percent_genes=10`, `random_mutation_min_val=-0.1`, `random_mutation_max_val=0.1`, `mutation_by_replacement=False` |
| Elitism | Keep the 2 best each generation | `keep_elitism=2` |
| Initial genes | Uniform on [0, 1] | `init_range_low=0`, `init_range_high=1` |
| Seeds | 0–9 (10 runs per tumour) | `random_seed=seed` |

- **Check these parameter names and their behaviour against the installed PyGAD version's documentation before running.** If a setting does not exist or behaves differently (for example, mutation replaces genes instead of adding to them), **stop and ask the user**. Do not substitute silently.
- These values are starting settings, not tuned ones. List them in the report's experimental details.

### 6.3 Record for each run
- Per generation (via the `on_fitness` callback, see D13): best Y and mean Y of the population (= −fitness), cumulative fitness calls
- Totals: fitness calls, wall-clock time
- Final: best d, Y, Σ BED_O, distance to the SQP optimum (max |d_GA − d_SQP| and relative gap in Y)

### 6.4 Expectations
The GA should come close to the SQP optimum but not match it exactly, because the report describes it as the less precise method. **Report the gap as it is.** Do not tune hyperparameters to close it unless the user approves. If the best GA result over the seeds is more than about 0.5 above the SQP result in Y, stop and tell the user before changing anything.

---

## 7. Method 3 (optional, do after §5–6 are done): SQP in u-space

**Status: skipped (D10).** Kept for reference.

This checks the report's convexity argument (App. B) numerically.
- Variables: u_k = BED_O(d_k) ≥ 0. Constraint: Σ u_k ≤ c, which is **linear**.
- Equivalent objective, minimize: ln x(N−1)/α_T − Σ_k w_k BED_T(d(u_k)), where d(u) = ([α/β]_O / 2γ)(√(1 + 4u/[α/β]_O) − 1) (Eq. 13).
- Gradient: ∂/∂u_k = −w_k (1 + 2d_k/[α/β]_T) · d′(u_k), with d′(u) = 1 / (γ √(1 + 4u/[α/β]_O)).
- Compute coefficients from the parameters. Do not hard-code 4/7 or 3/4.9.
- Run SLSQP from the same 5 starts (mapped to u) and convert the result back to d. It should match the d-space SQP optimum.

---

## 8. Required outputs (each mapped to a BME 411 marking criterion)

### Tables (LaTeX in `tables/`; plain-language CSV versions in `summary/`)
| ID | Content | Criterion |
|---|---|---|
| T1 | **Headline, per tumour:** Y for 2 Gy standard, DP benchmark (fast only, 25.41), SQP best, GA best / mean ± std over seeds; plus Σ BED_O, min dose, runtime, function evaluations | Validity of results, efficiency |
| T2 | **SQP multistart:** start name, initial Y, final Y, iterations, nfev, max dose difference from the best | Effect of initial guess, local vs global |
| T3 | **GA over seeds:** best/mean/worst final Y, gap to SQP, distance of schedules, runtime | Multimodality, global search |
| T4 | **Constraint satisfaction:** Σ BED_O − c and min(d) for every reported schedule | Constraint satisfaction |

### Figures (`summary/`, PDF for the report and PNG for slides, readable labels, units on axes)
| ID | Content | Criterion |
|---|---|---|
| F1 | Dose (Gy) vs day: SQP, GA best, 2 Gy standard. One panel per tumour | Results |
| F2 | SQP convergence: Y vs iteration for all 5 starts, plus a constraint-value subplot (fast and slow tumour) | Convergence, initial guess |
| F3 | GA convergence: best and mean Y vs generation, median over seeds with min–max band (fast and slow tumour) | Convergence |
| F4 | Convexity illustration: Y along the straight line between two feasible schedules in d-space (concave curve) vs the same comparison in u-space (convex curve) | Convexity, nature of solution |
| F5 | Runtime / function evaluations: SQP vs GA (bar chart) | Computational efficiency |
| F6 | GA spread: each seed's final gap to SQP in Y and in dose (added, D12) | Consistency, global search |

**Flowcharts** for SQP and GA are needed in the report. Make them by hand in the report; they are not produced by code.

---

## 9. Implementation order

0. **Environment check (Python 3.15.2).** Create a virtual environment with Python 3.15.2, run `pip install -r requirements.txt`, then import every package and print its version. Write the working versions into `requirements.txt` (pinned with `==`). SciPy 1.18.1 ships Python 3.15 wheels, and PyGAD is pure Python, so both should install cleanly. If **any** package fails to install or import on 3.15.2, **stop and ask the user**. Do not switch the Python version or swap libraries on your own.
1. `params.py`, `model.py`, then `tests/test_model.py`. **Every §4 test passes.**
2. `sqp.py`, then run the 5 starts on both tumours and confirm the optimum values from §4.
3. `ga.py`, then a quick run (1 seed, 50 generations) to check it works, then the full 10 seeds.
4. `run_all.py` writes everything to `results/`.
5. `make_figures.py` produces T1–T4 and F1–F6.
6. ~~(Optional) `sqp_u.py`, then add its column to T1~~ (skipped, D10). The u-space curve is in F4.
7. README: setup, single run command, expected runtime, mapping of each output to report section.

**Done when:** `pytest` passes, `python experiments/run_all.py && python analysis/make_figures.py` regenerates every table and figure from scratch, and the numbers in T1 match §4.

---

## 10. Report alignment notes (text for the team to fix, not code)

- In §2.3, say that x(N−1) is the untreated tumour size from Eq. 6 (a constant).
- In the results, explain why the slow tumour has a negative Y.
- In §4.2, name the actual GA operators used (PyGAD: tournament selection, uniform crossover, random additive mutation, 2 elites kept). Also mention that fitness = −Y, because PyGAD maximizes.
- Cite the tools: SciPy SLSQP (D. Kraft, 1988, DFVLR-FB 88-28) and PyGAD (A. F. Gad, "PyGAD: an intuitive genetic algorithm Python library," *Multimedia Tools and Applications*, 2023). **Check both references, including volume and pages, before submitting.**
- PyGAD's uniform crossover swaps genes between parents rather than blending them, so fine-tuning relies on mutation. If the GA ends noticeably above SQP, this is a likely reason to discuss in the results.
- The report says "five-person group"; the guidelines say groups of 4. Confirm this is correct.

---

## 11. Out of scope

- Clinical constraints not in the report (the 6 Gy daily cap is in the report; see D16)
- Additional organs-at-risk (the report mentions this only as an advantage of SQP)
- Reimplementing the paper's dynamic programming; use its published Y = 25.41 as the benchmark
- Changing any parameter values or the objective
- Writing SQP or GA operators from scratch

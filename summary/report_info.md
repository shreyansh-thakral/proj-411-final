# Report Info: What the Remaining Sections Should Cover

This guide is for writing the second half of the report. Everything it refers to is in this folder. You do not need to look at the code.

## What's in this folder

| File | What it shows | Use it for |
|---|---|---|
| `F1_schedules` | Best daily doses for each tumour (SQP, GA, standard 2 Gy) | Results |
| `F2_sqp_convergence_fast` / `_slow` | How SQP improves step by step from 5 different starting schedules | Convergence, effect of starting guess |
| `F3_ga_convergence_fast` / `_slow` | How the GA improves over 300 generations (10 runs) | Convergence |
| `F4_convexity` | Why there is only one best answer (the convexity argument) | Local vs global, nature of solution |
| `F5_cost` | Time and number of calculations: SQP vs GA | Computational efficiency |
| `F6_ga_spread` | How close each of the 10 GA runs gets to the SQP answer | Consistency / global search |
| `1_headline_results.csv` | The main numbers for every method | Main results table |
| `2_daily_doses.csv` | The dose on each of the 30 days for each schedule | Appendix, or for anyone who wants exact doses |
| `3_sqp_starting_schedules.csv` | Results of SQP from each of the 5 starting schedules | Effect of starting guess |
| `4_ga_runs.csv` | Results of each of the 10 GA runs | GA consistency |
| `5_safety_check.csv` | Confirms every schedule stays within the organ limit, with every daily dose between 0 and 6 Gy | Constraint satisfaction |

- Use the **PDF** versions of the figures in the report (they stay sharp when zoomed). Use the **PNG** versions on slides.
- LaTeX versions of the tables are ready to paste from the `tables` folder next to this one.

## How to read the numbers

- **Score Y** is the objective from the report (Eq. 7). Lower is better: it measures how many tumour cells survive.
- Converting a score difference into cells: a drop of **0.62** in Y (fast tumour, best vs standard) means about **17% fewer surviving tumour cells**. The slow tumour's drop of 0.015 means only about **0.5% fewer**.
- **The slow tumour's Y is negative.** This is expected. The model predicts fewer than one surviving cell, which is an artifact of the simplified model, not an error. Say this in the results.
- In the CSVs, days are numbered 1–30. Day 1 is k = 0 in the report's equations.
- GA "runs 1–10" use random seeds 0–9, so every run is repeatable.

---

## Section guidelines

### 1. Implementation details (how the methods were set up)

- **Tools:** Python, using the SciPy library's SQP solver (SLSQP) and the PyGAD library for the GA. Cite both (Kraft 1988 for SLSQP; Gad 2023 for PyGAD).
- **Both tumour cases** use the Table 1 parameters, unchanged.
- **SQP setup:**
  - Uses the exact gradients from Appendix B (Eq. 11).
  - Started from **5 very different schedules**:
    - flat (the standard 2 Gy)
    - rising (low to high)
    - falling (high to low)
    - random
    - spike (the maximum allowed 6 Gy on one day, the rest spread evenly)
  - Each starting schedule was first scaled to use exactly the full organ budget, with no day above 6 Gy, so every start was safe.
- **GA setup** (state these as settings chosen at the start, **not tuned**):
  - Population of 100 schedules, 300 generations, 50 parents chosen per generation
  - Parent selection: tournament of 3 (pick 3 at random, keep the best)
  - Crossover: uniform (each day's dose is taken from one parent or the other at random)
  - Mutation: a small random change between −0.1 and +0.1 to 3 of the 30 days (10%)
  - The 2 best schedules are carried over unchanged each generation (elitism)
  - 10 independent runs with different random seeds
- **GA constraint handling** (as described in §4.2):
  - The GA searches over the *shape* of the schedule, and each candidate is scaled to use exactly the organ budget (Eq. 14).
  - If scaling would push any day above the 6 Gy daily limit, that day is set to 6 Gy and the leftover budget is spread over the other days. In practice this never happened: no GA candidate went above 5.1 Gy.
  - Any negative value from mutation is set to zero first.
  - The library looks for the *highest* value, so the GA maximizes −Y, which is the same as minimizing Y.
- Include the **SQP and GA flowcharts** here.

### 2. Results

- **Main table:** use `1_headline_results.csv`.
- **Fast-growing tumour:**
  - SQP finds **Y = 25.411**, matching the paper's dynamic programming result (**25.41**) to the reported precision.
  - The standard schedule scores **26.029** (paper: 26.03), so the optimized schedule leaves about **17% fewer tumour cells**.
- **Slow-growing tumour:**
  - SQP finds **Y = −19.000** vs **−18.984** for the standard schedule, a very small gain (about 0.5% fewer cells).
  - **The standard schedule is already nearly optimal for slow tumours.**
- **Schedule shapes (F1):**
  - **Fast tumour:** doses rise steadily from **1.12 Gy on day 1 to 3.03 Gy on day 30**.
    - Doses late in treatment matter more, because the tumour has less time to regrow afterwards.
    - This matches the paper's prediction that doses should increase over time (report §4.1).
  - **Slow tumour:** almost flat, **1.86 → 2.15 Gy**.
- **Organ limit:**
  - Every optimized schedule uses the organ budget **exactly** (61.6 Gy), as the report predicted (Lemma 5).
  - `5_safety_check.csv` confirms all 32 reported schedules are within the organ limit and keep every daily dose between 0 and 6 Gy.
- **Daily dose limit (Eq. 9, 0–6 Gy):** never reached at the optimum. The largest optimal dose is 3.03 Gy (fast tumour), so the limit is satisfied with a wide margin and does not change the answer.

### 3. Convergence and effect of the starting guess (SQP)

- Use **F2** (fast in the main text; slow in the appendix or as a second panel) and `3_sqp_starting_schedules.csv`.
- **All 5 starting schedules reach the same answer** for both tumours.
  - The final schedules differ by at most **0.000003 Gy** per day.
  - This holds even from the spike start, which begins with 6 Gy on a single day, far from the optimal shape.
  - So the starting guess changes **how many steps** it takes (15–31 iterations), **not the answer**.
- **Why the curves dip below the optimum early on:**
  - In the first few steps, SQP briefly goes *over* the organ limit; the lower panel of F2 shows this.
  - Going over the limit allows a lower Y, so the curve dips.
  - This is normal: SQP does not have to stay within the limit while searching. Every run ends exactly on the limit.
- **One slow-tumour run** (spike start) ends with the solver message "stopped early".
  - It reached the same optimum as the others.
  - The solver stopped because it could not improve further at the very strict accuracy setting used.
  - Worth one sentence so a reader of the table is not confused.

### 4. Genetic algorithm results (global search)

- Use **F3**, **F6** and `4_ga_runs.csv`.
- **All 10 GA runs come within 0.002–0.004 of the SQP score**, for both tumours.
  - That is about 0.1% more surviving cells than SQP.
  - Their schedules are within about **0.1 Gy per day** of the SQP schedule.
- Most of the improvement happens in the **first ~50 generations** (F3); after that the GA only fine-tunes slowly.
- **No GA run ever found a better schedule than SQP.** Because the GA searches the whole space without needing a starting guess, this is independent evidence that SQP's answer is the global best.
- **Why the GA is close but not exact:**
  - Uniform crossover swaps whole days between parents rather than averaging them, so fine adjustments rely only on small random mutations.
  - This matches the report's expectation that the GA is "less precise". Report the gap as it is: the settings were not tuned to close it.
- The population average (grey line in F3) stays a little above the best, because mutation keeps adding variety. This is expected.

### 5. Local vs global optimum (convexity)

- Use **F4**.
- F4 takes two safe schedules (flat and spike) and scores every schedule on a straight line between them.
  - **In dose terms (blue)**, the curve bows *above* the straight chord. That means the problem is not convex in doses, and in principle there could be several local optima. This is why the paper used dynamic programming.
  - **In organ-budget terms (orange)**, the curve bows *below* the chord. That means the problem is convex there, so there is only **one** best answer (report Appendix B).
- Three independent pieces of evidence that SQP found the global optimum:
  1. Convexity (Appendix B, illustrated by F4)
  2. All 5 SQP starts agree
  3. The GA, a global search, never beats SQP
- Note that F4 is an **illustration** along one line. The proof is in Appendix B.

### 6. Computational efficiency

- Use **F5**.
- **SQP:**
  - A few **milliseconds** and **~20–30 calculations** of the objective per run
- **GA:**
  - About **1.1–1.3 seconds** and **29,500 calculations** per run, roughly **1,000× more calculations** and **a few hundred times slower**
  - Exact runtimes vary slightly from run to run and computer to computer; the calculation counts do not.
  - Calculation count: 100 schedules in the first generation, then 98 new ones per generation. The 2 kept best ones are not recalculated.
- Both are fast at this problem size. However, SQP's cost grows much more slowly, and adding another organ limit is just one more constraint for SQP (report §4.1).

### 7. Discussion and conclusion

- **Recommended method: SQP.** It is exact, very fast, matches the published benchmark, and its answer is provably the global optimum here.
- **The GA's value** is as an independent check on the answer, not as the main solver.
- **Clinical takeaway:**
  - For **fast-growing tumours**, gradually increasing doses beat the standard schedule (about 17% fewer surviving cells).
  - For **slow-growing tumours**, the standard 2 Gy schedule is already close to optimal.
- **Limitations to mention:**
  - The model is simplified: one organ at risk, constant biological parameters, and negative Y for the slow tumour.
  - The 6 Gy daily limit is never active at the optimum, so the results do not show how the methods behave when it binds.
  - The GA settings were not tuned.
  - The comparison with dynamic programming uses the paper's published number; we did not re-run it.
- **Possible future work:**
  - More organs at risk
  - Tighter daily dose limits (e.g. clinical caps that would actually bind)
  - A GA with blending crossover or tuned settings

### 8. Before submitting

- Acknowledge the use of Claude Code (AI) in the report, as the course GenAI policy requires.
- Check that the figure numbers in the text match the figures as placed in the report.

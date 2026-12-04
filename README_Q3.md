## Question 3 - Stochastic dynamic pricing

### Implementation

- `src/model_q3.py`: `StochasticDPModel`, extending the deterministic pricing model with common hourly prices, scenario-dependent member responses, expected budget balance (BB) and expected individual rationality (IR).
- `src/scenario_generation.py`: joint preference scenario generation using the supplied uncertainty rules.
- `src/risk_q3.py`: mean-CVaR objective and budget chance constraint (final version uses Gurobi indicator constraints).
- `src/evaluation_q3.py`: evaluation of fixed prices on unseen scenarios using member LPs and optimistic tie-breaking.
- `src/experiments_q3.py`: experiment runner, warm starts, restricted binary search and CSV/solution export.
- `src/plotting_q3.py`: regeneration of the four Q3 report plots from saved results.

All experiments use the base community on day `d1`, 16 members, 24 common hourly prices, expected BB and expected IR relative to individual contracts (model I). Only the reference load profiles are uncertain (`quantities=("profile",)`); the disutility slopes remain fixed. The training seed is 1 and the common test set contains 100 equally probable scenarios generated with seed 2026. The training CVaR confidence level is 0.8; the test CVaR confidence level is 0.9.

### Baseline and saved solutions

Run commands from the repository root with the Python environment activated and a valid Gurobi licence.

```bash
python -m src.model_q3
```

This runs the original five-scenario risk-neutral model with a 600 s time limit and a target relative MIP gap of 0.1%. The saved successful solution, `q3_solution_5scenarios_BB_IR_I.sol`, has expected cost 375.977 DKK and a reported gap of 1.555%. The deterministic BB/IR-I comparator is saved as `q3_debug_BB_IR_I.sol` (cost 373.887 DKK). These two files must be in the repository root.

To repeat the baseline solve using a complete warm start and the experiment runner (1% target gap):

```bash
python -m src.experiments_q3 --name repro_neutral_n5 --mode neutral --n 5 --warm-start q3_solution_5scenarios_BB_IR_I.sol
```

The archived `neutral_n5_solver.csv` records a separate unsuccessful local run, not the successful baseline solution. The baseline out-of-sample results come from the successful saved solution.

### Out-of-sample evaluation without reoptimisation

The following commands evaluate the two saved baseline policies on the same 100 test scenarios. The `repro_` prefix avoids overwriting the archived report results.

```bash
python -c "from src.evaluation_q3 import load_prices, prepare_evaluation; from src.experiments_q3 import evaluate_experiment; evaluate_experiment('repro_deterministic', load_prices('q3_debug_BB_IR_I.sol'), prepare_evaluation(n=100, seed=2026))"
python -c "from src.evaluation_q3 import load_prices, prepare_evaluation; from src.experiments_q3 import evaluate_experiment; evaluate_experiment('repro_neutral_n5', load_prices('q3_solution_5scenarios_BB_IR_I.sol'), prepare_evaluation(n=100, seed=2026))"
```

BB and IR are not imposed during evaluation: their violations are measured after the prices have been fixed. The evaluation assumes that ties among optimal member responses are resolved to minimise community cost.

### Risk parameter sensitivity

```bash
python -m src.experiments_q3 --name repro_cvar_n5_l05 --mode cvar --n 5 --risk-weight 0.5 --alpha 0.8
python -m src.experiments_q3 --name repro_cvar_n5_l10 --mode cvar --n 5 --risk-weight 1.0 --alpha 0.8
python -m src.experiments_q3 --name repro_chance_n5_e06 --mode chance --n 5 --epsilon 0.6 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_indicator --mode chance --n 5 --epsilon 0.4 --warm-start results/q3/chance_n5_e06.sol
```

The chance constraint limits the probability of a negative daily manager budget, not the probability of cap exceedance. The earlier big-M attempt at epsilon = 0.4 is retained in `chance_n5_e04_solver.csv`; the final implementation uses indicators instead, so that historical big-M run is not reproduced by the current command-line interface.

### Restricted search

The experiment runner enables binary fixing when the experiment name contains `restricted`. The suffix `fix95` or `fix80` selects the fraction of original binaries fixed using random seed 42. Without such a suffix, all original binaries are fixed. The chance-constraint indicators remain free.

```bash
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted_fix95 --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted_fix80 --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_cvar_n5_l10_restricted --mode cvar --n 5 --risk-weight 1.0 --alpha 0.8 --time-limit 120
```

Optimality or infeasibility in a restricted model refers only to the selected binary pattern/search space.

### Scenario-count sensitivity

```bash
python -m src.experiments_q3 --name repro_neutral_n3 --mode neutral --n 3 --prices-only
python -m src.experiments_q3 --name repro_neutral_n10 --mode neutral --n 10 --prices-only
```

These runs use only the saved five-scenario price vector as a warm start because the scenario-dependent variables differ in dimension. Unless explicitly changed, the experiment runner uses a 600 s time limit and 1% relative MIP gap. Solver results can vary with hardware, Gurobi version and time limits. The reported ten-scenario run and the unrestricted chance runs at epsilon = 0.4 did not find an incumbent; this does not prove infeasibility.

### Results and figures

The archived results are in `results/q3/`. For a successful experiment, `<name>_solver.csv` records solver information, `<name>_training.csv` gives scenario-level training results, `<name>_prices.csv` gives the 24 prices, `<name>.sol` stores the complete solution, `<name>_oos.csv` gives the test observations and `<name>_summary.csv` gives the test statistics. Runs without an incumbent save solver information only. Baseline evaluation files are also provided separately.

The four report plots compare the deterministic baseline, the three- and five-scenario policies, and (where relevant) the restricted CVaR policy. They can be regenerated from the archived data using:

```bash
python -m src.plotting_q3
```

This writes plots to `results/q3/figures/` without rerunning optimisation. The archived results should be used for the reported numerical comparisons rather than assuming a fresh time-limited solve returns the same incumbent.

# 46750 - Assignment 2: An Energy Community Providing Grid Services (Group 13)

Code and results of Group 13 for Assignment 2 of *46750 - Optimization in Modern Power Systems* (DTU, Fall 2026).
Every number, table and figure of the report is produced by the commands of Section 2 and saved
automatically under `results/`. The input data in `data/` is the starter package, unchanged; every variation
of the base case is built in code.

## 1. Setup

```bash
python -m venv venv && source venv/bin/activate     # or: conda env create -f environment.yaml && conda activate 46750-a2
pip install -r requirements.txt
```

The models are solved with Gurobi (`gurobipy`) and need the academic licence (`grbgetkey <your-key>`):
the restricted licence shipped with the package (2000 variables/constraints) is too small for every model of the assignment.

All commands below are run **from the repository root** (the scripts in `src/` use package-relative imports,
hence `python -m src.<module>`).

## 2. Reproducing the results

### 2.1 Question 1 - Is the community worth forming?

Run the four commands in this order (steps 2 and 3 are independent; step 4 reads the outputs of steps 1-3).

| Step | Command | What it does | Outputs (in `results/base/d1/Q1/`) | Report |
|---|---|---|---|---|
| 1 | `python main.py --question Q1 --mode all` | Solves the reference model R, the individual contracts I and the central dispatch C on the base case (day d1), prints R against the official reference values of the contract file, and compares the three models | `R/`, `I/`, `C/` (`individual.csv`: member x hour; `community.csv`: aggregate hourly), `comparison.csv` (summary metrics of the three models against R) | Table 3 |
| 2 | `python -m src.sensitivity_q1` | Contract sweeps, one parameter at a time: discount beta in [0, 1] (21 values), cap scaled by 0.5-2.0 (31 values), penalty alpha in [0.5, 20] DKK/kWh (11 values); then the joint discount x cap grid | `sensitivity/{discount,cap,penalty}_sweep.csv` (metrics per value and model), `{discount,cap,penalty}_hourly.csv` (community profiles), `cap_individual.csv` (member x hour, cap sweep only), `discount_cap_sweep.csv` | Figs. 2-6 |
| 3 | `python -m src.settlement_q1` | Limit-case validation (C without cap and with the full tariffs on each member's own flows reproduces R; the script stops with an error otherwise), then the dual settlement of C: internal prices, individual rationality of every member against R and I, budget of the manager. Also checks that the manager's surplus equals the congestion rent sum_t mu_t * cap_t, splits that rent per member (`congestion_rent_C_DKK`), and compares each member's exceedance under I with its physical lower bound (`unavoidable_exceedance_I_kWh`) | `settlement/individual_settlement.csv`, `hourly_settlement.csv`, `individual_hourly.csv`, `manager_budget.csv` | Table 4, Fig. 7 |
| 4 | `python -m src.plotting_q1` | Draws every figure of Question 1 from the CSV files of steps 1-3 | `figures/01_...png` to `figures/11_...png` | Figs. 1-7 |

Single models can also be solved one at a time: `python main.py --question Q1 --mode R` (or `I`, `C`).
All four commands accept `--day d1`...`d7` and `--community <name>` (default: base case, d1); the outputs then go to
`results/<community>/<day>/Q1/`. The report uses the base case only.
Step 2 solves about 1 500 LPs and takes a few minutes; steps 1, 3 and 4 take seconds.

**Figures of the report.**

| Report | File in `results/base/d1/Q1/figures/` |
|---|---|
| Fig. 1 - hourly import under R, I, C | `01_base_case_import.png` |
| Fig. 2 - discount sensitivity | `03_discount_sensitivity.png` |
| Fig. 3 - cap sensitivity | `04_cap_sensitivity.png` |
| Fig. 4 - penalty sensitivity | `05_penalty_sensitivity.png` |
| Fig. 5 - discount x cap profitability regions | `06_discount_cap_heatmap.png` |
| Fig. 6 - load deviation by class against the cap | `07_flexibility_by_class.png` |
| Fig. 7 - individual benefits under the dual settlement | `10_individual_rationality.png` |

`02_base_case_cost.png`, `08_hourly_flexibility.png`, `09_internal_prices.png` and `11_manager_budget.png`
support the analysis and are not reproduced in the report.

**Model switches.** R, I and C are one class, `CommunityModel(com, mode=...)` in `src/model_q1.py`:

| `mode` | Model | Objective | Extra variables and constraints |
|---|---|---|---|
| `"R"` | no contract | energy at p_t, full tariffs on each member's own import/export, PV cost, disutility | - |
| `"I"` | individual contracts | discounted tariffs on own flows, alpha + beta*tau_imp on own exceedance | `exceedance[i,t]`, `individual_cap[i,t]` |
| `"C"` | central dispatch, community contract | discounted tariffs and penalty on the metered exchange, PV cost, disutility | `community_import/export/exceedance[t]`, `community_balance[t]` (dual = internal price x_t), `community_cap[t]` (dual = cap multiplier) |

Contract variations are built in code by `modify_contract(com, parameter, value)` in `src/sensitivity_q1.py`
(the data files are never edited). In model I the shares kappa_i of the contract file are kept when the cap is scaled.

### 2.2 Question 2 - Can price signals achieve what central dispatch does?

Run the commands below from the repository root with the Python environment activated and a valid Gurobi licence.

| Command | Purpose |
|---|---|
| `python main.py --question Q2 --variant cap` | shows DP reproduces C |
| `python main.py --question Q2 --variant polytope` | The feasibility table |
| `python main.py --question Q2 --variant bb --time-limit 1800` | budget balance with uniform prices |
| `python main.py --question Q2 --variant bb_ir --soft-ir --time-limit 1800` | adds IR as a penelised slack |
| `python -m src.sensitivity_q2` | Sensitivity study |
| `python -m src.plotting_q2` | The three figures |

### 2.3 Question 3 - How to steer consumers whose response is uncertain?

#### Implementation

- `src/model_q3.py`: `StochasticDPModel`, extending the deterministic pricing model with common hourly prices, scenario-dependent member responses, expected budget balance (BB) and expected individual rationality (IR).
- `src/scenario_generation.py`: joint preference scenario generation using the supplied uncertainty rules.
- `src/risk_q3.py`: mean-CVaR objective and budget chance constraint (final version uses Gurobi indicator constraints).
- `src/evaluation_q3.py`: evaluation of fixed prices on unseen scenarios using member LPs and optimistic tie-breaking.
- `src/experiments_q3.py`: experiment runner, warm starts, restricted binary search and CSV/solution export.
- `src/plotting_q3.py`: regeneration of the four Q3 report plots from saved results.

All experiments use the base community on day `d1`, 16 members, 24 common hourly prices, expected BB and expected IR relative to individual contracts (model I). Only the reference load profiles are uncertain (`quantities=("profile",)`); the disutility slopes remain fixed. The training seed is 1 and the common test set contains 100 equally probable scenarios generated with seed 2026. The training CVaR confidence level is 0.8; the test CVaR confidence level is 0.9.

#### Baseline and saved solutions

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

#### Out-of-sample evaluation without reoptimisation

The following commands evaluate the two saved baseline policies on the same 100 test scenarios. The `repro_` prefix avoids overwriting the archived report results.

```bash
python -c "from src.evaluation_q3 import load_prices, prepare_evaluation; from src.experiments_q3 import evaluate_experiment; evaluate_experiment('repro_deterministic', load_prices('q3_debug_BB_IR_I.sol'), prepare_evaluation(n=100, seed=2026))"
python -c "from src.evaluation_q3 import load_prices, prepare_evaluation; from src.experiments_q3 import evaluate_experiment; evaluate_experiment('repro_neutral_n5', load_prices('q3_solution_5scenarios_BB_IR_I.sol'), prepare_evaluation(n=100, seed=2026))"
```

BB and IR are not imposed during evaluation: their violations are measured after the prices have been fixed. The evaluation assumes that ties among optimal member responses are resolved to minimise community cost.

#### Risk parameter sensitivity

```bash
python -m src.experiments_q3 --name repro_cvar_n5_l05 --mode cvar --n 5 --risk-weight 0.5 --alpha 0.8
python -m src.experiments_q3 --name repro_cvar_n5_l10 --mode cvar --n 5 --risk-weight 1.0 --alpha 0.8
python -m src.experiments_q3 --name repro_chance_n5_e06 --mode chance --n 5 --epsilon 0.6 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_indicator --mode chance --n 5 --epsilon 0.4 --warm-start results/q3/chance_n5_e06.sol
```

The chance constraint limits the probability of a negative daily manager budget, not the probability of cap exceedance. The earlier big-M attempt at epsilon = 0.4 is retained in `chance_n5_e04_solver.csv`; the final implementation uses indicators instead, so that historical big-M run is not reproduced by the current command-line interface.

#### Restricted search

The experiment runner enables binary fixing when the experiment name contains `restricted`. The suffix `fix95` or `fix80` selects the fraction of original binaries fixed using random seed 42. Without such a suffix, all original binaries are fixed. The chance-constraint indicators remain free.

```bash
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted_fix95 --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_chance_n5_e04_restricted_fix80 --mode chance --n 5 --epsilon 0.4 --time-limit 120
python -m src.experiments_q3 --name repro_cvar_n5_l10_restricted --mode cvar --n 5 --risk-weight 1.0 --alpha 0.8 --time-limit 120
```

Optimality or infeasibility in a restricted model refers only to the selected binary pattern/search space.

#### Scenario-count sensitivity

```bash
python -m src.experiments_q3 --name repro_neutral_n3 --mode neutral --n 3 --prices-only
python -m src.experiments_q3 --name repro_neutral_n10 --mode neutral --n 10 --prices-only
```

These runs use only the saved five-scenario price vector as a warm start because the scenario-dependent variables differ in dimension. Unless explicitly changed, the experiment runner uses a 600 s time limit and 1% relative MIP gap. Solver results can vary with hardware, Gurobi version and time limits. The reported ten-scenario run and the unrestricted chance runs at epsilon = 0.4 did not find an incumbent; this does not prove infeasibility.

#### Results and figures

The archived results are in `results/q3/`. For a successful experiment, `<name>_solver.csv` records solver information, `<name>_training.csv` gives scenario-level training results, `<name>_prices.csv` gives the 24 prices, `<name>.sol` stores the complete solution, `<name>_oos.csv` gives the test observations and `<name>_summary.csv` gives the test statistics. Runs without an incumbent save solver information only. Baseline evaluation files are also provided separately.

The four report plots compare the deterministic baseline, the three- and five-scenario policies, and (where relevant) the restricted CVaR policy. They can be regenerated from the archived data using:

```bash
python -m src.plotting_q3
```

This writes plots to `results/q3/figures/` without rerunning optimisation. The archived results should be used for the reported numerical comparisons rather than assuming a fresh time-limited solve returns the same incumbent.


## 3. Repository structure

```
main.py                    Entry point: loads a community and runs a question (--question, --mode)
src/
  data_loader.py           Starter package: load_community("base", day="d1") -> CommunityData (members + contract)
  scenario_generation.py   Starter package: preference scenarios of Question 3
  model_q1.py              CommunityModel: the models R, I and C as one parametrized LP (Gurobi)
  sensitivity_q1.py        Q1 contract sweeps (discount, cap, penalty, discount x cap)
  settlement_q1.py         Q1 limit-case validation, dual settlement, individual rationality, manager budget
  plotting_q1.py           Q1 figures
data/                      Input data of the starter package (unchanged; described in Section 4)
results/base/d1/Q1/        All outputs of Question 1 (committed, so the numbers can be checked without re-running)
requirements.txt, environment.yaml
```

## 4. Input data (starter package)

The rest of this README is the data documentation of the starter package, kept for reference.

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |



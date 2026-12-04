import argparse
import numpy as np
import pandas as pd
import gurobipy as gp

from pathlib import Path

from .model_q3 import StochasticDPModel
from .data_loader import load_community

from .scenario_generation import (
    load_json,
    draw_preference_scenarios
)

from .risk_q3 import (
    add_cvar,
    add_chance_constraint
)

from .evaluation_q3 import (
    load_prices,
    prepare_evaluation,
    evaluate_all,
    summarize_results
)


OUTPUT_DIR = Path("results/q3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def solve_experiment(
    name,
    n=5,
    seed=1,
    mode="neutral",
    alpha=0.8,
    risk_weight=0.5,
    epsilon=0.2,
    time_limit=600,
    warm_start=None,
    prices_only=False
):

    data = load_community("base", day="d1")

    app = load_json("appliance_params.json")
    com = load_json("params_community_base.json")
    pref = load_json(
        "preference_uncertainty_params.json"
    )

    scenarios = draw_preference_scenarios(
        app,
        com,
        pref,
        n=n,
        seed=seed,
        quantities=("profile",)
    )

    model = StochasticDPModel(
        data,
        scenarios,
        discriminate=False,
        bb=True,
        ir="I"
    )

    model.build()

    # Select stochastic formulation
    if mode == "cvar":

        add_cvar(
            model,
            alpha=alpha,
            risk_weight=risk_weight
        )

    elif mode == "chance":

        add_chance_constraint(
            model,
            epsilon=epsilon
        )

    elif mode != "neutral":

        raise ValueError(f"Unknown mode: {mode}")

    model.m.update()

    # Solver settings
    model.m.Params.TimeLimit = time_limit
    model.m.Params.MIPGap = 0.01
    model.m.Params.MIPFocus = 1
    model.m.Params.OutputFlag = 1

    # Load previous solution as warm start
    if warm_start is not None:

        if Path(warm_start).exists():

            if prices_only:

                start_prices = load_prices(warm_start)

                for h in model.T:
                    model.x[h].Start = start_prices[h]

                print(
                    "Price-only warm start loaded:",
                    warm_start
                )

            else:

                model.m.update()
                model.m.read(str(warm_start))

                print(
                    "Full solution warm start loaded:",
                    warm_start
                )

        else:

            print(
                "Warm start file not found:",
                warm_start
            )
        # Restricted optimization using the
    # binary decisions of the baseline solution

    if "restricted" in name:

        if warm_start is None or prices_only:
            raise ValueError(
                "Restricted optimization requires "
                "a full solution warm start."
            )

        model.m.update()

        fix_fraction = 1.0

        if "fix99" in name:
            fix_fraction = 0.99

        elif "fix95" in name:
            fix_fraction = 0.95

        elif "fix90" in name:
            fix_fraction = 0.90

        elif "fix80" in name:
            fix_fraction = 0.80

        free_names = set()

        if mode == "chance":

            free_names = {
                model.violation[s].VarName
                for s in model.S
            }

        candidates = []

        for var in model.m.getVars():

            if var.VType != gp.GRB.BINARY:
                continue

            if var.VarName in free_names:
                continue

            if var.Start == gp.GRB.UNDEFINED:
                continue

            candidates.append(var)

        rng = np.random.default_rng(42)

        n_fixed = int(
            fix_fraction * len(candidates)
        )

        selected = rng.choice(
            len(candidates),
            size=n_fixed,
            replace=False
        )

        for idx in selected:

            var = candidates[idx]

            value = round(var.Start)

            var.LB = value
            var.UB = value

        for var in model.m.getVars():

            var.Start = gp.GRB.UNDEFINED

        model.m.Params.DualReductions = 0

        model.m.update()

        print("\nRESTRICTED OPTIMIZATION")

        print("Fixing fraction:", fix_fraction)
        print("Fixed binaries:", n_fixed)

        print(
            "Remaining free binaries:",
            sum(
                var.VType == gp.GRB.BINARY
                and var.LB < var.UB
                for var in model.m.getVars()
            )
        )
    print("\nRunning experiment:", name)
    print("Scenarios:", n)
    print("Model:", mode)
    print("Variables:", model.m.NumVars)
    print("Binaries:", model.m.NumBinVars)
    print("Constraints:", model.m.NumConstrs)

    model.m.optimize()

    # Store solver information
    info = {
        "experiment": name,
        "mode": mode,
        "n": n,
        "seed": seed,
        "alpha": alpha,
        "risk_weight": risk_weight,
        "epsilon": epsilon,
        "status": model.m.Status,
        "solutions": model.m.SolCount,
        "runtime": model.m.Runtime,
        "variables": model.m.NumVars,
        "binaries": model.m.NumBinVars,
        "constraints": model.m.NumConstrs,
        "best_bound": model.m.ObjBound
    }

    if model.m.SolCount == 0:

        print(
            "No feasible solution found "
            "within the solver run."
        )

        pd.DataFrame([info]).to_csv(
            OUTPUT_DIR / f"{name}_solver.csv",
            index=False
        )

        model.m.dispose()

        return None

    # Save complete Gurobi solution immediately
    model.m.write(
        str(OUTPUT_DIR / f"{name}.sol")
    )

    # Extract optimized prices
    prices = np.array([
        model.x[h].X
        for h in model.T
    ])

    # Save optimized price profile
    pd.DataFrame({
        "hour": list(model.T),
        "price": prices
    }).to_csv(
        OUTPUT_DIR / f"{name}_prices.csv",
        index=False
    )

    # Extract objective and financial results
    info.update({
        "objective": model.m.ObjVal,
        "best_bound": model.m.ObjBound,
        "mip_gap": model.m.MIPGap,
        "expected_welfare":
            model.expected_welfare.getValue(),
        "expected_budget":
            model.expected_budget.getValue()
    })

    # Training budget results
    info["training_budget_loss_probability"] = sum(
        model.pi[s]
        for s in model.S
        if model.budget[s].getValue() < -1e-5
    )

    # Calculate training CVaR from scenario costs
    if mode == "cvar":

        scenario_costs = np.array([
            model.welfare_cost[s].getValue()
            for s in model.S
        ])

        probabilities = np.array([
            model.pi[s]
            for s in model.S
        ])

        probabilities = (
            probabilities / probabilities.sum()
        )

        order = np.argsort(scenario_costs)

        sorted_costs = scenario_costs[order]
        sorted_probs = probabilities[order]

        cumulative = np.cumsum(sorted_probs)
        cumulative[-1] = 1.0

        index = np.searchsorted(
            cumulative, alpha, side="left"
        )

        var = sorted_costs[index]

        cvar = var + np.dot(
            probabilities,
            np.maximum(scenario_costs - var, 0.0)
        ) / (1 - alpha)

        info["training_VaR"] = var
        info["training_CVaR"] = cvar

    if mode == "chance":

        info["allowed_violation_probability"] = epsilon

        info["permitted_violation_probability"] = sum(
            model.pi[s] * model.violation[s].X
            for s in model.S
        )

    # Save solver results
    pd.DataFrame([info]).to_csv(
        OUTPUT_DIR / f"{name}_solver.csv",
        index=False
    )

    # Save training scenario results
    rows = []

    for s in model.S:

        row = {
            "scenario": s,
            "probability": model.pi[s],
            "welfare_cost":
                model.welfare_cost[s].getValue(),
            "budget":
                model.budget[s].getValue(),
            "cap_exceedance": sum(
                model.Exc[s, h].X
                for h in model.T
            )
        }

        for i in model.I:

            row[f"IR_{i}"] = (
                model.mem[s, i].tc.getValue()
                - model.scenario_bench[s, i]["I"]
            )

        if mode == "chance":

            row["violation_allowed"] = (
                model.violation[s].X
            )

        rows.append(row)

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / f"{name}_training.csv",
        index=False
    )

    print("\nOPTIMIZATION RESULTS")

    for key, value in info.items():
        print(key, ":", value)

    print("\nOptimal prices:")
    print(np.round(prices, 4))

    model.m.dispose()

    return prices


def evaluate_experiment(name, prices, context):

    print("\nEvaluating:", name)

    df = evaluate_all(context, prices)

    summary = summarize_results(
        df,
        alpha=0.9
    )

    summary["experiment"] = name

    df.to_csv(
        OUTPUT_DIR / f"{name}_oos.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / f"{name}_summary.csv",
        index=False
    )

    print("\nOUT-OF-SAMPLE RESULTS")

    for key, value in summary.items():

        if key == "experiment":
            print(key, ":", value)

        else:
            print(f"{key}: {value:.4f}")

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--name",
        default="neutral_n5"
    )

    parser.add_argument(
        "--mode",
        choices=["neutral", "cvar", "chance"],
        default="neutral"
    )

    parser.add_argument(
        "--n",
        type=int,
        default=5
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--risk-weight",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--time-limit",
        type=int,
        default=600
    )

    parser.add_argument(
        "--warm-start",
        default="q3_solution_5scenarios_BB_IR_I.sol"
    )

    parser.add_argument(
        "--prices-only",
        action="store_true"
    )

    args = parser.parse_args()

    warm_start = None

    if Path(args.warm_start).exists():

        warm_start = args.warm_start

    # Use price-only warm starts if the scenario
    # count or seed differs from the original solution
    prices_only = (
        args.prices_only
        or args.n != 5
        or args.seed != 1
    )

    prices = solve_experiment(
        name=args.name,
        n=args.n,
        seed=args.seed,
        mode=args.mode,
        alpha=args.alpha,
        risk_weight=args.risk_weight,
        epsilon=args.epsilon,
        time_limit=args.time_limit,
        warm_start=warm_start,
        prices_only=prices_only
    )

    if prices is not None:

        context = prepare_evaluation(
            n=100,
            seed=2026
        )

        evaluate_experiment(
            args.name,
            prices,
            context
        )

    print("\nExperiment finished.")
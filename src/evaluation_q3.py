import numpy as np
import pandas as pd
import gurobipy as gp

from gurobipy import GRB

from .model_q2 import MemberLP, MemberSpec, VAR_NAMES
from .model_q3 import StochasticDPModel

from .data_loader import load_community

from .scenario_generation import (
    load_json,
    draw_preference_scenarios
)

def prepare_evaluation(n=100, seed=2026):

    data = load_community("base", day="d1")

    app = load_json("appliance_params.json")

    com = load_json(
        "params_community_base.json"
    )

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

    context = StochasticDPModel(
        data,
        scenarios,
        discriminate=False,
        bb=True,
        ir="I"
    )

    return context
def individual_responses(context, s, prices):

    responses = {}

    prices = np.asarray(prices, dtype=float)

    for i in context.I:

        data = context.scenario_data[s, i]

        member = MemberLP(data)

        result = member.solve(prices)

        responses[i] = result

    return responses
def load_prices(filename):

    prices = {}

    with open(filename, "r") as f:

        for line in f:

            parts = line.split()

            if len(parts) != 2:
                continue

            name, value = parts

            if name.startswith("x["):

                h = int(name[2:-1])

                prices[h] = float(value)

    return np.array(
        [prices[h] for h in range(24)]
    )
def evaluate_scenario(context, s, prices, tol=1e-6):

    prices = np.asarray(prices, dtype=float)

    responses = individual_responses(
        context, s, prices
    )

    m = gp.Model(f"evaluation_s{s}")
    m.Params.OutputFlag = 0

    T = context.T
    members = {}

    # Consumer variables and physical constraints
    for i in context.I:

        sp = context.scenario_specs[s, i]

        v = {nm: {} for nm in VAR_NAMES}

        for nm, h in sp.keys():

            v[nm][h] = m.addVar(
                lb=0.0,
                ub=sp.ub[nm][h],
                name=f"{nm}[{i},{h}]"
            )

        g = lambda nm, h: v[nm].get(h, 0.0)

        # Battery constraints
        if sp.has_bat:

            soc = lambda h: (
                sp.s0 if h in (0, sp.n)
                else v["s"][h]
            )

            for h in T:

                m.addConstr(
                    soc(h + 1) - soc(h)
                    - sp.eta_c * g("ch", h)
                    + g("dis", h) / sp.eta_d
                    == 0
                )

        # Minimum daily energy requirement
        m.addConstr(
            gp.quicksum(
                g("du", h) - g("dn", h)
                for h in T
            ) >= sp.egap
        )

        # Consumer net electricity exchange
        q = [
            sp.ref[h]
            + g("du", h)
            - g("dn", h)
            + g("ch", h)
            - g("dis", h)
            - g("pv", h)
            for h in T
        ]

        # Internal payments
        pay = gp.quicksum(
            prices[h] * q[h]
            for h in T
        )

        # PV generation cost and consumption disutility
        flex = gp.quicksum(
            sp.cPV * g("pv", h)
            + sp.cL * (
                g("du", h) + g("dn", h)
            )
            for h in T
        )

        tc = pay + flex

        # Preserve individual consumer optimality
        m.addConstr(
            tc <= responses[i].cost + tol,
            name=f"optimal_response[{i}]"
        )

        members[i] = {
            "q": q,
            "pay": pay,
            "flex": flex,
            "tc": tc
        }

    # Community grid variables
    Pimp = m.addVars(T, lb=0.0, name="Pimp")
    Pexp = m.addVars(T, lb=0.0, name="Pexp")
    Exc = m.addVars(T, lb=0.0, name="Exc")

    # Community power balance and cap exceedance
    for h in T:

        m.addConstr(
            gp.quicksum(
                members[i]["q"][h]
                for i in context.I
            ) == Pimp[h] - Pexp[h]
        )

        m.addConstr(
            Exc[h] >= Pimp[h] - context.cap[h]
        )

    # External grid costs
    dso = gp.quicksum(
        context.pi_imp[h] * Pimp[h]
        - context.pi_exp[h] * Pexp[h]
        + context.pen * Exc[h]
        for h in T
    )

    # Total flexibility costs
    flex_total = gp.quicksum(
        members[i]["flex"]
        for i in context.I
    )

    # Community objective
    m.setObjective(
        dso + flex_total,
        GRB.MINIMIZE
    )

    m.optimize()

    if m.Status != GRB.OPTIMAL:

        raise RuntimeError(
            f"Evaluation failed in scenario {s}: "
            f"status {m.Status}"
        )

    # Extract financial results
    collected = sum(
        members[i]["pay"].getValue()
        for i in context.I
    )

    dso_cost = dso.getValue()

    # Individual rationality gaps
    ir_gaps = {
        i: (
            members[i]["tc"].getValue()
            - context.scenario_bench[s, i]["I"]
        )
        for i in context.I
    }

    # Store scenario results
    result = {
        "scenario": s,
        "probability": context.pi[s],
        "welfare_cost": m.ObjVal,
        "dso_cost": dso_cost,
        "flex_cost": flex_total.getValue(),
        "collected": collected,
        "budget": collected - dso_cost,
        "cap_exceedance": sum(
            Exc[h].X for h in T
        ),
        "ir_violations": sum(
            gap > 1e-5
            for gap in ir_gaps.values()
        ),
        "ir_violation_total": sum(
            max(0.0, gap)
            for gap in ir_gaps.values()
        ),
        "ir_gaps": ir_gaps
    }

    m.dispose()

    return result


def evaluate_all(context, prices):

    rows = []

    for k, s in enumerate(context.S):

        result = evaluate_scenario(
            context, s, prices
        )

        ir_gaps = result.pop("ir_gaps")

        for i, gap in ir_gaps.items():

            result[f"IR_{i}"] = gap

        rows.append(result)

        if (k + 1) % 10 == 0:

            print(
                f"Evaluated {k + 1}/{len(context.S)} "
                "scenarios"
            )

    return pd.DataFrame(rows)


def summarize_results(df, alpha=0.9):

    if not 0 <= alpha < 1:
        raise ValueError("Alpha must be in [0, 1).")

    probabilities = df["probability"].to_numpy()
    probabilities = probabilities / probabilities.sum()

    costs = df["welfare_cost"].to_numpy()
    budgets = df["budget"].to_numpy()

    # Expected welfare cost
    mean_cost = np.dot(probabilities, costs)

    # Standard deviation
    std_cost = np.sqrt(
        np.dot(probabilities, (costs - mean_cost)**2)
    )

    # VaR
    order = np.argsort(costs)

    sorted_costs = costs[order]
    sorted_probs = probabilities[order]

    cumulative_probs = np.cumsum(sorted_probs)
    cumulative_probs[-1] = 1.0

    var_index = np.searchsorted(
        cumulative_probs, alpha, side="left"
    )

    var = sorted_costs[var_index]

    # CVaR
    cvar = var + np.dot(
        probabilities,
        np.maximum(costs - var, 0.0)
    ) / (1 - alpha)

    # Individual rationality
    ir_columns = [
        c for c in df.columns
        if c.startswith("IR_")
    ]

    ir = df[ir_columns].to_numpy()

    ir_frequency = np.dot(
        probabilities,
        (ir > 1e-5).mean(axis=1)
    )

    joint_ir_frequency = np.dot(
        probabilities,
        (ir > 1e-5).any(axis=1)
    )

    expected_ir_gaps = probabilities @ ir

    summary = {
        "mean_cost": mean_cost,
        "std_cost": std_cost,
        "worst_cost": costs.max(),
        "VaR": var,
        "CVaR": cvar,
        "mean_budget": np.dot(
            probabilities, budgets
        ),
        "worst_budget": budgets.min(),
        "budget_loss_frequency": 100 * np.dot(
            probabilities, budgets < -1e-5
        ),
        "mean_budget_deficit": np.dot(
            probabilities,
            np.maximum(-budgets, 0.0)
        ),
        "IR_violation_frequency": 100 * ir_frequency,
        "joint_IR_violation_frequency":
            100 * joint_ir_frequency,
        "mean_IR_violation_total": np.dot(
            probabilities,
            df["ir_violation_total"]
        ),
        "expected_IR_violating_consumers": int(
            np.sum(expected_ir_gaps > 1e-5)
        ),
        "mean_cap_exceedance": np.dot(
            probabilities,
            df["cap_exceedance"]
        )
    }

    return summary


if __name__ == "__main__":

    from pathlib import Path

    context = prepare_evaluation(
        n=100,
        seed=2026
    )

    prices = load_prices(
        "q3_debug_BB_IR_I.sol"
    )

    print("\nEvaluating deterministic prices...")

    df = evaluate_all(context, prices)

    summary = summarize_results(
        df,
        alpha=0.9
    )

    print("\nOUT-OF-SAMPLE RESULTS")

    for key, value in summary.items():

        print(f"{key}: {value:.4f}")

    output_dir = Path("results/q3")
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "deterministic_oos.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "deterministic_summary.csv",
        index=False
    )

    print("\nResults saved successfully.")
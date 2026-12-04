import gurobipy as gp
import numpy as np

from gurobipy import GRB

from .model_q3 import StochasticDPModel
from .data_loader import load_community
from .scenario_generation import (
    load_json,
    draw_preference_scenarios
)

def add_cvar(model, alpha=0.8, risk_weight=0.5):

    if not 0 <= alpha < 1:
        raise ValueError("Alpha must be in [0, 1).")

    if not 0 <= risk_weight <= 1:
        raise ValueError("Risk weight must be in [0, 1].")

    m = model.m
    S = model.S

    # VaR threshold
    eta = m.addVar(
        lb=-GRB.INFINITY,
        name="cvar_eta"
    )

    # Excess cost in each scenario
    z = m.addVars(
        S,
        lb=0.0,
        name="cvar_excess"
    )

    for s in S:

        m.addConstr(
            z[s] >= model.welfare_cost[s] - eta,
            name=f"cvar_constraint[{s}]"
        )

    # CVaR expression
    cvar = eta + (
        1 / (1 - alpha)
    ) * gp.quicksum(
        model.pi[s] * z[s]
        for s in S
    )

    # Mean-CVaR objective
    objective = (
        (1 - risk_weight) * model.expected_welfare
        + risk_weight * cvar
    )

    m.setObjective(objective, GRB.MINIMIZE)

    model.cvar = cvar
    model.cvar_eta = eta
    model.cvar_excess = z
    model.alpha = alpha
    model.risk_weight = risk_weight

    m.update()

    return model

def add_chance_constraint(model, epsilon=0.2, M=10000.0):

    if not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be in [0, 1].")

    if M <= 0:
        raise ValueError("M must be positive.")

    m = model.m
    S = model.S

    # Binary variables allowing budget violations
    v = m.addVars(
        S,
        vtype=GRB.BINARY,
        name="budget_violation"
    )

    # Scenario-specific budget constraints
    for s in S:

        m.addConstr(
            model.budget[s] >= -M * v[s],
            name=f"chance_budget[{s}]"
        )

    # Maximum allowed probability of violation
    m.addConstr(
        gp.quicksum(
            model.pi[s] * v[s]
            for s in S
        ) <= epsilon,
        name="chance_probability"
    )

    model.violation = v
    model.epsilon = epsilon

    m.update()

    return model

if __name__ == "__main__":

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
        n=5,
        seed=1,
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
    model.m.update()

    print("\nBefore chance constraint:")
    print("Variables:", model.m.NumVars)
    print("Constraints:", model.m.NumConstrs)
    print("Binaries:", model.m.NumBinVars)

def add_chance_constraint(model, epsilon=0.2):

    if not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be in [0, 1].")

    m = model.m
    S = model.S

    v = m.addVars(
        S,
        vtype=GRB.BINARY,
        name="budget_violation"
    )

    for s in S:

        m.addGenConstrIndicator(
            v[s],
            0,
            model.budget[s] >= 0,
            name=f"chance_budget[{s}]"
        )

    m.addConstr(
        gp.quicksum(
            model.pi[s] * v[s]
            for s in S
        ) <= epsilon,
        name="chance_probability"
    )

    model.violation = v
    model.epsilon = epsilon

    m.update()

    return model

    print("\nAfter chance constraint:")
    print("Variables:", model.m.NumVars)
    print("Constraints:", model.m.NumConstrs)
    print("Binaries:", model.m.NumBinVars)
from __future__ import annotations

import gurobipy as gp
import numpy as np
import pandas as pd
import copy
from .utils_q2 import q1_reference
from gurobipy import GRB
from .data_loader import load_community
from types import SimpleNamespace
from .model_q2 import VAR_NAMES

from .data_loader import (
    CommunityData,
    _member,
    _first_with,
    _day_profiles,
    DAYS,
)
from .model_q2 import MemberSpec, MemberLP, DPModel
class StochasticDPModel(DPModel):
    """Question 3: Two-stage stochastic dynamic pricing."""

    def __init__(self, data: CommunityData, scenarios, **kwargs):

        # Initialize common parameters from Q2
        ir_mode = kwargs.pop("ir", None)
        super().__init__(data, ir=None, **kwargs)
        self.ir = ir_mode

        # Initialize stochastic scenarios
        self.scenarios = scenarios
        self.S = range(len(scenarios))
# Scenario probabilities
        self.pi = {
        s: scenarios[s]["probability"]
            for s in self.S
        }
        # Validate scenario probabilities
        if not np.isclose(sum(self.pi.values()), 1.0):
            raise ValueError("Scenario probabilities must sum to 1.")

        # Scenario-specific consumer preferences
        self.scenario_members = {
            s: scenarios[s]["members"]
            for s in self.S
        }


        # Scenario-specific input data and member specifications
        self.scenario_data = {}
        self.scenario_specs = {}

                # Common market and grid data
        raw = data.raw
        week = raw["weekly_profiles"]
        day = data.day

        bus0 = _first_with(
            raw["bus_params"],
            "bus_id",
            data.connection_bus,
            "bus"
        )

        _, bus = _day_profiles(
            raw["appliance_params"],
            bus0,
            week,
            day
        )

        nxt = DAYS[(DAYS.index(day) + 1) % len(DAYS)]
        next_day = week["days"].get(nxt)

        # Loop over scenarios and consumers
        for s in self.S:
            for d in data.members:
                cid = d.consumer_id
                appliances = self.scenario_members[s][cid]

        # Build scenario-specific appliance catalogue
                catalogue = {
                    "loads": [],
                    "DERs": [],
                    "storages": []
                }

                for a in appliances.values():
                    if "load_id" in a:
                        catalogue["loads"].append(a)
                    elif "DER_id" in a:
                        catalogue["DERs"].append(a)
                    elif "storage_id" in a:
                        catalogue["storages"].append(a)
                # Build scenario-specific InputData
                ds = _member(
                    d.raw["consumer"],
                    catalogue,
                    bus,
                    next_day,
                    f"Q3_s{s}_{cid}"
                )

                # Store scenario-specific data and specifications
                self.scenario_data[s, cid] = ds
                self.scenario_specs[s, cid] = MemberSpec(ds)
           # Scenario-specific communities
        self.scenario_communities = {}

        for s in self.S:
            com_s = copy.deepcopy(data)

            com_s.members = [
                self.scenario_data[s, d.consumer_id]
                for d in data.members
            ]

            self.scenario_communities[s] = com_s
        # Scenario-specific benchmarks
        self.scenario_bench = {}

        for s in self.S:
            ref_s = q1_reference(
                self.scenario_communities[s],
                cache_dir=None
            )

            for i in self.I:
                self.scenario_bench[s, i] = ref_s["bench"][i]
 
    def _scenario_benchmark(self, s, i):
        b = self.scenario_bench[s, i]

        if self.ir == "R":
            return b["R"]

        if self.ir == "I":
            return b["I"]

        return min(b["R"], b["I"])
    def _add_member(self, sp: MemberSpec, x, s):
        m, n, T = self.m, self.n, self.T
        i = f"S{s},{sp.id}"
        v = {nm: {} for nm in VAR_NAMES}
        for nm, h in sp.keys():
            v[nm][h] = m.addVar(lb=0.0, ub=sp.ub[nm][h], name=f"{nm}[{i},{h}]")
        g = lambda nm, h: v[nm].get(h, 0.0)
        soc = lambda h: sp.s0 if h in (0, n) else v["s"][h]

        # prices faced by the member (uniform, or uniform + a member-specific deviation)
        if self.discriminate:
            dpl = m.addVars(T, lb=0.0, name=f"dpl[{i}]")
            dmi = m.addVars(T, lb=0.0, name=f"dmi[{i}]")
            xi = [x[h] + dpl[h] - dmi[h] for h in T]
            for h in T:                                              # the member price stays within the price bounds
                m.addConstr(xi[h] >= self.price_bounds[0])
                m.addConstr(xi[h] <= self.price_bounds[1])
            disc = gp.quicksum(dpl[h] + dmi[h] for h in T)
        else:
            xi, disc = [x[h] for h in T], 0.0

        # primal feasibility
        q = m.addVars(T, lb=-GRB.INFINITY, name=f"q[{i}]")
        for h in T:
            m.addConstr(q[h] == sp.ref[h] + g("du", h) - g("dn", h) + g("ch", h) - g("dis", h) - g("pv", h))
        if sp.has_bat:
            for h in T:
                m.addConstr(soc(h + 1) - soc(h) - sp.eta_c * g("ch", h) + g("dis", h) / sp.eta_d == 0.0)
        emin_slack = gp.quicksum(g("du", h) - g("dn", h) for h in T) - sp.egap
        m.addConstr(emin_slack >= 0.0)

        # dual variables and stationarity
        nu_max, phi_max, lu = self._dual_bounds(sp)
        nu = m.addVar(lb=0.0, ub=nu_max, name=f"nu[{i}]")
        phi = m.addVars(T, lb=-phi_max, ub=phi_max, name=f"phi[{i}]") if sp.has_bat else None
        lo, up = {}, {}
        for nm, h in sp.keys():
            lo[nm, h] = m.addVar(lb=0.0, ub=lu[nm][0], name=f"lo_{nm}[{i},{h}]")
            up[nm, h] = m.addVar(lb=0.0, ub=lu[nm][1], name=f"up_{nm}[{i},{h}]")
            m.addConstr(lo[nm, h] - up[nm, h] == sp.red_cost(nm, h, xi[h], nu, phi))

        # complementarity: lo*(y - 0) = 0 ; up*(ub - y) = 0 ; nu*(daily energy slack) = 0
        if self.compl != "sd":
            for nm, h in sp.keys():
                ub = sp.ub[nm][h]
                zl = self._comp(lo[nm, h], v[nm][h], ub, lu[nm][0], f"lo_{nm}_{i}_{h}")
                zu = self._comp(up[nm, h], ub - v[nm][h], ub, lu[nm][1], f"up_{nm}_{i}_{h}")
                if zl is not None:
                    m.addConstr(zl + zu <= 1)           # a variable cannot sit at both of its bounds
            self._comp(nu, emin_slack, float(sp.U.sum() - sp.egap), nu_max, f"nu_{i}")

        # cost of the member by strong duality: TC = dual objective (linear in the dual variables)
        tc = gp.quicksum(xi[h] * sp.ref[h] for h in T) + nu * sp.egap \
            - gp.quicksum(up[k] * sp.ub[k[0]][k[1]] for k in up)
        if sp.has_bat:
            tc = tc + sp.s0 * (phi[n - 1] - phi[0])
        flex = gp.quicksum(sp.cPV * g("pv", h) + sp.cL * (g("du", h) + g("dn", h)) for h in T)
        if self.compl == "sd":                           # strong duality instead of complementarity (bilinear x*q)
            m.addQConstr(gp.quicksum(xi[h] * q[h] for h in T) + flex == tc, name=f"strong_duality[{i}]")
        return SimpleNamespace(v=v, q=q, nu=nu, phi=phi, lo=lo, up=up, tc=tc, nu_max=nu_max, phi_max=phi_max, lu=lu, flex=flex, pay=tc - flex, xi=xi, disc=disc)

    
    def build(self):
        m, n, T = self.m, self.n, self.T
        S = self.S
        xlo, xhi = self.price_bounds

        # First-stage decision variable
        self.x = m.addVars(T, lb=xlo, ub=xhi, name="x")

        # Second-stage decision variables
        self.Pimp = m.addVars(S, T, lb=0.0, name="Pimp")
        self.Pexp = m.addVars(S, T, lb=0.0, name="Pexp")
        self.Exc = m.addVars(S, T, lb=0.0, name="Exc")

        # Scenario-specific member blocks
        self.mem = {}

        for s in S:
            for i in self.I:
                sp = self.scenario_specs[s, i]
                self.mem[s, i] = self._add_member(sp, self.x, s)

        # Community energy balance
        for s in S:
            for h in T:
                m.addConstr(
                    gp.quicksum(self.mem[s, i].q[h] for i in self.I)
                    == self.Pimp[s, h] - self.Pexp[s, h]
                )
        # DSO capacity constraint
        for s in S:
            for h in T:
                m.addConstr(
                    self.Exc[s, h] >= self.Pimp[s, h] - self.cap[h]
                )       
        # Scenario-specific DSO cost
        self.dso = {}

        for s in S:
            self.dso[s] = gp.quicksum(
                self.pi_imp[h] * self.Pimp[s, h]
                - self.pi_exp[h] * self.Pexp[s, h]
                + self.pen * self.Exc[s, h]
                for h in T
            )
        # Scenario-specific flexibility cost
        self.flex = {}

        for s in S:
            self.flex[s] = gp.quicksum(
                self.mem[s, i].flex
                for i in self.I
            )          
        # Scenario-specific welfare cost
        self.welfare_cost = {}

        for s in S:
            self.welfare_cost[s] = (
                self.dso[s] + self.flex[s]
            )
        # Expected welfare cost
        self.expected_welfare_cost = gp.quicksum(
            self.pi[s] * self.welfare_cost[s]
            for s in S
        )

        # Objective function
        m.setObjective(
            self.expected_welfare_cost,
            GRB.MINIMIZE
        )
        # Scenario-specific collected payments
        self.collected = {}

        for s in S:
            self.collected[s] = gp.quicksum(
                self.mem[s, i].pay
                for i in self.I
            )

        # Scenario-specific budget balance
        self.budget = {}

        for s in S:
            self.budget[s] = (
                self.collected[s] - self.dso[s]
            )

        # Expected budget balance
        self.expected_budget = gp.quicksum(
            self.pi[s] * self.budget[s]
            for s in S
        )
                # Exact grid-interface constraints
        if self.bb:
            Mq = 100.0

            y = m.addVars(S, T, vtype=GRB.BINARY, name="y_import")
            w = m.addVars(S, T, vtype=GRB.BINARY, name="w_exceed")

            for s in S:
                for h in T:
                    m.addConstr(self.Pimp[s, h] <= Mq * y[s, h])
                    m.addConstr(self.Pexp[s, h] <= Mq * (1 - y[s, h]))
                    m.addConstr(self.Exc[s, h] <= Mq * w[s, h])
                    m.addConstr(
                        self.Exc[s, h] <= self.Pimp[s, h]
                        - self.cap[h] + Mq * (1 - w[s, h])
                    )
        # Expected budget balance constraint
        if self.bb:
            m.addConstr(
                self.expected_budget == 0.0,
                name="expected_budget_balance"
            )
        # Expected individual rationality
        if self.ir is not None:
            for i in self.I:
                expected_tc = gp.quicksum(
                    self.pi[s] * self.mem[s, i].tc
                    for s in S
                )

                expected_benchmark = sum(
                    self.pi[s] * self._scenario_benchmark(s, i)
                    for s in S
                )

                m.addConstr(
                    expected_tc <= expected_benchmark,
                    name=f"expected_IR[{i}]"
                )
        # Expected objective function
        self.expected_welfare = gp.quicksum(
            self.pi[s] * (
                self.dso[s] + self.flex[s]
            )
            for s in S
        )

        m.setObjective(
            self.expected_welfare,
            GRB.MINIMIZE
        )
from .data_loader import load_community


from .scenario_generation import (
    load_json,
    draw_preference_scenarios,
)



if __name__ == "__main__":

    data = load_community("base", day="d1")

    app = load_json("appliance_params.json")
    com = load_json("params_community_base.json")
    pref = load_json("preference_uncertainty_params.json")

    scenarios = draw_preference_scenarios(
        app,
        com,
        pref,
        n=5,
        seed=1,
        quantities=("profile",)
    )

    print("Number of scenarios:", len(scenarios))
    print("Number of consumers:", len(data.members))
    print("Total probability:",
          sum(s["probability"] for s in scenarios))

    model = StochasticDPModel(
        data,
        scenarios,
        discriminate=False,
        bb=True,
        ir="I"
    )

    print("Scenario InputData:", len(model.scenario_data))
    print("Scenario MemberSpec:", len(model.scenario_specs))
        # Check scenario-specific consumer preferences
    for s in model.S:
        sp = model.scenario_specs[s, "C1"]

        print(
            "Scenario:", s,
            "| Reference energy:", round(sp.ref.sum(), 3),
            "| Minimum energy:", round(sp.ref.sum() + sp.egap, 3),
            "| Disutility:", sp.cL
        )
    model.build()
    model.m.update()
    total_benchmark = sum(
        model.pi[s] * model._scenario_benchmark(s, i)
        for s in model.S
        for i in model.I
    )

    print("Total expected benchmark:", total_benchmark)

    print("First-stage price variables:", len(model.x))
    print("Import variables:", len(model.Pimp))
    print("Export variables:", len(model.Pexp))
    print("Excess variables:", len(model.Exc))
    print("Consumer blocks:", len(model.mem))
    print("Total variables:", model.m.NumVars)
    print("Total constraints:", model.m.NumConstrs)
    print("Scenario communities:", len(model.scenario_communities))

    for s in model.S:
        print(
            "Scenario:", s,
            "| Members:", len(model.scenario_communities[s].members)
        )
    print("Scenario benchmarks:", len(model.scenario_bench))

    for s in model.S:
        print(
            "Scenario:", s,
            "| C1 benchmark:", model.scenario_bench[s, "C1"]
        )    
    # First stochastic optimization test
    model.m.Params.TimeLimit = 600
    model.m.Params.MIPGap = 0.001
    model.m.Params.MIPFocus = 1
    model.m.Params.OutputFlag = 1

        # Optional warm start
    from pathlib import Path

    warm_start_file = Path("q3_debug_BB_IR_I.sol")

    if warm_start_file.exists():
        model.m.update()

        with open(warm_start_file, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[0].startswith("x["):
                    var = model.m.getVarByName(parts[0])
                    if var is not None:
                        var.Start = float(parts[1])

        print("Warm start loaded.")
    else:
        print("No warm start file found.")

    # Solve the stochastic optimization model
    model.m.optimize()

    if model.m.SolCount == 0:
        print("No feasible solution found.")
        raise SystemExit(1)

    values = {
        var.VarName: var.X
        for var in model.m.getVars()
    }

    def evaluate(expr):
        return expr.getConstant() + sum(
            expr.getCoeff(k) *
            values[expr.getVar(k).VarName]
            for k in range(expr.size())
        )

    print("\n--- Q3 RESULTS ---")
    print("Expected welfare:", evaluate(model.expected_welfare))
    print("Expected budget:", evaluate(model.expected_budget))

    for s in model.S:
        print(
            "Scenario:", s,
            "| Welfare:", evaluate(model.welfare_cost[s]),
            "| Budget:", evaluate(model.budget[s])
        )

    print("\n--- INDIVIDUAL RATIONALITY ---")

    for i in model.I:
        cost = sum(
            model.pi[s] * evaluate(model.mem[s, i].tc)
            for s in model.S
        )

        benchmark = sum(
            model.pi[s] * model._scenario_benchmark(s, i)
            for s in model.S
        )

        print(
            i,
            "| Cost:", round(cost, 6),
            "| Benchmark:", round(benchmark, 6),
            "| IR satisfied:", cost <= benchmark + 1e-5
        )
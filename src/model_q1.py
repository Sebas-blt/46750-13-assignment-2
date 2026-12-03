from __future__ import annotations

import gurobipy as gp
import numpy as np
import pandas as pd

from gurobipy import GRB
from .data_loader import CommunityData, InputData

# An hour counts as congested only if the import exceeds the cap by more than this (kWh). The shares of the contract
# file are rounded, so under I the members' caps add up to the community cap only up to ~1e-5 kW
EXCEEDANCE_TOL_KWH = 1e-3

class CommunityModel:

    def __init__(self, data: CommunityData, mode="R", verbose=False):

        self.data = data
        self.mode = mode
        self.I = data.member_ids
        self.T = range(data.members[0].n_hours)

        self.m = gp.Model(f"Community_{mode}")
        self.m.Params.OutputFlag = 1 if verbose else 0

        self.var = {}
        self.con = {}

    def build(self):

        m = self.m
        I = self.I
        T = self.T

        members = {d.consumer_id: d for d in self.data.members}

        # DSO contract parameters
        contract = self.data.contract
        beta = contract.tariff_discount_ratio
        alpha = contract.penalty_DKK_per_kWh
        cap_i = contract.individual_capacity_limit_kW
            # Community case
        cap_c = contract.capacity_limit_kW

        # Consumer decision variables
        self.var["import"] = m.addVars(I, T, lb=0.0, name="import")
        self.var["export"] = m.addVars(I, T, lb=0.0, name="export")
        self.var["load"] = m.addVars(I, T, lb=0.0, name="load")
        self.var["pv"] = m.addVars(I, T, lb=0.0, name="pv")
        self.var["dev_up"] = m.addVars(I, T, lb=0.0, name="dev_up")
        self.var["dev_dn"] = m.addVars(I, T, lb=0.0, name="dev_dn")

        # Battery decision variables
        self.var["charge"] = m.addVars(I, T, lb=0.0, name="charge")
        self.var["discharge"] = m.addVars(I, T, lb=0.0, name="discharge")
        self.var["soc"] = m.addVars(I, range(len(T) + 1), lb=0.0, name="soc")

        # Individual contract decision variables
        if self.mode == "I":
            self.var["exceedance"] = m.addVars(I, T, lb=0.0, name="exceedance")

        # Community contract decision variables
        if self.mode == "C":
            self.var["community_import"] = m.addVars(T, lb=0.0, name="community_import")
            self.var["community_export"] = m.addVars(T, lb=0.0, name="community_export")
            self.var["community_exceedance"] = m.addVars(T, lb=0.0, name="community_exceedance")

        # Variable aliases
        imp = self.var["import"]
        exp = self.var["export"]
        load = self.var["load"]
        pv = self.var["pv"]
        dev_up = self.var["dev_up"]
        dev_dn = self.var["dev_dn"]
        ch = self.var["charge"]
        dis = self.var["discharge"]
        soc = self.var["soc"]

        # Objective function: Reference model R
        if self.mode == "R":
            m.setObjective(
                gp.quicksum(
                    (d.energy_price[t] + d.import_tariff) * imp[d.consumer_id, t]
                    - (d.energy_price[t] - d.export_tariff) * exp[d.consumer_id, t]
                    + d.pv_marginal_cost * pv[d.consumer_id, t]
                    + d.linear_disutility * (dev_up[d.consumer_id, t] + dev_dn[d.consumer_id, t])
                    for d in self.data.members for t in T
                ), GRB.MINIMIZE
            )

        # Objective function: Individual model I
        elif self.mode == "I":
            m.setObjective(
                gp.quicksum(
                    (d.energy_price[t] + (1-beta)*d.import_tariff) * imp[d.consumer_id, t]
                    - (d.energy_price[t] - (1-beta)*d.export_tariff) * exp[d.consumer_id, t]
                    + d.pv_marginal_cost * pv[d.consumer_id, t]
                    + d.linear_disutility * (dev_up[d.consumer_id, t] + dev_dn[d.consumer_id, t])
                    + (alpha + beta*d.import_tariff) * self.var["exceedance"][d.consumer_id, t]
                    for d in self.data.members for t in T
                ), GRB.MINIMIZE
            )

        # Objective function: Community model C
        elif self.mode == "C":
            m.setObjective(
                gp.quicksum(
                    (members[I[0]].energy_price[t] + (1-beta)*members[I[0]].import_tariff) * self.var["community_import"][t]
                    - (members[I[0]].energy_price[t] - (1-beta)*members[I[0]].export_tariff) * self.var["community_export"][t]
                    + (alpha + beta*members[I[0]].import_tariff) * self.var["community_exceedance"][t]
                    for t in T
                )
                + gp.quicksum(
                    d.pv_marginal_cost * pv[d.consumer_id, t]
                    + d.linear_disutility * (dev_up[d.consumer_id, t] + dev_dn[d.consumer_id, t])
                    for d in self.data.members for t in T
                ), GRB.MINIMIZE
            )
        
        else:
            raise NotImplementedError(f"Model {self.mode} not implemented yet.")

        # Individual energy balance
        self.con["balance"] = m.addConstrs(
            (load[i, t] + exp[i, t] + ch[i, t] == imp[i, t] + pv[i, t] + dis[i, t]
             for i in I for t in T), name="balance"
        )

        # Hourly load bounds
        self.con["load_min"] = m.addConstrs(
            (load[i, t] >= members[i].load_lower_kWh[t]
             for i in I for t in T), name="load_min"
        )
        self.con["load_max"] = m.addConstrs(
            (load[i, t] <= members[i].load_upper_kWh[t]
             for i in I for t in T), name="load_max"
        )

        # Absolute deviation linearization
        self.con["deviation"] = m.addConstrs(
            (load[i, t] == members[i].reference_load[t] + dev_up[i, t] - dev_dn[i, t]
             for i in I for t in T), name="deviation"
        )

        # Minimum daily energy requirement
        self.con["minimum_daily_energy"] = m.addConstrs(
            (gp.quicksum(load[i, t] for t in T) >= members[i].min_daily_energy_kWh
             for i in I), name="minimum_daily_energy"
        )

        # PV generation limits
        self.con["pv_max"] = m.addConstrs(
            (pv[i, t] <= members[i].pv_available[t]
             for i in I for t in T), name="pv_max"
        )

        # Battery constraints
        for d in self.data.members:
            i = d.consumer_id

            if d.has_battery:

                # Charging and discharging limits
                m.addConstrs((ch[i, t] <= d.battery_max_charge_kW for t in T), name=f"charge_max_{i}")
                m.addConstrs((dis[i, t] <= d.battery_max_discharge_kW for t in T), name=f"discharge_max_{i}")

                # Storage capacity
                m.addConstrs((soc[i, t] <= d.battery_capacity_kWh for t in range(len(T) + 1)), name=f"soc_max_{i}")

                # State of charge evolution
                m.addConstrs(
                    (soc[i, t + 1] == soc[i, t] + d.battery_charging_efficiency * ch[i, t]
                     - dis[i, t] / d.battery_discharging_efficiency for t in T), name=f"soc_balance_{i}"
                )

                # Initial and final state of charge
                m.addConstr(soc[i, 0] == d.battery_initial_soc_kWh, name=f"soc_initial_{i}")
                m.addConstr(soc[i, len(T)] == soc[i, 0], name=f"soc_final_{i}")

            else:

                # Consumers without battery
                for t in T:
                    ch[i, t].UB = 0.0
                    dis[i, t].UB = 0.0

                for t in range(len(T) + 1):
                    soc[i, t].UB = 0.0

        # Constraints for individual contract model I
        if self.mode == "I":
            # Exceedance constraints for model I
            self.con["individual_cap"] = m.addConstrs(
                (imp[i,t] <= cap_i[i][t] + self.var["exceedance"][i,t] for i in I for t in T),
                name = "individual_cap"
            )

        # Constraints for community contract model C
        if self.mode == "C":
            # Community energy balance
            self.con["community_balance"] = m.addConstrs(
                (gp.quicksum(imp[i,t] - exp[i,t] for i in I)
                == self.var["community_import"][t] - self.var["community_export"][t]
                for t in T), name="community_balance"
            )
            # Community capacity constraint
            self.con["community_cap"] = m.addConstrs(
                (self.var["community_import"][t] <= cap_c[t] + self.var["community_exceedance"][t]
                for t in T), name="community_cap"
            )

        m.update()
        return self

    def solve(self):

        self.m.optimize()

        if self.m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Optimization failed: {self.m.Status}")

        return self._extract_results()

    def _extract_results(self):

        # Individual hourly results
        rows = []

        for i in self.I:
            for t in self.T:
                row = {"consumer_id": i, "hour": t}

                for name, variable in self.var.items():
                    if name.startswith("community_"):
                        continue
                    row[name] = variable[i, t].X

                rows.append(row)

        individual = pd.DataFrame(rows)

        # Consumer characteristics
        individual["archetype"] = individual["consumer_id"].map(
            {d.consumer_id: d.archetype for d in self.data.members}
        )

        individual["c_L"] = individual["consumer_id"].map(
            {d.consumer_id: d.linear_disutility for d in self.data.members}
        )

        # Flexibility metrics
        individual["abs_deviation"] = individual["dev_up"] + individual["dev_dn"]

        individual["disutility"] = individual["c_L"] * individual["abs_deviation"]

        # Aggregated hourly results
        community = individual.groupby("hour")[
            ["import", "export", "load", "pv", "charge", "discharge"]
        ].sum()

        if self.mode == "C":
            community["import"] = [self.var["community_import"][t].X for t in self.T]
            community["export"] = [self.var["community_export"][t].X for t in self.T]

        # Contract cap (reference only in model R)
        community["cap"] = self.data.contract.capacity_limit_kW
        community["exceedance"] = np.maximum(community["import"] - community["cap"], 0.0)

        # Physical feeder flows
        community["net_flow"] = community["import"] - community["export"]
        community["net_import"] = np.maximum(community["net_flow"], 0.0)
        community["net_export"] = np.maximum(-community["net_flow"], 0.0)
        community["net_exceedance"] = np.maximum(community["net_import"] - community["cap"], 0.0)

        # Summary metrics
        summary = {
            "cost_DKK": self.m.ObjVal,
            "daily_import_kWh": community["import"].sum(),
            "peak_import_kW": community["import"].max(),
            "exceedance_kWh": community["exceedance"].sum(),
            "congested_hours": (community["exceedance"] > EXCEEDANCE_TOL_KWH).sum(),
            "daily_net_import_kWh": community["net_import"].sum(),
            "daily_net_export_kWh": community["net_export"].sum(),
            "peak_net_import_kW": community["net_import"].max(),
            "net_exceedance_kWh": community["net_exceedance"].sum(),
            "max_net_exceedance_kW": community["net_exceedance"].max(),
            "net_congested_hours": (community["net_exceedance"] > EXCEEDANCE_TOL_KWH).sum(),
            "net_hours_within_cap": (community["net_exceedance"] <= EXCEEDANCE_TOL_KWH).sum(),
            "net_peak_hour": community["net_import"].idxmax(),
            "total_disutility_DKK": individual["disutility"].sum(),
            "total_abs_deviation_kWh": individual["abs_deviation"].sum(),
            "total_consumption_kWh": individual["load"].sum(),
        }

        # Individual contract results
        if self.mode == "I":
            summary["individual_exceedance_kWh"] = individual["exceedance"].sum()
            summary["penalty_DKK"] = self.data.contract.penalty_DKK_per_kWh * individual["exceedance"].sum()

        # Community contract results
        if self.mode == "C":
            summary["penalty_DKK"] = self.data.contract.penalty_DKK_per_kWh * community["exceedance"].sum()

        return {"individual": individual, "community": community, "summary": summary}
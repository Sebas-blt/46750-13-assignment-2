import numpy as np
import pandas as pd
from pathlib import Path

from .data_loader import load_community
from .model_q1 import CommunityModel


def run_settlement(com):

    results = {}
    models = {}

    # Solve all three models
    for mode in ["R", "I", "C"]:
        models[mode] = CommunityModel(com, mode=mode).build()
        results[mode] = models[mode].solve()

    # Internal hourly prices
    model_C = models["C"]
    prices = np.array([-model_C.con["community_balance"][t].Pi for t in model_C.T])
    cap_duals = np.array([-model_C.con["community_cap"][t].Pi for t in model_C.T])

    beta = com.contract.tariff_discount_ratio
    alpha = com.contract.penalty_DKK_per_kWh

    rows = []
    hourly_rows = []

    # Individual costs
    for d in com.members:

        i = d.consumer_id
        row = {"consumer_id": i, "archetype": d.archetype, "slope_class": d.slope_class}

        for mode in ["R", "I", "C"]:

            individual = results[mode]["individual"]
            hourly = individual[individual["consumer_id"] == i].sort_values("hour").copy()

            imp = hourly["import"].to_numpy()
            exp = hourly["export"].to_numpy()
            net = imp - exp

            pv_cost = d.pv_marginal_cost * hourly["pv"].sum()
            disutility = hourly["disutility"].sum()

            penalty = 0.0

            if mode == "R":
                payment = (d.energy_price + d.import_tariff) * imp - (d.energy_price - d.export_tariff) * exp

            elif mode == "I":
                payment = (d.energy_price + (1-beta) * d.import_tariff) * imp - (d.energy_price - (1-beta) * d.export_tariff) * exp
                payment += beta * d.import_tariff * hourly["exceedance"].to_numpy()
                penalty = alpha * hourly["exceedance"].sum()

            elif mode == "C":
                payment = prices * net

            total_cost = payment.sum() + pv_cost + disutility + penalty

            row[f"payment_{mode}_DKK"] = payment.sum()
            row[f"pv_cost_{mode}_DKK"] = pv_cost
            row[f"disutility_{mode}_DKK"] = disutility
            row[f"penalty_{mode}_DKK"] = penalty
            row[f"cost_{mode}_DKK"] = total_cost

            hourly["mode"] = mode
            hourly["net_consumption"] = net
            hourly["payment_DKK"] = payment
            hourly_rows.append(hourly)

        # Individual rationality
        row["benefit_C_vs_R_DKK"] = row["cost_R_DKK"] - row["cost_C_DKK"]
        row["benefit_C_vs_I_DKK"] = row["cost_I_DKK"] - row["cost_C_DKK"]

        row["IR_vs_R"] = row["benefit_C_vs_R_DKK"] >= -1e-6
        row["IR_vs_I"] = row["benefit_C_vs_I_DKK"] >= -1e-6

        rows.append(row)

    settlement = pd.DataFrame(rows)

    # Community manager budget
    community = results["C"]["community"].copy()

    community["internal_price"] = prices
    community["cap_shadow_price"] = cap_duals
    community["day_ahead_price"] = com.energy_price
    community["discounted_import_price"] = com.energy_price + (1-beta) * com.import_tariff
    community["discounted_export_price"] = com.energy_price - (1-beta) * com.export_tariff

    community["payments_collected"] = prices * community["net_flow"]
    community["energy_cost"] = com.energy_price * community["net_flow"]
    community["tariff_cost"] = (1-beta) * (com.import_tariff * community["import"] + com.export_tariff * community["export"]) + beta * com.import_tariff * community["exceedance"]
    community["penalty_cost"] = alpha * community["exceedance"]

    community["external_cost"] = community["energy_cost"] + community["tariff_cost"] + community["penalty_cost"]
    community["manager_budget"] = community["payments_collected"] - community["external_cost"]

    budget = {
        "payments_collected_DKK": community["payments_collected"].sum(),
        "energy_cost_DKK": community["energy_cost"].sum(),
        "tariff_cost_DKK": community["tariff_cost"].sum(),
        "penalty_cost_DKK": community["penalty_cost"].sum(),
        "external_cost_DKK": community["external_cost"].sum(),
        "manager_budget_DKK": community["manager_budget"].sum(),
        "members_satisfying_IR_vs_R": settlement["IR_vs_R"].sum(),
        "members_satisfying_IR_vs_I": settlement["IR_vs_I"].sum()
    }

    # Consistency checks
    assert np.isclose(settlement["cost_R_DKK"].sum(), results["R"]["summary"]["cost_DKK"])
    assert np.isclose(settlement["cost_I_DKK"].sum(), results["I"]["summary"]["cost_DKK"])
    assert np.isclose(settlement["cost_C_DKK"].sum() - budget["manager_budget_DKK"], results["C"]["summary"]["cost_DKK"])
    assert np.isclose(settlement["payment_C_DKK"].sum(), budget["payments_collected_DKK"])

    return settlement, community, budget, pd.concat(hourly_rows, ignore_index=True)


if __name__ == "__main__":

    com = load_community("base", day="d1")

    # Limit case validation
    reference = CommunityModel(com, mode="R").build()
    reference.solve()

    central = CommunityModel(com, mode="C").build()

    # Remove community cap
    central.m.remove(list(central.con["community_cap"].values()))

    # Apply reference objective coefficients to individual flows
    for name, variables in reference.var.items():
        for key, variable in variables.items():
            central.var[name][key].Obj = variable.Obj

    # Remove external exchange costs
    for name in ["community_import", "community_export", "community_exceedance"]:
        for variable in central.var[name].values():
            variable.Obj = 0.0

    central.m.update()
    central.solve()

    print("Reference cost:", reference.m.ObjVal)
    print("Central limit case cost:", central.m.ObjVal)

    assert np.isclose(reference.m.ObjVal, central.m.ObjVal, atol=1e-6, rtol=0)

    print("Limit case validation: PASSED")

    settlement, community, budget, hourly = run_settlement(com)

    out = Path(__file__).resolve().parents[1] / "results" / "base" / "d1" / "Q1" / "settlement"
    out.mkdir(parents=True, exist_ok=True)

    settlement.to_csv(out / "individual_settlement.csv", index=False)
    community.to_csv(out / "hourly_settlement.csv")
    pd.DataFrame([budget]).to_csv(out / "manager_budget.csv", index=False)
    hourly.to_csv(out / "individual_hourly.csv", index=False)

    print("\nINDIVIDUAL SETTLEMENT\n")
    print(settlement.round(4).to_string(index=False))

    print("\nMANAGER BUDGET\n")
    for key, value in budget.items():
        print(f"{key:35s}: {value:.4f}")

    print(f"\nResults saved in: {out}")
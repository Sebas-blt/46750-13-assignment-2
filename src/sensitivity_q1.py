import argparse
import copy
import numpy as np
import pandas as pd
from pathlib import Path

from .data_loader import load_community
from .model_q1 import CommunityModel, EXCEEDANCE_TOL_KWH


# Calculate comparison metrics relative to R
def calculate_metrics(summary, reference):

    row = summary.copy()

    cost_R = reference["cost_DKK"]
    peak_R = reference["peak_net_import_kW"]
    exceedance_R = reference["net_exceedance_kWh"]

    # Community perspective
    row["savings_DKK"] = cost_R - row["cost_DKK"]
    row["savings_pct"] = row["savings_DKK"] / cost_R * 100 if cost_R != 0 else np.nan

    # DSO perspective
    row["peak_reduction_kW"] = peak_R - row["peak_net_import_kW"]
    row["peak_reduction_pct"] = row["peak_reduction_kW"] / peak_R * 100 if peak_R != 0 else np.nan
    row["exceedance_reduction_kWh"] = exceedance_R - row["net_exceedance_kWh"]
    row["exceedance_reduction_pct"] = row["exceedance_reduction_kWh"] / exceedance_R * 100 if exceedance_R != 0 else np.nan

    return row


# Modify contract parameters
def modify_contract(com, parameter, value):

    scenario = copy.deepcopy(com)
    contract = scenario.contract

    if parameter == "discount":
        contract.tariff_discount_ratio = value

    elif parameter == "cap":

        contract.capacity_limit_kW = com.contract.capacity_limit_kW * value
        contract.capacity_limit_daily_energy_kWh = contract.capacity_limit_kW.sum()
        contract.capacity_limit_daily_energy_factor = com.contract.capacity_limit_daily_energy_factor * value

        # Update individual caps using the original shares
        contract.individual_capacity_limit_kW = {
            i: contract.share[i] * contract.capacity_limit_kW
            for i in scenario.member_ids
        }

    elif parameter == "penalty":
        contract.penalty_DKK_per_kWh = value

    else:
        raise ValueError(f"Unknown parameter: {parameter}")

    return scenario


# Update reference metrics for the modified cap
def update_reference(reference, scenario):

    summary = reference["summary"].copy()
    community = reference["community"]
    cap = scenario.contract.capacity_limit_kW

    exceedance = np.maximum(community["import"].to_numpy() - cap, 0)
    net_exceedance = np.maximum(community["net_import"].to_numpy() - cap, 0)

    summary["exceedance_kWh"] = exceedance.sum()
    summary["congested_hours"] = (exceedance > EXCEEDANCE_TOL_KWH).sum()

    summary["net_exceedance_kWh"] = net_exceedance.sum()
    summary["max_net_exceedance_kW"] = net_exceedance.max()
    summary["net_congested_hours"] = (net_exceedance > EXCEEDANCE_TOL_KWH).sum()
    summary["net_hours_within_cap"] = (net_exceedance <= EXCEEDANCE_TOL_KWH).sum()

    return summary


# Sanity check: central dispatch never costs more than the individual contracts (J^C <= J^I)
def check_C_below_I(rows, tol=1e-6):

    df = pd.DataFrame(rows)
    keys = [c for c in ["value", "discount", "cap_multiplier"] if c in df.columns]
    cost = df.pivot_table(index=keys, columns="mode", values="cost_DKK")
    assert (cost["C"] <= cost["I"] + tol).all(), "J^C > J^I in some run: check the models"


# Generic sensitivity analysis
def sensitivity_sweep(com, reference, parameter, values, out, save_individual=False):
    """Sweep one contract parameter and solve R, I and C for every value.

    Writes <parameter>_sweep.csv (summary metrics) and <parameter>_hourly.csv (community profiles);
    with save_individual=True also <parameter>_individual.csv (member x hour results, used by Fig. 6 for the cap).
    """

    rows = []
    individual_rows = []
    hourly_rows = []

    for n, value in enumerate(values, start=1):

        print(f"\n{parameter.upper()} SWEEP: {n}/{len(values)} - Value = {value:.4f}", flush=True)

        scenario = modify_contract(com, parameter, value)
        contract = scenario.contract

        # Reference evaluated against the current cap
        reference_summary = update_reference(reference, scenario)

        for mode in ["R", "I", "C"]:

            if mode == "R":
                results = reference
                summary = reference_summary

            else:
                results = CommunityModel(scenario, mode=mode).build().solve()
                summary = results["summary"]

            # Summary metrics
            row = {
                "parameter": parameter,
                "value": value,
                "mode": mode,
                "discount": contract.tariff_discount_ratio,
                "cap_mean_kW": contract.capacity_limit_kW.mean(),
                "cap_factor": contract.capacity_limit_daily_energy_factor,
                "penalty_DKK_per_kWh": contract.penalty_DKK_per_kWh
            }

            row.update(calculate_metrics(summary, reference_summary))

            if mode == "R":
                row["penalty_DKK"] = 0.0

            rows.append(row)

            # Individual hourly results
            if save_individual:
                individual = results["individual"].copy()
                individual["parameter"] = parameter
                individual["value"] = value
                individual["mode"] = mode
                individual_rows.append(individual)

            # Community hourly results
            hourly = results["community"].copy().reset_index()
            hourly["parameter"] = parameter
            hourly["value"] = value
            hourly["mode"] = mode
            hourly["cap"] = contract.capacity_limit_kW
            hourly["exceedance"] = np.maximum(hourly["import"] - hourly["cap"], 0)
            hourly["net_exceedance"] = np.maximum(hourly["net_import"] - hourly["cap"], 0)
            hourly_rows.append(hourly)

            print(f"Model {mode}: Cost = {summary['cost_DKK']:.2f} DKK, Peak = {summary['peak_net_import_kW']:.2f} kW", flush=True)

        # Save results after every parameter value
        pd.DataFrame(rows).to_csv(out / f"{parameter}_sweep.csv", index=False)
        if save_individual:
            pd.concat(individual_rows, ignore_index=True).to_csv(out / f"{parameter}_individual.csv", index=False)
        pd.concat(hourly_rows, ignore_index=True).to_csv(out / f"{parameter}_hourly.csv", index=False)

    check_C_below_I(rows)
    return pd.DataFrame(rows)


# Combined discount and cap sensitivity
def sweep_discount_cap(com, reference, discounts, cap_multipliers, out):

    rows = []

    for cap_multiplier in cap_multipliers:

        for beta in discounts:

            scenario = modify_contract(com, "cap", cap_multiplier)
            scenario.contract.tariff_discount_ratio = beta
            reference_summary = update_reference(reference, scenario)

            for mode in ["R", "I", "C"]:

                if mode == "R":
                    summary = reference_summary
                else:
                    results = CommunityModel(scenario, mode=mode).build().solve()
                    summary = results["summary"]

                row = {
                    "mode": mode,
                    "discount": beta,
                    "cap_multiplier": cap_multiplier,
                    "cap_kW": scenario.contract.capacity_limit_kW.mean(),
                    "penalty_DKK_per_kWh": scenario.contract.penalty_DKK_per_kWh
                }

                row.update(calculate_metrics(summary, reference_summary))
                rows.append(row)

            print(f"Cap multiplier: {cap_multiplier:.2f} | Discount: {beta:.2f}", flush=True)

        pd.DataFrame(rows).to_csv(out / "discount_cap_sweep.csv", index=False)

    check_C_below_I(rows)
    return pd.DataFrame(rows)

# Run all sensitivity analyses
if __name__ == "__main__":

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--community", default="base", help="community file (default: base)")
    ap.add_argument("--day", default="d1", help="day d1-d7 (default: d1)")
    args = ap.parse_args()

    com = load_community(args.community, day=args.day)

    out = Path(__file__).resolve().parents[1] / "results" / args.community / args.day / "Q1" / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    # Solve reference model once
    reference = CommunityModel(com, mode="R").build().solve()

    # Sensitivity parameter ranges
    discounts = np.unique(np.round(np.append(np.linspace(0, 1, 21), com.contract.tariff_discount_ratio), 10))
    cap_multipliers = np.unique(np.round(np.append(np.linspace(0.5, 2.0, 31), 1.0), 10))
    penalties = sorted(set([0.5, 1, 2, 3, 4, 5, 7.5, 10, 12.5, 15, 20] + [com.contract.penalty_DKK_per_kWh]))

    # Discount sensitivity
    discount_results = sensitivity_sweep(com, reference, "discount", discounts, out)

    # Cap sensitivity
    cap_results = sensitivity_sweep(com, reference, "cap", cap_multipliers, out, save_individual=True)

    # Penalty sensitivity
    penalty_results = sensitivity_sweep(com, reference, "penalty", penalties, out)

    # Combined discount and cap sensitivity
    discount_cap_results = sweep_discount_cap(com, reference, discounts, cap_multipliers, out)

    print("\nALL SENSITIVITY ANALYSES COMPLETED")
    print(f"Results saved in: {out}")
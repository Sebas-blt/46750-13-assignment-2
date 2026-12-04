"""Question 2 sensitivity study: cap factor f (cap = f * E^R / 24; smaller f = tighter cap = more congestion).

For every f the Q1 models are re-solved (R, I, C) and the following is reported:
  * surplus collected at C's duals (payments of the members minus the real cost),
  * feasibility of budget balance (BB) and BB+IR at the efficiency of C, for uniform and per-member prices (price LP),
  * the smallest member benefit with per-member prices (fair split),
  * the members that block individual rationality with uniform prices (IR only, soft) and the total violation,
  * optionally (--milp) the efficiency loss of uniform budget balance from the full MILP (time limited).

    python -m src.sensitivity_q2                  # cap factors 0.8 ... 2.2, LP only
    python -m src.sensitivity_q2 --milp           # also the MILP for DP^{cap+BB} (slow)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import load_community
from .model_q2 import DPModel, PricePolytope
from .utils_q2 import q1_reference, rebuild_contract

FACTORS = [0.8, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2]


def run_sensitivity(com, factors, out: Path, milp=False, time_limit=300):
    rows = []
    for f in factors:
        cf = rebuild_contract(com, f)
        ref = q1_reference(cf)
        b = ref["bench"]
        rent = sum(v["C"] for v in b.values()) - ref["C_cost"]          # payments collected above the real cost, at the duals of C returned by the solver
        row = {"f": f, "cap_kW": cf.contract.capacity_limit_kW[0], "cost_C": ref["C_cost"],
               "cost_R": sum(v["R"] for v in b.values()), "gain_room_DKK": sum(min(v["R"], v["I"]) for v in b.values()) - ref["C_cost"],
               "surplus_at_C_duals_DKK": rent}
        # feasibility at the efficiency of C (price LP): uniform vs per-member prices
        for tag, disc in (("uni", False), ("pm", True)):
            P = PricePolytope(cf, ref["C_individual"], bb=True, discriminate=disc).build(ref["C_community"])
            row[f"{tag}_BB"] = P.solve("feasibility")["status"]
            P = PricePolytope(cf, ref["C_individual"], bb=True, ir="best", bench=b, discriminate=disc).build(ref["C_community"])
            r = P.solve("maxmin")
            row[f"{tag}_BB_IR"] = r["status"]
            row[f"{tag}_min_benefit"] = r.get("min_benefit_DKK", np.nan)
        # who blocks IR with uniform prices (budget balance dropped, soft IR)
        P = PricePolytope(cf, ref["C_individual"], bb=False, ir="best", bench=b).build(ref["C_community"])
        r = P.solve("min_violation")
        m = r["members"]
        viol = np.maximum(m["cost_DP_DKK"] - np.minimum(m["cost_R_DKK"], m["cost_I_DKK"]), 0.0)
        row["uni_IR_violation_DKK"] = viol.sum()
        row["uni_blocking_members"] = " ".join(m.loc[viol > 1e-6, "consumer_id"])
        # efficiency loss of uniform budget balance (full MILP)
        if milp:
            res = DPModel(cf, bb=True, welfare_lb=ref["C_cost"], time_limit=time_limit).build().solve()
            row["uni_BB_milp_status"] = res["status"]
            row["uni_BB_loss_DKK"] = res["summary"]["cost_DKK"] - ref["C_cost"] if "summary" in res else np.nan
            row["uni_BB_milp_gap"] = res.get("mip_gap", np.nan)
        rows.append(row)
        print(pd.DataFrame([row]).T.to_string(header=False), "\n")
    tab = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "sensitivity_cap_factor.csv", index=False)
    try:                                                                  # one compact figure
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(tab["f"], tab["surplus_at_C_duals_DKK"], "o-", label="surplus at C duals")
        ax[0].plot(tab["f"], tab["gain_room_DKK"], "s-", label="gain room (benchmarks - C)")
        ax[0].set_xlabel("cap factor f"); ax[0].set_ylabel("DKK"); ax[0].legend()
        ax[1].plot(tab["f"], tab["pm_min_benefit"], "o-", label="per-member prices")
        ax[1].plot(tab["f"], tab["uni_IR_violation_DKK"], "s-", label="uniform: IR violation")
        ax[1].set_xlabel("cap factor f"); ax[1].set_ylabel("DKK"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / "sensitivity_cap_factor.png", dpi=150)
    except ImportError:
        pass
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    ap.add_argument("--milp", action="store_true", help="also solve DP^{cap+BB} as a MILP at every f (slow)")
    ap.add_argument("--time-limit", type=float, default=300)
    a = ap.parse_args()
    root = Path(__file__).resolve().parent.parent / "results" / a.community / a.day / "Q2"
    run_sensitivity(load_community(a.community, day=a.day), FACTORS, root, milp=a.milp, time_limit=a.time_limit)

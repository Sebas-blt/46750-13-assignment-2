"""Question 2 experiments (called from main.py:  python main.py --question Q2 --variant cap|polytope|bb|bb_ir|all).

cap       DP^{cap}: MILP, warm-started from the central dispatch C (and its valid lower bound, the cost of C).
polytope  LP over the prices that implement C's dispatch: which requirements (BB, IR) can be met by uniform or per-member
          prices *without any efficiency loss*, and the fairest split of the gain (maximise the smallest member benefit).
bb        DP^{cap+BB}: full MILP (efficiency loss of budget balance with uniform prices), time limited.
bb_ir     DP^{cap+BB+IR}: full MILP; with --soft-ir the IR constraints are relaxed with a penalty (blocking members).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model_q2 import DPModel, PricePolytope
from .utils_q2 import q1_reference


def _save(res, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hour": range(len(res["prices"])), "price": res["prices"]}).to_csv(out / "prices.csv", index=False)
    res["individual"].to_csv(out / "individual.csv", index=False)
    res["community"].to_csv(out / "community.csv")
    res["members"].to_csv(out / "members.csv", index=False)
    pd.DataFrame([{**{k: v for k, v in res.items() if not isinstance(v, (pd.DataFrame, np.ndarray, dict))}, **res["summary"]}]).to_csv(out / "summary.csv", index=False)


def run_dp(com, ref, out: Path, bb=False, ir=None, ir_soft=False, discriminate=False, time_limit=600, compl="bigM", warm=False):
    model = DPModel(com, bb=bb, ir=ir, bench=ref["bench"], ir_soft=ir_soft, discriminate=discriminate, compl=compl,
                    welfare_lb=ref["C_cost"], time_limit=time_limit).build()
    if warm:
        model.warm_start(ref["C_individual"], ref["C_prices"], ref["C_community"])
    print(f"\n{model.label}: {model.stats}")
    res = model.solve()
    print(f"status {res['status']}, runtime {res['runtime_s']:.1f}s" + (f", MIP gap {res['mip_gap']:.2e}" if "mip_gap" in res else ""))
    if "summary" in res:
        s = res["summary"]
        print(f"welfare cost {s['cost_DKK']:.4f} DKK (C: {ref['C_cost']:.4f}, loss {s['cost_DKK'] - ref['C_cost']:.4f}); "
              f"manager budget {s['manager_budget_DKK']:.4f}; members worse off than R/I: {s['members_worse_off_vs_R']}/{s['members_worse_off_vs_I']}; "
              f"lower-level gap {s['max_lower_level_gap_DKK']:.1e}; max dual/bound {s['max_dual_over_M']:.2f}")
        _save(res, out)
    return res


def run_polytope(com, ref, out: Path):
    rows, bench = [], ref["bench"]
    reqs = {"BB": dict(bb=True), "BB+IR(best of R,I)": dict(bb=True, ir="best", bench=bench),
            "BB+IR(vs R)": dict(bb=True, ir="R", bench=bench), "BB+IR(vs I)": dict(bb=True, ir="I", bench=bench)}
    for prices, disc in (("uniform", False), ("per-member", True)):
        for name, kw in reqs.items():
            P = PricePolytope(com, ref["C_individual"], discriminate=disc, **kw).build(ref["C_community"])
            r = P.solve("maxmin" if kw.get("ir") else "feasibility")
            rows.append({"prices": prices, "requirements": name, "status": r["status"],
                         "min_member_benefit_DKK": r.get("min_benefit_DKK", np.nan)})
            print(f"{prices:11s} {name:20s} {r['status']:11s} {rows[-1]['min_member_benefit_DKK']:.3f}")
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab["efficiency_loss_DKK"] = np.where(tab["status"] == "optimal", 0.0, np.nan)    # DP = C when the LP is feasible
    tab.to_csv(out / "polytope_feasibility.csv", index=False)
    # range of every hourly price among the prices that implement C (cap only): which hours are pinned?
    P = PricePolytope(com, ref["C_individual"], bb=False).build(ref["C_community"])
    lo, hi = P.price_ranges()
    pd.DataFrame({"hour": range(len(lo)), "price_min": lo, "price_max": hi, "C_dual_price": ref["C_prices"]}).to_csv(out / "price_ranges_cap.csv", index=False)
    return tab


def run_q2(com, variant, out: Path, cache_dir=None, **kw):
    ref = q1_reference(com, cache_dir=cache_dir)
    print(f"Q1 reference: cost of C = {ref['C_cost']:.4f} DKK; sum of member benchmarks min(R,I) = "
          f"{sum(min(b['R'], b['I']) for b in ref['bench'].values()):.4f} DKK")
    tl = kw.get("time_limit", 600)
    if variant in ("cap", "all"):
        run_dp(com, ref, out / "cap", warm=True, time_limit=tl, compl=kw.get("compl", "bigM"))
    if variant in ("polytope", "all"):
        run_polytope(com, ref, out / "polytope")
    if variant in ("bb", "all"):
        run_dp(com, ref, out / "bb", bb=True, time_limit=tl, discriminate=kw.get("discriminate", False), compl=kw.get("compl", "bigM"))
    if variant in ("bb_ir", "all"):
        run_dp(com, ref, out / "bb_ir", bb=True, ir=kw.get("ir", "best"), ir_soft=kw.get("soft_ir", False), time_limit=tl,
               discriminate=kw.get("discriminate", False), compl=kw.get("compl", "bigM"))

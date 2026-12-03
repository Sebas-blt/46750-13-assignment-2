"""Figures of Question 2 (read the CSVs written by main.py --question Q2 and src.sensitivity_q2).

    python -m src.plotting_q2            # writes results/base/d1/Q2/figures/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"cap": "#1f4e79", "bb": "#c0392b", "bbir": "#e67e22", "pm": "#2e8b57"}


def plot_q2(q2: Path):
    fig_dir = q2 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cap, bb, bbir = (pd.read_csv(q2 / v / "community.csv") for v in ("cap", "bb", "bb_ir"))
    rng = pd.read_csv(q2 / "polytope" / "price_ranges_cap.csv")
    h = np.arange(24)
    post = lambda y: np.append(y, y[-1])

    # Figure 1: hourly prices
    ymax = 6.0
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(np.arange(25), post(rng["price_min"].to_numpy()), post(np.minimum(rng["price_max"].to_numpy(), ymax)), step="post",
                    color=COL["cap"], alpha=0.18, label="range of $x_t$ that implements C")
    ax.step(np.arange(25), post(cap["price"].to_numpy()), where="post", color=COL["cap"], lw=2, label="DP$^{cap}$ (duals of C)")
    ax.step(np.arange(25), post(np.minimum(bb["price"].to_numpy(), ymax)), where="post", color=COL["bb"], lw=1.6, ls="--", label="DP$^{cap+BB}$")
    ax.step(np.arange(25), post(np.minimum(bbir["price"].to_numpy(), ymax)), where="post", color=COL["bbir"], lw=1.4, ls=":", label="DP$^{cap+BB+IR}$ (soft IR)")
    ax.step(np.arange(25), post(cap["discounted_import_price"].to_numpy()), where="post", color="grey", lw=1, label=r"discounted import price $\tilde\pi^+_t$")
    ax.annotate("DP$^{cap+BB}$: 13.0\n(price ceiling)", xy=(19.5, ymax), xytext=(14.0, 5.2), color=COL["bb"], fontsize=8,
                arrowprops=dict(arrowstyle="->", color=COL["bb"]))
    ax.set_ylim(0, ymax + 0.1); ax.set_xlim(0, 24)
    ax.set_xlabel("hour"); ax.set_ylabel("internal price [DKK/kWh]")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_q2_prices.png", dpi=200); plt.close(fig)

    # Figure 2: benefit of every member against its best stand-alone alternative
    fig, ax = plt.subplots(figsize=(8, 3.4))
    mem = {v: pd.read_csv(q2 / v / "members.csv") for v in ("cap", "bb", "bb_ir")}
    ids = mem["cap"]["consumer_id"]
    best = lambda m: np.minimum(m["cost_R_DKK"], m["cost_I_DKK"]) - m["cost_DP_DKK"]
    w = 0.36
    for k, (v, c, lab) in enumerate((("bb", COL["bb"], "DP$^{cap+BB}$"), ("bb_ir", COL["bbir"], "DP$^{cap+BB+IR}$ (soft IR)"))):
        ax.bar(np.arange(16) + (k - 0.5) * w, best(mem[v]), w, color=c, label=lab)
    pm = pd.read_csv(q2 / "polytope" / "polytope_feasibility.csv")
    pmv = pm[(pm["prices"] == "per-member") & (pm["requirements"] == "BB+IR(best of R,I)")]["min_member_benefit_DKK"].iloc[0]
    ax.axhline(pmv, color=COL["pm"], lw=1.6, ls="--", label=f"per-member prices ({pmv:.3f} each)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(16)); ax.set_xticklabels(ids, rotation=60, fontsize=8)
    ax.set_ylabel("benefit vs. best alternative [DKK]"); ax.set_ylim(-26, 30)
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_q2_benefits.png", dpi=200); plt.close(fig)

    # Figure 3: sensitivity to the cap factor
    s = pd.read_csv(q2 / "sensitivity_cap_factor.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.3))
    s1 = s[s["f"] >= 1.0]                                    # f = 0.8 is far off scale (contract not worth signing)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].plot(s1["f"], s1["pm_min_benefit"], "o-", color=COL["pm"], label="per-member prices")
    ok = s1["uni_min_benefit"].notna()
    ax[0].plot(s1.loc[ok, "f"], s1.loc[ok, "uni_min_benefit"], "s", color=COL["bb"], ms=6, label="uniform prices (BB feasible)")
    bad = s1[s1["uni_BB"] == "infeasible"]
    ax[0].plot(bad["f"], np.zeros(len(bad)), "x", color=COL["bb"], ms=9, label="uniform: BB infeasible")
    ax[0].set_xlabel("cap factor $f$"); ax[0].set_ylabel("smallest member benefit [DKK]"); ax[0].set_ylim(-4, 5); ax[0].legend(fontsize=7, loc="upper left")
    ax[1].plot(s["f"], s["gain_room_DKK"], "o-", color=COL["cap"], label=r"gain room $\sum_i\min(R_i,I_i)-W_C$")
    ax[1].plot(s["f"], s["uni_IR_violation_DKK"], "s--", color=COL["bbir"], label="IR violation, uniform prices")
    ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xlabel("cap factor $f$"); ax[1].set_ylabel("DKK"); ax[1].set_ylim(-60, 180); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_q2_sensitivity.png", dpi=200); plt.close(fig)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2", default=str(Path(__file__).resolve().parent.parent / "results" / "base" / "d1" / "Q2"))
    plot_q2(Path(ap.parse_args().q2))

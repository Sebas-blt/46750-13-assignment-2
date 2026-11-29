"""Helpers shared by the Question 2 (and 3) experiments.

* ``q1_reference``     : benchmark costs of R and I per member, and the central dispatch C with its internal prices.
* ``rebuild_contract`` : recompute E^R, the cap f*E^R/24 and the shares kappa_i of model I for a modified community
                          (member mix, day), as required by the rules of Table 11 of the assignment.
* ``subset_community`` : keep a subset of the members (used for fast tests and for member-mix variations).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import CommunityData
from .model_q1 import CommunityModel
from .settlement_q1 import run_settlement


def rebuild_contract(com: CommunityData, f: float | None = None) -> CommunityData:
    """Return a copy of ``com`` whose cap and individual shares are recomputed from model R of its own members."""
    c = copy.deepcopy(com)
    f = c.contract.capacity_limit_daily_energy_factor if f is None else f
    R = CommunityModel(c, mode="R").build().solve()
    ind = R["individual"]
    net = (ind.groupby("consumer_id")["import"].sum() - ind.groupby("consumer_id")["export"].sum()).clip(lower=0.0)
    share = (net / net.sum()).to_dict()
    n = c.members[0].n_hours
    E_R = R["summary"]["daily_import_kWh"]
    cap = np.full(n, f * E_R / n)
    k = c.contract
    k.capacity_limit_daily_energy_factor, k.capacity_limit_daily_energy_kWh, k.capacity_limit_kW = f, f * E_R, cap
    k.share, k.share_rule, k.net_import_in_R_kWh = share, "energy_net", net.to_dict()
    k.individual_capacity_limit_kW = {i: share[i] * cap for i in share}
    return c


def subset_community(com: CommunityData, ids: list[str], f: float | None = None) -> CommunityData:
    """Community with only the members ``ids`` (cap and shares recomputed from R of the subset)."""
    c = copy.deepcopy(com)
    c.members = [m for m in c.members if m.consumer_id in ids]
    return rebuild_contract(c, f)


def q1_reference(com: CommunityData, cache_dir: Path | None = None) -> dict:
    """Quantities of Question 1 that Question 2 is measured against.

    Returns dict with ``bench`` ({member: {"R": cost, "I": cost, "C": cost}}), ``C_cost`` (welfare cost of C), ``C_prices``
    (duals of the community balance), ``C_individual`` / ``C_community`` (dispatch of C, hourly), ``settlement`` (Q1 table).
    If ``cache_dir`` holds the CSVs written by ``python -m src.settlement_q1`` they are read instead of re-solving.
    """
    if cache_dir is not None and (Path(cache_dir) / "settlement" / "individual_settlement.csv").exists():
        d = Path(cache_dir)
        settlement = pd.read_csv(d / "settlement" / "individual_settlement.csv")
        hourly = pd.read_csv(d / "settlement" / "hourly_settlement.csv")
        c_ind = pd.read_csv(d / "C" / "individual.csv")
        c_cost = float(pd.read_csv(d / "C" / "summary.csv")["cost_DKK"][0])
        c_comm = pd.read_csv(d / "C" / "community.csv", index_col=0)
    else:
        settlement, hourly, _, _ = run_settlement(com)
        C = CommunityModel(com, mode="C").build().solve()
        c_ind, c_comm, c_cost = C["individual"], C["community"], C["summary"]["cost_DKK"]
    s = settlement.set_index("consumer_id")
    bench = {i: {"R": float(s.loc[i, "cost_R_DKK"]), "I": float(s.loc[i, "cost_I_DKK"]), "C": float(s.loc[i, "cost_C_DKK"])} for i in s.index}
    return {"bench": bench, "C_cost": c_cost, "C_prices": hourly["internal_price"].to_numpy(), "C_individual": c_ind,
            "C_community": c_comm, "settlement": settlement}

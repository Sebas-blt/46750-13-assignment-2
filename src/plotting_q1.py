import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .data_loader import load_community


# Paths and base-case contract (set by set_case; base case d1 by default)
def set_case(community="base", day="d1"):

    global base, sensitivity, settlement, out, base_point, base_penalty

    base = Path(__file__).resolve().parents[1] / "results" / community / day / "Q1"
    sensitivity = base / "sensitivity"
    settlement = base / "settlement"
    out = base / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # (discount in %, mean cap in kW) of the contract of that case, marked on the heat map
    contract = load_community(community, day=day).contract
    base_point = (100 * contract.tariff_discount_ratio, contract.capacity_limit_kW.mean())
    base_penalty = contract.penalty_DKK_per_kWh


set_case()

# Plot settings
colors = {"R": "#777777", "I": "#D97706", "C": "#2563A6"}
labels = {"R": r"$\mathcal{R}$", "I": r"$\mathcal{I}$", "C": r"$\mathcal{C}$"}
TOL = 1e-3  # kWh, as EXCEEDANCE_TOL_KWH in model_q1

plt.rcParams.update({
    "font.size": 12,  # sized so that text is ~7 pt at the widths used in the report
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "figure.dpi": 150,
    "legend.frameon": False
})


def break_even(df, x_column, mode):
    """x values where the cost of `mode` crosses the cost of R (linear interpolation between grid points)."""

    cost = df.pivot_table(index=x_column, columns="mode", values="cost_DKK").sort_index()
    gap = (cost[mode] - cost["R"]).to_numpy()
    x = cost.index.to_numpy()
    return [x[k] - gap[k] * (x[k + 1] - x[k]) / (gap[k + 1] - gap[k])
            for k in range(len(x) - 1) if gap[k] * gap[k + 1] < 0]


def mark(axes, x, text, color="black", style=":"):
    """Vertical reference line on every panel, labelled on the first one."""

    for k, ax in enumerate(np.atleast_1d(axes).flat):
        ax.axvline(x, color=color, linestyle=style, linewidth=1.2)
        if k == 0:
            ax.text(x, 1.01, text, transform=ax.get_xaxis_transform(), rotation=90,
                    ha="center", va="bottom", fontsize=10, color=color)


def save(fig, name):

    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# 1. Base case: hourly import profiles
def plot_base_case():

    fig, ax = plt.subplots(figsize=(9, 4))

    for mode in ["R", "I", "C"]:
        df = pd.read_csv(base / mode / "community.csv")
        ax.plot(df["hour"], df["import"], color=colors[mode], label=labels[mode], linewidth=2)

    ax.plot(df["hour"], df["cap"], "k--", label="DSO cap")
    ax.set(xlabel="Hour", ylabel="Import (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()

    save(fig, "01_base_case_import")


# 2. Base case: total community cost
def plot_base_cost():

    df = pd.read_csv(base / "comparison.csv", index_col=0).loc[["R", "I", "C"]]

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(df.index, df["cost_DKK"], color=[colors[m] for m in df.index])
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(ylabel="Total cost (DKK)")
    ax.set_ylim(0, df["cost_DKK"].max() * 1.15)

    save(fig, "02_base_case_cost")


# 3-5. Individual sensitivity studies
def plot_sensitivity(parameter, x_column, x_label, name, metrics=None):

    df = pd.read_csv(sensitivity / f"{parameter}_sweep.csv")

    if parameter == "discount":
        df[x_column] = df[x_column] * 100

    metrics = metrics or [
        ("cost_DKK", "Total cost (DKK)"),
        ("exceedance_kWh", "Cap exceedance (kWh)"),
        ("peak_import_kW", "Peak import (kW)"),
        ("congested_hours", "Congested hours")
    ]

    if len(metrics) == 1:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        axes = np.array([[ax]])
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    for ax, (metric, ylabel) in zip(axes.flat, metrics):

        for mode in ["R", "I", "C"]:
            data = df[df["mode"] == mode].sort_values(x_column)
            ax.plot(data[x_column], data[metric], color=colors[mode], label=labels[mode], linewidth=2)

        ax.set_ylabel(ylabel)

    for ax in axes[-1]:
        ax.set_xlabel(x_label)

    # Reference values and thresholds discussed in the report
    if parameter == "discount":
        mark(axes, base_point[0], "base case")
        for x in break_even(df, x_column, "C"):
            mark(axes, x, rf"{labels['C']} = {labels['R']} ({x:.0f}%)", colors["C"])

    elif parameter == "cap":
        mark(axes, base_point[1], "base case")
        for mode in ["C", "I"]:
            for x in break_even(df, x_column, mode):
                mark(axes, x, rf"{labels[mode]} = {labels['R']} ({x:.1f} kW)", colors[mode])
        c = df[df["mode"] == "C"].sort_values(x_column)
        x_min = c.loc[c["exceedance_kWh"] <= TOL, x_column].min()
        mark(axes, x_min, rf"{labels['C']} within cap", colors["C"], "--")

    elif parameter == "penalty":
        mark(axes, base_penalty, "base case")
        alpha_star = pd.read_csv(settlement / "manager_budget.csv")["penalty_threshold_DKK_per_kWh"].iloc[0]
        mark(axes, alpha_star, rf"$\alpha^*$ = {alpha_star:.2f}", colors["C"])

    axes[0, 0].legend()

    save(fig, name)


# 6. Combined discount-cap sensitivity
def plot_discount_cap():

    df = pd.read_csv(sensitivity / "discount_cap_sweep.csv")

    table = df.pivot(index=["cap_kW", "discount"], columns="mode", values="cost_DKK")

    table["decision"] = 0

    table.loc[table["I"] < table["R"] - 1e-6, "decision"] = 1

    table.loc[table["C"] < table["R"] - 1e-6, "decision"] = 2

    table.loc[(table["I"] < table["R"] - 1e-6) & (table["C"] < table["R"] - 1e-6), "decision"] = 3

    heatmap = table["decision"].unstack("discount")

    cmap = ListedColormap(["#D1D5DB", colors["I"], colors["C"], "#43936C"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(6, 4.8))

    ax.pcolormesh(heatmap.columns.to_numpy() * 100, heatmap.index.to_numpy(), heatmap.to_numpy(), cmap=cmap, norm=norm, shading="nearest")

    ax.scatter(*base_point, color="black", marker="x", s=70, label="Base case")

    legend = [
        Patch(color="#D1D5DB", label="Neither contract profitable"),
        Patch(color=colors["I"], label="Only individual profitable"),
        Patch(color=colors["C"], label="Only community profitable"),
        Patch(color="#43936C", label="Both contracts profitable")
    ]

    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10)

    ax.set(xlabel="Tariff discount (%)", ylabel="Community cap (kW)")

    save(fig, "06_discount_cap_heatmap")


# 7. Flexibility by consumer class
def plot_flexibility():

    df = pd.read_csv(sensitivity / "cap_individual.csv")

    df = df[df["mode"] == "C"].copy()
    df["load_class"] = df["archetype"].str.split("+", regex=False).str[0]

    grouped = df.groupby(["value", "load_class"])["abs_deviation"].sum().unstack()

    base_cap = pd.read_csv(sensitivity / "cap_sweep.csv")
    base_cap = base_cap[base_cap["mode"] == "C"].set_index("value")["cap_mean_kW"]

    grouped.index = grouped.index.map(base_cap)

    fig, ax = plt.subplots(figsize=(9, 4))

    for load_class in grouped.columns:
        ax.plot(grouped.index, grouped[load_class], linewidth=2, label=load_class)

    mark(ax, base_point[1], "base case")
    ax.set(xlabel="Community cap (kW)", ylabel="Absolute load deviation (kWh)")
    ax.legend()

    save(fig, "07_flexibility_by_class")


# 8. Hourly load flexibility heatmap
def plot_hourly_flexibility():

    df = pd.read_csv(settlement / "individual_hourly.csv")
    df = df[df["mode"] == "C"].copy()

    df["load_deviation"] = df["dev_up"] - df["dev_dn"]

    table = df.pivot(index="consumer_id", columns="hour", values="load_deviation")

    fig, ax = plt.subplots(figsize=(11, 6))

    im = ax.imshow(table.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set(xlabel="Hour", ylabel="Consumer")

    fig.colorbar(im, ax=ax, label="Load deviation (kWh)")

    save(fig, "08_hourly_flexibility")


# 9. Internal prices
def plot_internal_prices():

    df = pd.read_csv(settlement / "hourly_settlement.csv")

    fig, ax = plt.subplots(figsize=(9, 5))

    # Shade the hours where the cap binds (positive cap multiplier)
    for h in df.loc[df["cap_shadow_price"] > 1e-6, "hour"]:
        ax.axvspan(h - 0.5, h + 0.5, color="#D1D5DB", alpha=0.6, linewidth=0)

    ax.plot(df["hour"], df["day_ahead_price"], color=colors["R"], linewidth=1.2, label="Day-ahead price $p_t$")
    ax.plot(df["hour"], df["discounted_import_price"], "--", color="#B45309", linewidth=1.2, label=r"Discounted import price $\pi_t^{+,\beta}$")
    ax.plot(df["hour"], df["discounted_export_price"], ":", color="#047857", linewidth=1.5, label=r"Discounted export price $\pi_t^{-,\beta}$")
    ax.plot(df["hour"], df["internal_price"], color=colors["C"], linewidth=2.2, label="Internal price $x_t$")
    ax.plot([], [], color="#D1D5DB", linewidth=8, label=r"Cap binding ($\mu_t^{cap}>0$)")
    ax.set_xticks(range(0, 24, 2))

    ax.set(xlabel="Hour", ylabel="Price (DKK/kWh)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=11)

    save(fig, "09_internal_prices")


# 10. Individual rationality
def plot_individual_rationality():

    df = pd.read_csv(settlement / "individual_settlement.csv")

    # Group the members by asset class, then by slope (from the most to the least flexible)
    order = {"none": 0, "PV": 1, "BAT": 2, "PV+BAT": 3}
    df = df.assign(_k=df["asset_class"].map(order)).sort_values(["_k", "slope_class"]).reset_index(drop=True)

    x = np.arange(len(df))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))

    # Separate and label the asset classes
    for k, (asset, group) in enumerate(df.groupby("_k", sort=True)):
        if k > 0:
            ax.axvline(group.index.min() - 0.5, color="grey", linewidth=0.8, linestyle=":")
        ax.text(group.index.to_numpy().mean(), 1.02, group["asset_class"].iloc[0], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=11)

    ax.bar(x - width / 2, df["benefit_C_vs_R_DKK"], width, label=r"$B_i^{\mathcal{C}/\mathcal{R}}$", color=colors["R"])
    ax.bar(x + width / 2, df["benefit_C_vs_I_DKK"], width, label=r"$B_i^{\mathcal{C}/\mathcal{I}}$", color=colors["I"])

    ax.axhline(0, color="black", linewidth=1)

    ax.set_xticks(x, df["consumer_id"], rotation=45)
    ax.set(ylabel="Individual benefit (DKK)")
    ax.legend(loc="lower right")

    save(fig, "10_individual_rationality")


# 11. Manager budget
def plot_manager_budget():

    df = pd.read_csv(settlement / "hourly_settlement.csv")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(df["hour"], df["payments_collected"], label="Payments collected", color=colors["C"], linewidth=2)
    ax.plot(df["hour"], df["external_cost"], label="External cost", color=colors["R"], linewidth=2)

    ax.bar(df["hour"], df["manager_budget"], label="Manager surplus", alpha=0.4)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Hour", ylabel="Amount (DKK)")
    ax.legend()

    save(fig, "11_manager_budget")


if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Figures of Question 1")
    ap.add_argument("--community", default="base", help="community file (default: base)")
    ap.add_argument("--day", default="d1", help="day d1-d7 (default: d1)")
    args = ap.parse_args()
    set_case(args.community, args.day)

    plot_base_case()
    plot_base_cost()

    plot_sensitivity("discount", "discount", "Tariff discount (%)", "03_discount_sensitivity",
                     metrics=[("cost_DKK", "Total cost (DKK)")])
    plot_sensitivity("cap", "cap_mean_kW", "Community cap (kW)", "04_cap_sensitivity")
    plot_sensitivity("penalty", "penalty_DKK_per_kWh", "Penalty (DKK/kWh)", "05_penalty_sensitivity")

    plot_discount_cap()
    plot_flexibility()
    plot_hourly_flexibility()
    plot_internal_prices()
    plot_individual_rationality()
    plot_manager_budget()

    print(f"All figures saved in: {out}")
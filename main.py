"""Entry point of the Assignment 2 starter package: load a community and summarize it.

    python main.py                                   # base case (16 members), day d1
    python main.py --community my_mix                # your own data/params_community_my_mix.json
    python main.py --day d4                          # another day of the week (and that day's cap)
    python main.py --members                         # also print every member's Assignment 1 summary
    python main.py --demo                            # also run the scenario-generation demonstration (Question 3)

No model is provided: build your Assignment 1 model class on the ``InputData`` of each member, then the community
models of the assignment (R, I, C, DP, ...) on top of it, one function per experiment, writing to ``results/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_community, list_communities
from src.model_q1 import CommunityModel

RESULTS_DIR = Path(__file__).resolve().parent / "results"

def run_q1(com, mode, out):

    # Build and solve the model
    results = CommunityModel(com, mode=mode).build().solve()

    # Print results
    print(f"\nMODEL {mode} - OUR RESULTS\n")
    for key, value in results["summary"].items():
        print(f"{key:25s}: {value:.4f}")

    # Compare against official reference
    if mode == "R":
        print("\nMODEL R - OFFICIAL REFERENCE\n")
        for key, value in com.contract.reference_model_R.items():
            print(f"{key:25s}: {value:.4f}")

    # Save results
    out.mkdir(parents=True, exist_ok=True)
    results["individual"].to_csv(out / "individual.csv", index=False)
    results["community"].to_csv(out / "community.csv")

    print(f"\nOutputs written to {out}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base", help=f"base (shipped) or your own params_community_<name>.json; available: {list_communities()}")
    ap.add_argument("--day", default="d1", help="d1 (base case) ... d7")
    ap.add_argument("--members", action="store_true", help="print the Assignment 1 summary of every member")
    ap.add_argument("--demo", action="store_true", help="run the scenario-generation demonstration")
    ap.add_argument("--question", choices=["Q1"], default=None, help="question to solve")
    ap.add_argument("--mode", choices=["R", "I", "C"], default="R", help="community model")
    args = ap.parse_args()

    com = load_community(args.community, day=args.day)
    print(com.summary(), "\n")
    if args.members:
        for m in com.members:
            print(m.summary(), "\n")
    print("Cap profile (kW):", " ".join(f"{x:.1f}" for x in com.contract.capacity_limit_kW))
    ic = com.contract.individual_capacity_limit_kW
    print("Individual caps in model I (kW), hour 0 / hour 11:",
          "  ".join(f"{cid} ({com.member(cid).archetype}) {ic[cid][0]:.2f}/{ic[cid][11]:.2f}" for cid in ("C1", "C1_PVB", "C4", "C4_PVB") if cid in com.member_ids))
    (RESULTS_DIR / args.community).mkdir(parents=True, exist_ok=True)
    if args.demo:
        import runpy
        runpy.run_module("src.scenario_generation", run_name="__main__")

    if args.question == "Q1":
        out = RESULTS_DIR / args.community / args.day / "Q1" / args.mode
        run_q1(com, args.mode, out)


if __name__ == "__main__":
    main()

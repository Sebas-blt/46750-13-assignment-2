"""Question 2: dynamic pricing model DP (manager posts one internal price x_t per hour, members respond).

Bilevel structure
-----------------
Upper level (community manager): chooses the hourly prices x_t (the same for every member, unless
``discriminate=True``) to minimise the community welfare cost, anticipating the members' reactions.
Lower level (member i): given the prices, solves its own LP (``MemberLP``).

Single-level reformulation (MPEC -> MILP)
-----------------------------------------
Every member LP is replaced by its KKT conditions (primal feasibility, stationarity, dual feasibility,
complementarity). The price x_t only enters the stationarity conditions, which are linear, so the only non-linearity is
the complementarity of each (dual, slack) pair; it is linearised with one binary and a big-M per pair (``compl="bigM"``)
or declared SOS1 (``compl="sos1"``). Member payments (sum_t x_t q_it is bilinear) are NOT computed from x*q but from
strong duality: payment_i = (dual objective of member i) - (its PV cost and disutility), which is linear in the dual
variables. The solution of this single-level problem is the *optimistic* one: among the best responses of a member
(a set, when the member is indifferent) the manager's problem picks the one that is best for the manager.

Member LP (net purchase q_t = load_t + ch_t - dis_t - pv_t, bought AND sold at the same price x_t)
    min  sum_t x_t q_t + c^PV pv_t + c^L (du_t + dn_t)
    s.t. load_t = ref_t + du_t - dn_t,   0 <= du_t <= U_t,  0 <= dn_t <= D_t   (hourly load bounds)
         sum_t (du_t - dn_t) >= E^min - sum_t ref_t                              [nu >= 0]
         0 <= pv_t <= PVmax_t,  0 <= ch_t <= Pch,  0 <= dis_t <= Pdis,  0 <= s_t <= S
         s_{t+1} = s_t + eta_c ch_t - dis_t / eta_d,  s_0 = s_24 = s_init       [phi_t free]
Substituting q gives an LP with only bound constraints, the SOC equations and one daily-energy constraint.

Variants (named with superscripts)
    DP^{cap}        : welfare only (cap only)                           bb=False, ir=None
    DP^{cap+BB}     : + budget balance  sum_i pay_i = DSO payments       bb=True
    DP^{cap+BB+IR}  : + individual rationality  cost_i <= benchmark_i    ir="R" | "I" | "best"
    soft IR / per-member prices (``ir_soft``, ``discriminate``) are the ways to treat infeasibility.
"""
from __future__ import annotations

from types import SimpleNamespace

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .data_loader import CommunityData, InputData

EPS = 1e-9
VAR_NAMES = ("du", "dn", "pv", "ch", "dis", "s")


# --------------------------------------------------------------------------------------------------------------------
# Member data in the form needed by the KKT conditions
# --------------------------------------------------------------------------------------------------------------------
class MemberSpec:
    """Parameters of one member's lower-level LP (bounds of every variable, cost coefficients, battery data)."""

    def __init__(self, d: InputData):
        self.d, self.id, self.n = d, d.consumer_id, d.n_hours
        n = self.n
        self.ref = np.asarray(d.reference_load, float)
        self.U = np.maximum(np.asarray(d.load_upper_kWh, float) - self.ref, 0.0)       # room to increase the load
        self.D = np.maximum(self.ref - np.asarray(d.load_lower_kWh, float), 0.0)       # room to decrease the load
        self.egap = float(d.min_daily_energy_kWh - self.ref.sum())                      # daily minimum above reference
        self.cL = float(d.linear_disutility)
        self.cPV = float(d.pv_marginal_cost or 0.0)
        self.has_bat = bool(d.battery_capacity_kWh)

        self.ub = {"du": self.U, "dn": self.D}
        if d.pv_max_kW > 0 and np.max(d.pv_available) > EPS:
            self.ub["pv"] = np.asarray(d.pv_available, float)
        if self.has_bat:
            self.S, self.s0 = float(d.battery_capacity_kWh), float(d.battery_initial_soc_kWh)
            self.eta_c, self.eta_d = float(d.battery_charging_efficiency), float(d.battery_discharging_efficiency)
            self.ub["ch"] = np.full(n, float(d.battery_max_charge_kW))
            self.ub["dis"] = np.full(n, float(d.battery_max_discharge_kW))
            s_ub = np.full(n, self.S)
            s_ub[0] = 0.0                       # s_0 is the fixed initial state (s_24 = s_0 is not a variable either)
            self.ub["s"] = s_ub

    def keys(self):
        """All (name, hour) of the variables that are not fixed at zero."""
        return [(nm, h) for nm, ub in self.ub.items() for h in range(self.n) if ub[h] > EPS]

    def red_cost(self, nm, h, xi, nu, phi):
        """Reduced cost of variable (nm, h): lo - up = red_cost (stationarity). Works for numbers and gurobi expressions."""
        if nm == "du":
            return xi + self.cL - nu
        if nm == "dn":
            return self.cL - xi + nu
        if nm == "pv":
            return self.cPV - xi
        if nm == "ch":
            return xi - self.eta_c * phi[h]
        if nm == "dis":
            return -xi + phi[h] / self.eta_d
        if nm == "s":
            return phi[h - 1] - phi[h]
        raise KeyError(nm)


# --------------------------------------------------------------------------------------------------------------------
# Lower level: the best response of one member to a given price vector
# --------------------------------------------------------------------------------------------------------------------
class MemberLP:
    """Best response of one member to prices xi (24 values). Used for validation, benchmarks, indifference analysis and Q3."""

    def __init__(self, d: InputData):
        self.sp = MemberSpec(d)

    def _build(self, xi):
        sp, n = self.sp, self.sp.n
        m = gp.Model(f"member_{sp.id}")
        m.Params.OutputFlag = 0
        v = {nm: {} for nm in VAR_NAMES}
        for nm, ub in sp.ub.items():
            for h in range(n):
                if ub[h] > EPS:
                    v[nm][h] = m.addVar(lb=0.0, ub=ub[h], name=f"{nm}{h}")
        g = lambda nm, h: v[nm].get(h, 0.0)
        soc = lambda h: sp.s0 if h in (0, n) else v["s"][h]
        self.eq = {}
        if sp.has_bat:
            for h in range(n):
                self.eq[h] = m.addConstr(soc(h + 1) - soc(h) - sp.eta_c * g("ch", h) + g("dis", h) / sp.eta_d == 0.0)
        self.emin = m.addConstr(gp.quicksum(g("du", h) - g("dn", h) for h in range(n)) >= sp.egap)
        q = [sp.ref[h] + g("du", h) - g("dn", h) + g("ch", h) - g("dis", h) - g("pv", h) for h in range(n)]
        pay = gp.quicksum(xi[h] * q[h] for h in range(n))
        flex = gp.quicksum(sp.cPV * g("pv", h) + sp.cL * (g("du", h) + g("dn", h)) for h in range(n))
        m.setObjective(pay + flex, GRB.MINIMIZE)
        return m, v, q, pay, flex

    def solve(self, xi):
        """Optimal response: primal values, cost decomposition and one optimal dual solution."""
        sp, n = self.sp, self.sp.n
        xi = np.asarray(xi, float)
        m, v, q, pay, flex = self._build(xi)
        m.optimize()
        assert m.Status == GRB.OPTIMAL, f"member {sp.id}: LP status {m.Status}"
        val = {nm: np.array([v[nm][h].X if h in v[nm] else 0.0 for h in range(n)]) for nm in VAR_NAMES}
        qv = np.array([sp.ref[h] + val["du"][h] - val["dn"][h] + val["ch"][h] - val["dis"][h] - val["pv"][h] for h in range(n)])
        nu = self.emin.Pi
        phi = np.array([-self.eq[h].Pi for h in range(n)]) if sp.has_bat else np.zeros(n)
        lo, up = {}, {}
        for nm, h in sp.keys():
            rc = v[nm][h].RC
            lo[nm, h], up[nm, h] = max(rc, 0.0), max(-rc, 0.0)
        payment, flex_cost = float(xi @ qv), float(flex.getValue())
        return SimpleNamespace(**val, q=qv, nu=nu, phi=phi, lo=lo, up=up, cost=m.ObjVal, payment=payment,
                               flex=flex_cost, abs_dev=float((val["du"] + val["dn"]).sum()))

    def stationarity_residual(self, xi, r):
        """max |lo - up - red_cost| of an LP solution: checks the sign conventions of the KKT conditions."""
        sp = self.sp
        return max([abs(r.lo[k] - r.up[k] - sp.red_cost(*k, xi[k[1]], r.nu, r.phi)) for k in sp.keys()] + [0.0])

    def q_range(self, xi, tol=1e-6):
        """Range of the net purchase q_t over the set of optimal responses (indifference: range > 0)."""
        sp, n = self.sp, self.sp.n
        m, v, q, pay, flex = self._build(np.asarray(xi, float))
        m.optimize()
        m.addConstr(pay + flex <= m.ObjVal + tol)
        out = np.zeros((n, 2))
        for h in range(n):
            for k, sense in enumerate((GRB.MINIMIZE, GRB.MAXIMIZE)):
                m.setObjective(q[h], sense)
                m.optimize()
                out[h, k] = m.ObjVal
        return out


# --------------------------------------------------------------------------------------------------------------------
# Upper level: the pricing problem
# --------------------------------------------------------------------------------------------------------------------
class DPModel:
    """Community manager's pricing problem DP (single-level MILP reformulation) with switches for the variants."""

    def __init__(self, data: CommunityData, bb: bool = False, ir: str | None = None, bench: dict | None = None,
                 ir_soft: bool = False, rho_ir: float = 1000.0, discriminate: bool = False, rho_disc: float = 1.0,
                 price_bounds: tuple | None = None, M_dual: float | None = None, compl: str = "bigM",
                 welfare_lb: float | None = None, time_limit: float | None = None, mip_gap: float = 1e-4,
                 threads: int = 0, verbose: bool = False):
        self.data, self.bb, self.ir, self.bench = data, bb, ir, bench
        self.ir_soft, self.rho_ir, self.discriminate, self.rho_disc = ir_soft, rho_ir, discriminate, rho_disc
        self.M_dual, self.compl, self.welfare_lb = M_dual, compl, welfare_lb
        self.n = data.members[0].n_hours
        self.T = range(self.n)
        self.specs = {d.consumer_id: MemberSpec(d) for d in data.members}
        self.I = list(self.specs)
        p, c = data.energy_price, data.contract
        self.beta, self.alpha = c.tariff_discount_ratio, c.penalty_DKK_per_kWh
        self.cap = np.asarray(c.capacity_limit_kW, float)
        self.pi_imp = p + (1 - self.beta) * data.import_tariff          # discounted import price at the connection point
        self.pi_exp = p - (1 - self.beta) * data.export_tariff          # discounted export price
        self.pen = self.alpha + self.beta * data.import_tariff          # extra cost of a kWh above the cap
        # Price bounds: no negative internal prices; never above the cost of a kWh imported above the cap
        self.price_bounds = price_bounds or (0.0, float(p.max() + data.import_tariff + self.alpha))
        if ir and bench is None:
            raise ValueError("individual rationality needs the benchmark costs (bench)")
        self.m = gp.Model("DP")
        self.m.Params.OutputFlag = 1 if verbose else 0
        if time_limit:
            self.m.Params.TimeLimit = time_limit
        self.m.Params.MIPGap = mip_gap
        self.m.Params.Threads = threads
        self.m.Params.IntFeasTol = 1e-7
        self.m.Params.FeasibilityTol = 1e-7
        if compl == "sd":
            self.m.Params.NonConvex = 2
        self.mem = {}
        self.stats = {}

    # ------------------------------------------------------------------ naming
    @property
    def label(self) -> str:
        parts = ["cap"] + (["BB"] if self.bb else []) + ([f"IR{'' if self.ir == 'best' else self.ir}"] if self.ir else [])
        extra = (",soft" if self.ir and self.ir_soft else "") + (",disc" if self.discriminate else "")
        return "DP^{" + "+".join(parts) + extra + "}"

    # ------------------------------------------------------------------ complementarity
    def _comp(self, dual, slack, rng, M, name):
        """Linearised complementarity  dual * slack = 0  with dual in [0, M], slack in [0, rng]."""
        m = self.m
        if self.compl == "sos1":
            s = m.addVar(lb=0.0, ub=rng, name=f"slk_{name}")
            m.addConstr(s == slack)
            m.addSOS(GRB.SOS_TYPE1, [dual, s])
            return None
        z = m.addVar(vtype=GRB.BINARY, name=f"z_{name}")
        m.addConstr(dual <= M * z)
        m.addConstr(slack <= rng * (1 - z))
        return z


    # ------------------------------------------------------------------ bounds on the dual variables (big-M values)
    def _dual_bounds(self, sp: MemberSpec):
        """Valid upper bounds of the duals given the price bounds [xlo, xhi] (an optimal dual satisfying them always exists).

        lo/up are the multipliers of the lower/upper bound of a variable, lo - up = reduced cost; WLOG at most one is positive,
        so each is bounded by the largest positive (negative) value that the reduced cost can take. ``M_dual`` (if given) overrides.
        """
        xlo, xhi = self.price_bounds
        if self.M_dual is not None:
            M = self.M_dual
            return M, M, {nm: (M, M) for nm in VAR_NAMES}
        nu_max = xhi + sp.cL
        phi_max = xhi / ((sp.eta_c * sp.eta_d) if sp.has_bat else 1.0) + 1.0
        ec, ed = (sp.eta_c, sp.eta_d) if sp.has_bat else (1.0, 1.0)
        pos = lambda a: max(a, 0.0)
        lu = {"du": (pos(xhi + sp.cL), pos(nu_max - xlo - sp.cL)),
              "dn": (pos(sp.cL + nu_max), pos(xhi - sp.cL)),
              "pv": (pos(sp.cPV - xlo), pos(xhi - sp.cPV)),
              "ch": (pos(xhi + ec * phi_max), pos(ec * phi_max - xlo)),
              "dis": (pos(phi_max / ed - xlo), pos(xhi + phi_max / ed)),
              "s": (2 * phi_max, 2 * phi_max)}
        return nu_max, phi_max, lu

    # ------------------------------------------------------------------ one member: primal + KKT
    def _add_member(self, sp: MemberSpec, x):
        m, n, T = self.m, self.n, self.T
        i = sp.id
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

    # ------------------------------------------------------------------ whole model
    def build(self):
        m, n, T = self.m, self.n, self.T
        xlo, xhi = self.price_bounds
        self.x = m.addVars(T, lb=xlo, ub=xhi, name="x")
        self.Pimp = m.addVars(T, lb=0.0, name="Pimp")
        self.Pexp = m.addVars(T, lb=0.0, name="Pexp")
        self.Exc = m.addVars(T, lb=0.0, name="Exc")

        for i, sp in self.specs.items():
            self.mem[i] = self._add_member(sp, self.x)

        # connection point: hourly balance and (soft) cap
        for h in T:
            m.addConstr(gp.quicksum(self.mem[i].q[h] for i in self.I) == self.Pimp[h] - self.Pexp[h])
            m.addConstr(self.Exc[h] >= self.Pimp[h] - self.cap[h])

        self.dso = gp.quicksum(self.pi_imp[h] * self.Pimp[h] - self.pi_exp[h] * self.Pexp[h] + self.pen * self.Exc[h] for h in T)
        self.flex = gp.quicksum(self.mem[i].flex for i in self.I)
        self.welfare_cost = self.dso + self.flex                      # same objective as C
        self.collected = gp.quicksum(self.mem[i].pay for i in self.I)
        self.budget = self.collected - self.dso                       # manager's budget (payments collected - costs)

        # requirement 1: budget balance (+ exact metering: no wasteful simultaneous import/export, exact exceedance)
        if self.bb:
            Mq = 100.0
            y = m.addVars(T, vtype=GRB.BINARY, name="y_import")
            w = m.addVars(T, vtype=GRB.BINARY, name="w_exceed")
            for h in T:
                m.addConstr(self.Pimp[h] <= Mq * y[h])
                m.addConstr(self.Pexp[h] <= Mq * (1 - y[h]))
                m.addConstr(self.Exc[h] <= Mq * w[h])
                m.addConstr(self.Exc[h] <= self.Pimp[h] - self.cap[h] + Mq * (1 - w[h]))
            m.addConstr(self.budget == 0.0, name="budget_balance")

        # requirement 2: individual rationality against the benchmark
        self.ir_slack = {}
        if self.ir:
            for i in self.I:
                b = self._benchmark(i)
                if self.ir_soft:
                    self.ir_slack[i] = m.addVar(lb=0.0, name=f"ir_slack[{i}]")
                    m.addConstr(self.mem[i].tc <= b + self.ir_slack[i], name=f"IR[{i}]")
                else:
                    m.addConstr(self.mem[i].tc <= b, name=f"IR[{i}]")

        if self.welfare_lb is not None:                               # valid cut: DP is a restriction of C
            m.addConstr(self.welfare_cost >= self.welfare_lb - 1e-6, name="welfare_lb")

        obj = self.welfare_cost + self.rho_ir * gp.quicksum(self.ir_slack.values())
        if self.discriminate:
            obj = obj + self.rho_disc * gp.quicksum(self.mem[i].disc for i in self.I)
        m.setObjective(obj, GRB.MINIMIZE)
        m.update()
        self.stats = {"variables": m.NumVars, "binaries": m.NumBinVars, "constraints": m.NumConstrs}
        return self

    def _benchmark(self, i):
        """Cost of member i if it stays alone: R (no contract), I (individual contract) or the better of the two."""
        b = self.bench[i]
        if self.ir == "R":
            return b["R"]
        if self.ir == "I":
            return b["I"]
        return min(b["R"], b["I"])

    # ------------------------------------------------------------------ warm start from the central dispatch C
    def warm_start(self, c_individual: pd.DataFrame, c_prices: np.ndarray, c_community: pd.DataFrame):
        """MIP start: prices = duals of C, primal = dispatch of C, duals = optimal duals of each member LP at those prices."""
        n = self.n
        for h in self.T:
            self.x[h].Start = float(np.clip(c_prices[h], *self.price_bounds))
        for i, sp in self.specs.items():
            blk = self.mem[i]
            xi = np.clip(c_prices, *self.price_bounds)
            lp = MemberLP(sp.d).solve(xi)
            df = c_individual[c_individual["consumer_id"] == i].sort_values("hour")
            prim = {"du": df["dev_up"].to_numpy(), "dn": df["dev_dn"].to_numpy(), "pv": df["pv"].to_numpy(),
                    "ch": df["charge"].to_numpy(), "dis": df["discharge"].to_numpy(), "s": df["soc"].to_numpy()[:n]}
            for nm, h in sp.keys():
                y = float(prim[nm][h])
                blk.v[nm][h].Start = y
                blk.lo[nm, h].Start, blk.up[nm, h].Start = lp.lo[nm, h], lp.up[nm, h]
            blk.nu.Start = lp.nu
            if sp.has_bat:
                for h in self.T:
                    blk.phi[h].Start = lp.phi[h]
            for h in self.T:
                blk.q[h].Start = float(sp.ref[h] + prim["du"][h] - prim["dn"][h] + prim["ch"][h] - prim["dis"][h] - prim["pv"][h])
        net = c_community["import"].to_numpy() - c_community["export"].to_numpy()
        for h in self.T:
            self.Pimp[h].Start, self.Pexp[h].Start = max(net[h], 0.0), max(-net[h], 0.0)
            self.Exc[h].Start = max(net[h] - self.cap[h], 0.0)

    # ------------------------------------------------------------------ solve and extract
    def solve(self):
        self.m.optimize()
        st = self.m.Status
        res = {"status": {GRB.OPTIMAL: "optimal", GRB.INFEASIBLE: "infeasible", GRB.INF_OR_UNBD: "infeasible_or_unbounded",
                          GRB.TIME_LIMIT: "time_limit"}.get(st, str(st)),
               "label": self.label, "runtime_s": self.m.Runtime, **self.stats}
        if self.m.SolCount == 0:
            return res
        res["mip_gap"] = self.m.MIPGap if self.m.IsMIP else 0.0
        res.update(self._extract())
        return res

    def _extract(self):
        data, n, T = self.data, self.n, self.T
        x = np.array([self.x[h].X for h in T])
        rows = []
        for i, sp in self.specs.items():
            blk = self.mem[i]
            val = {nm: np.array([blk.v[nm][h].X if h in blk.v[nm] else 0.0 for h in T]) for nm in VAR_NAMES}
            xi = np.array([blk.xi[h].getValue() if hasattr(blk.xi[h], "getValue") else blk.xi[h].X for h in T])
            q = np.array([blk.q[h].X for h in T])
            for h in T:
                rows.append({"consumer_id": i, "hour": h, "price": xi[h], "q": q[h], "load": sp.ref[h] + val["du"][h] - val["dn"][h],
                             "dev_up": val["du"][h], "dev_dn": val["dn"][h], "pv": val["pv"][h], "charge": val["ch"][h],
                             "discharge": val["dis"][h], "soc": val["s"][h], "payment": xi[h] * q[h]})
        individual = pd.DataFrame(rows)
        individual["archetype"] = individual["consumer_id"].map({d.consumer_id: d.archetype for d in data.members})
        individual["c_L"] = individual["consumer_id"].map({i: s.cL for i, s in self.specs.items()})
        individual["abs_deviation"] = individual["dev_up"] + individual["dev_dn"]
        individual["disutility"] = individual["c_L"] * individual["abs_deviation"]

        community = pd.DataFrame({"hour": list(T), "import": [self.Pimp[h].X for h in T], "export": [self.Pexp[h].X for h in T],
                                  "cap": self.cap, "price": x, "day_ahead_price": data.energy_price,
                                  "discounted_import_price": self.pi_imp, "discounted_export_price": self.pi_exp}).set_index("hour")
        community["exceedance"] = np.maximum(community["import"] - community["cap"], 0.0)
        community["net_flow"] = community["import"] - community["export"]
        community["net_import"] = np.maximum(community["net_flow"], 0.0)
        community["net_export"] = np.maximum(-community["net_flow"], 0.0)
        community["net_exceedance"] = np.maximum(community["net_import"] - community["cap"], 0.0)
        community["payments_collected"] = individual.groupby("hour")["payment"].sum()
        community["external_cost"] = (self.pi_imp * community["import"] - self.pi_exp * community["export"]
                                      + self.pen * community["exceedance"])
        community["manager_budget"] = community["payments_collected"] - community["external_cost"]

        # members: cost, benefit against the benchmarks, individual rationality, lower-level optimality check
        mrows = []
        for i, sp in self.specs.items():
            df = individual[individual["consumer_id"] == i]
            pv_cost = sp.cPV * df["pv"].sum()
            cost = df["payment"].sum() + pv_cost + df["disutility"].sum()
            lp = MemberLP(sp.d).solve(df["price"].to_numpy())
            row = {"consumer_id": i, "archetype": sp.d.archetype, "slope_class": sp.d.slope_class, "payment_DKK": df["payment"].sum(),
                   "pv_cost_DKK": pv_cost, "disutility_DKK": df["disutility"].sum(), "cost_DP_DKK": cost,
                   "lower_level_gap_DKK": cost - lp.cost, "abs_dev_kWh": df["abs_deviation"].sum()}
            if self.bench is not None:
                row.update(cost_R_DKK=self.bench[i]["R"], cost_I_DKK=self.bench[i]["I"],
                           benefit_vs_R_DKK=self.bench[i]["R"] - cost, benefit_vs_I_DKK=self.bench[i]["I"] - cost)
                row["IR_vs_R"], row["IR_vs_I"] = row["benefit_vs_R_DKK"] >= -1e-5, row["benefit_vs_I_DKK"] >= -1e-5
            mrows.append(row)
        members = pd.DataFrame(mrows)

        W = self.welfare_cost.getValue()
        summary = {"cost_DKK": W,
                   "daily_import_kWh": community["import"].sum(), "peak_import_kW": community["import"].max(),
                   "exceedance_kWh": community["exceedance"].sum(),
                   "congested_hours": int((community["exceedance"] > 1e-6).sum()),
                   "daily_net_import_kWh": community["net_import"].sum(), "daily_net_export_kWh": community["net_export"].sum(),
                   "peak_net_import_kW": community["net_import"].max(),
                   "net_exceedance_kWh": community["net_exceedance"].sum(),
                   "max_net_exceedance_kW": community["net_exceedance"].max(),
                   "net_congested_hours": int((community["net_exceedance"] > 1e-6).sum()),
                   "total_disutility_DKK": individual["disutility"].sum(), "total_abs_deviation_kWh": individual["abs_deviation"].sum(),
                   "total_consumption_kWh": individual["load"].sum(), "penalty_DKK": self.alpha * community["exceedance"].sum(),
                   "manager_budget_DKK": self.budget.getValue(), "payments_collected_DKK": self.collected.getValue(),
                   "external_cost_DKK": self.dso.getValue(), "members_worse_off_vs_R": int((~members["IR_vs_R"]).sum()) if self.bench else np.nan,
                   "members_worse_off_vs_I": int((~members["IR_vs_I"]).sum()) if self.bench else np.nan,
                   "max_lower_level_gap_DKK": members["lower_level_gap_DKK"].abs().max(),
                   "max_dual_over_M": self._max_dual_ratio()}
        if self.ir_slack:
            summary["ir_violation_DKK"] = sum(s.X for s in self.ir_slack.values())
            members["ir_slack_DKK"] = [self.ir_slack[i].X for i in self.I]
        if self.discriminate:
            summary["price_discrimination_DKK"] = sum(self.mem[i].disc.getValue() for i in self.I)
        return {"prices": x, "individual": individual, "community": community, "members": members, "summary": summary}

    def _max_dual_ratio(self):
        """Largest dual divided by its bound (big-M): must stay clearly below 1, otherwise the bound may cut off optimal duals."""
        r = 0.0
        for b in self.mem.values():
            r = max(r, b.nu.X / max(b.nu_max, EPS))
            for k, lo in b.lo.items():
                r = max(r, lo.X / max(b.lu[k[0]][0], EPS), b.up[k].X / max(b.lu[k[0]][1], EPS))
            if b.phi is not None:
                r = max(r, max(abs(f.X) for f in b.phi.values()) / b.phi_max)
        return r


# --------------------------------------------------------------------------------------------------------------------
# Efficient-price LP: prices that implement a GIVEN dispatch (the central dispatch C) as a best response
# --------------------------------------------------------------------------------------------------------------------
class PricePolytope:
    """LP over the prices x for which a fixed dispatch y* (default: the optimum of C) is a best response of every member.

    With y* fixed the complementarity pattern is known (a dual must be 0 where its bound is inactive), so the KKT system is
    linear in (x, duals) and no binaries are needed. Budget balance and individual rationality are linear in x as well
    (payments are x_t q*_it with q* constant). Because DP is a restriction of C, a feasible point is an optimal solution of the
    MILP DP^{cap+BB(+IR)}: *prices achieve the efficiency of C*. If the LP is infeasible, no uniform price implements y*
    together with the requirements, and the efficiency loss has to be found with the full MILP (``DPModel``).

    objective: "feasibility" | "min_violation" (soft IR, sum of slacks) | "maxmin" (maximise the smallest benefit
    benchmark_i - cost_i; IR holds iff the optimum is >= 0) | ("min_x", t) | ("max_x", t) (range of the price in hour t).
    """

    def __init__(self, data: CommunityData, c_individual: pd.DataFrame, bench: dict | None = None, bb: bool = True,
                 ir: str | None = None, price_bounds: tuple | None = None, tol: float = 1e-6, discriminate: bool = False):
        self.data, self.bench, self.bb, self.ir, self.tol, self.discriminate = data, bench, bb, ir, tol, discriminate
        self.specs = {d.consumer_id: MemberSpec(d) for d in data.members}
        self.n = data.members[0].n_hours
        p, k = data.energy_price, data.contract
        self.beta, self.alpha = k.tariff_discount_ratio, k.penalty_DKK_per_kWh
        self.pi_imp, self.pi_exp = p + (1 - self.beta) * data.import_tariff, p - (1 - self.beta) * data.export_tariff
        self.pen = self.alpha + self.beta * data.import_tariff
        self.price_bounds = price_bounds or (0.0, float(p.max() + data.import_tariff + self.alpha))
        self.ind = c_individual

    def _benchmark(self, i):
        b = self.bench[i]
        return b["R"] if self.ir == "R" else b["I"] if self.ir == "I" else min(b["R"], b["I"])

    def build(self, c_community: pd.DataFrame):
        n, T, tol = self.n, range(self.n), self.tol
        self.m = m = gp.Model("PricePolytope")
        m.Params.OutputFlag = 0
        xlo, xhi = self.price_bounds
        self.x = m.addVars(T, lb=xlo, ub=xhi, name="x")
        self.pay, self.flex, self.vars = {}, {}, {}
        for i, sp in self.specs.items():
            df = self.ind[self.ind["consumer_id"] == i].sort_values("hour")
            prim = {"du": df["dev_up"].to_numpy(), "dn": df["dev_dn"].to_numpy(), "pv": df["pv"].to_numpy(),
                    "ch": df["charge"].to_numpy(), "dis": df["discharge"].to_numpy(), "s": df["soc"].to_numpy()[:n]}
            q = sp.ref + prim["du"] - prim["dn"] + prim["ch"] - prim["dis"] - prim["pv"]
            if self.discriminate:
                dpl, dmi = m.addVars(T, lb=0.0, name=f"dpl[{i}]"), m.addVars(T, lb=0.0, name=f"dmi[{i}]")
                xi = [self.x[h] + dpl[h] - dmi[h] for h in T]
                for h in T:
                    m.addConstr(xi[h] >= xlo)
                    m.addConstr(xi[h] <= xhi)
                self.vars[i] = (dpl, dmi)
            else:
                xi = [self.x[h] for h in T]
            M = DPModel._dual_bounds(SimpleNamespace(price_bounds=self.price_bounds, M_dual=None), sp)
            nu_max, phi_max, lu = M
            emin_slack = float(prim["du"].sum() - prim["dn"].sum() - sp.egap)
            nu = m.addVar(lb=0.0, ub=0.0 if emin_slack > tol else nu_max)
            phi = m.addVars(T, lb=-phi_max, ub=phi_max) if sp.has_bat else None
            for nm, h in sp.keys():
                y, ub = float(prim[nm][h]), float(sp.ub[nm][h])
                lo = m.addVar(lb=0.0, ub=0.0 if y > tol else lu[nm][0])           # lower-bound dual: 0 unless y at 0
                up = m.addVar(lb=0.0, ub=0.0 if ub - y > tol else lu[nm][1])      # upper-bound dual: 0 unless y at ub
                m.addConstr(lo - up == sp.red_cost(nm, h, xi[h], nu, phi))
            self.pay[i] = gp.quicksum(float(q[h]) * xi[h] for h in T)
            self.flex[i] = float(sp.cPV * prim["pv"].sum() + sp.cL * (prim["du"] + prim["dn"]).sum())
        self.dso_C = float((self.pi_imp * c_community["import"].to_numpy() - self.pi_exp * c_community["export"].to_numpy()
                            + self.pen * c_community["exceedance"].to_numpy()).sum())
        if self.bb:
            m.addConstr(gp.quicksum(self.pay.values()) == self.dso_C, name="budget_balance")
        self.t = m.addVar(lb=-GRB.INFINITY, name="min_benefit")
        self.slack = {i: m.addVar(lb=0.0, name=f"slack[{i}]") for i in self.specs}
        if self.ir:
            for i in self.specs:
                b = self._benchmark(i)
                m.addConstr(b - (self.pay[i] + self.flex[i]) >= self.t)              # benefit_i >= t
                m.addConstr(self.pay[i] + self.flex[i] <= b + self.slack[i])         # soft IR
        return self

    def solve(self, objective="maxmin"):
        m = self.m
        if objective == "maxmin":
            m.setObjective(self.t, GRB.MAXIMIZE)
        elif objective == "min_violation":
            m.setObjective(gp.quicksum(self.slack.values()), GRB.MINIMIZE)
        elif objective == "feasibility":
            m.setObjective(0.0, GRB.MINIMIZE)
        else:
            kind, h = objective
            m.setObjective(self.x[h], GRB.MINIMIZE if kind == "min_x" else GRB.MAXIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return {"status": {GRB.INFEASIBLE: "infeasible", GRB.INF_OR_UNBD: "infeasible", GRB.UNBOUNDED: "unbounded"}.get(m.Status, str(m.Status))}
        x = np.array([self.x[h].X for h in range(self.n)])
        rows = []
        for i in self.specs:
            cost = self.pay[i].getValue() + self.flex[i]
            r = {"consumer_id": i, "payment_DKK": self.pay[i].getValue(), "cost_DP_DKK": cost}
            if self.bench:
                r.update(cost_R_DKK=self.bench[i]["R"], cost_I_DKK=self.bench[i]["I"],
                         benefit_vs_R_DKK=self.bench[i]["R"] - cost, benefit_vs_I_DKK=self.bench[i]["I"] - cost)
            rows.append(r)
        members = pd.DataFrame(rows)
        out = {"status": "optimal", "prices": x, "members": members, "objective": m.ObjVal}
        if self.ir:
            out["min_benefit_DKK"] = self.t.X
            out["ir_violation_DKK"] = sum(s.X for s in self.slack.values())
            if objective == "maxmin" and self.t.X < -1e-6:
                out["status"] = "ir_violated"          # prices exist, but even the fairest split leaves a member worse off
        return out

    def price_ranges(self):
        """Smallest and largest price of every hour among the prices that satisfy all requirements."""
        lo = [self.solve(("min_x", h))["objective"] for h in range(self.n)]
        hi = [self.solve(("max_x", h))["objective"] for h in range(self.n)]
        return np.array(lo), np.array(hi)

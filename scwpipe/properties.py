"""Thermophysical properties as functions of specific enthalpy at fixed pressure.

`CoolPropTable` pre-tabulates T, rho, cp, mu, k vs h at the system pressure with
adaptive bisection, so points concentrate where properties vary fastest (near
the pseudocritical point). Lookups are piecewise-linear (np.interp).

`ConstantProperties` has the same interface, for verification runs.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ("T", "rho", "cp", "mu", "k")


@dataclass
class PropState:
    T: np.ndarray
    rho: np.ndarray
    cp: np.ndarray
    mu: np.ndarray
    k: np.ndarray


class PropertyModel:
    P: float
    T_pc: float | None = None
    h_pc: float | None = None

    def at_h(self, h) -> PropState:
        raise NotImplementedError

    def h_of_T(self, T):
        raise NotImplementedError


class CoolPropTable(PropertyModel):
    def __init__(self, P, T_min, T_max, fluid="Water", tol=2e-4, n0=200,
                 max_points=40000, cache_dir="cache"):
        import CoolProp.CoolProp as CP

        self.P, self.fluid = float(P), fluid
        self._CP = CP
        self._AS = CP.AbstractState("HEOS", fluid)
        key = f"{fluid}|{P:.6e}|{T_min:.4f}|{T_max:.4f}|{tol:.3e}|{n0}|{max_points}"
        tag = hashlib.md5(key.encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"proptable_{fluid}_{P/1e6:.3f}MPa_{tag}.npz" if cache_dir else None

        if cache is not None and cache.exists():
            d = np.load(cache)
            self.h = d["h"]
            self.tab = {f: d[f] for f in FIELDS}
            self.T_pc, self.h_pc, self.cp_pc = float(d["T_pc"]), float(d["h_pc"]), float(d["cp_pc"])
        else:
            self._build(T_min, T_max, tol, n0, max_points)
            self._find_pseudocritical()
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, h=self.h, T_pc=self.T_pc, h_pc=self.h_pc, cp_pc=self.cp_pc, **self.tab)

    # -- direct CoolProp evaluation ------------------------------------
    def _eval(self, h):
        AS, CP = self._AS, self._CP
        AS.update(CP.HmassP_INPUTS, float(h), self.P)
        return (AS.T(), AS.rhomass(), AS.cpmass(), AS.viscosity(), AS.conductivity())

    def _build(self, T_min, T_max, tol, n0, max_points):
        PropsSI = self._CP.PropsSI
        h0 = PropsSI("H", "P", self.P, "T", T_min, self.fluid)
        h1 = PropsSI("H", "P", self.P, "T", T_max, self.fluid)
        h = list(np.linspace(h0, h1, n0))
        vals = {hh: self._eval(hh) for hh in h}
        # adaptive bisection: insert midpoints where linear interpolation is poor
        for _ in range(30):
            hs = sorted(vals)
            new = []
            for a, b in zip(hs[:-1], hs[1:]):
                m = 0.5 * (a + b)
                vm = self._eval(m)
                lin = 0.5 * (np.array(vals[a]) + np.array(vals[b]))
                err = np.max(np.abs(lin - vm) / np.abs(vm))
                if err > tol:
                    new.append((m, vm))
            if not new or len(vals) + len(new) > max_points:
                for m, vm in new[: max(0, max_points - len(vals))]:
                    vals[m] = vm
                break
            for m, vm in new:
                vals[m] = vm
        hs = np.array(sorted(vals))
        arr = np.array([vals[x] for x in hs])
        self.h = hs
        self.tab = {f: arr[:, i].copy() for i, f in enumerate(FIELDS)}

    def _find_pseudocritical(self):
        from scipy.optimize import minimize_scalar

        i = int(np.argmax(self.tab["cp"]))
        lo, hi = self.h[max(i - 2, 0)], self.h[min(i + 2, len(self.h) - 1)]
        res = minimize_scalar(lambda hh: -self._eval(hh)[2], bounds=(lo, hi),
                              method="bounded", options={"xatol": 1e-3})
        self.h_pc = float(res.x)
        T, _, cp, _, _ = self._eval(self.h_pc)
        self.T_pc, self.cp_pc = float(T), float(cp)

    # -- public interface ------------------------------------------------
    def at_h(self, h) -> PropState:
        h = np.asarray(h, dtype=float)
        return PropState(*(np.interp(h, self.h, self.tab[f]) for f in FIELDS))

    def h_of_T(self, T):
        return np.interp(T, self.tab["T"], self.h)

    def exact(self, h):
        """Direct CoolProp evaluation (for checking the table)."""
        return PropState(*map(np.array, zip(*[self._eval(x) for x in np.atleast_1d(h)])))

    @property
    def n_points(self):
        return len(self.h)


class ConstantProperties(PropertyModel):
    """Constant rho, cp, mu, k; T = T_ref + (h - h_ref)/cp."""

    def __init__(self, P, T_ref, fluid="Water", h_ref=None):
        import CoolProp.CoolProp as CP

        self.P = float(P)
        g = lambda k: CP.PropsSI(k, "P", P, "T", T_ref, fluid)  # noqa: E731
        self.T_ref = T_ref
        self.h_ref = g("H") if h_ref is None else h_ref
        self.rho, self.cp, self.mu, self.k = g("D"), g("C"), g("V"), g("L")
        self.T_pc = None
        self.h_pc = None
        self.cp_pc = self.cp

    def at_h(self, h) -> PropState:
        h = np.asarray(h, dtype=float)
        one = np.ones_like(h)
        return PropState(self.T_ref + (h - self.h_ref) / self.cp,
                         self.rho * one, self.cp * one, self.mu * one, self.k * one)

    def h_of_T(self, T):
        return self.h_ref + self.cp * (np.asarray(T, dtype=float) - self.T_ref)


def make_properties(cfg) -> PropertyModel:
    pc = cfg["properties"]
    if pc["model"] == "coolprop":
        m = pc["table_T_margin_C"]
        Tlo = min(cfg["T_in"], cfg["T_wall"]) - m
        Thi = max(cfg["T_in"], cfg["T_wall"]) + m
        return CoolPropTable(cfg["P"], Tlo, Thi, cfg["fluid"], pc["table_tol"],
                             pc["table_n0"], pc["table_max_points"], pc["cache_dir"])
    if pc["model"] == "constant":
        Tref = cfg["T_in"] if pc.get("T_ref_C") is None else pc["T_ref_C"] + 273.15
        return ConstantProperties(cfg["P"], Tref, cfg["fluid"])
    raise ValueError(f"unknown property model {pc['model']!r}")

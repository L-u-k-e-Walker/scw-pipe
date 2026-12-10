"""Parabolic (boundary-layer) marching solver for heated pipe flow.

Per axial step (implicit Euler in x, Picard iteration on coefficients):
  1. mu_t at faces from the turbulence model (current iterate).
  2. Momentum: linear in u and dp/dx  ->  u = u_a + (dp/dx) u_b.
     Two tridiagonal solves, then dp/dx chosen so the mass flow is exact.
  3. Continuity -> radial face mass flux F = r rho v (zero on axis; ~0 at wall).
  4. Energy (enthalpy form): Gamma_h = k/cp_sec + mu_t/Pr_t, where
     cp_sec = dh/dT across each face makes k dT/dr exact for the table.
  5. Update T, rho, cp, mu, k from h (constant system pressure).
Repeat until u and h stop changing.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .discretization import assemble, continuity_flux, face_avg, solve
from .grid import make_grids
from .properties import make_properties
from .turbulence import FlowContext, make_turbulence

FIELD_NAMES = ("u", "v", "h", "T", "rho", "cp", "mu", "k", "mut")
AXIAL_NAMES = ("hb", "Tb", "qw", "tauw", "dpdx", "p", "E", "Qcum", "yplus_w",
               "yplus_sl", "mass_err", "iters", "resid")


@dataclass
class State:
    u: np.ndarray       # N+1 nodes, u[-1] = 0
    h: np.ndarray       # N+1 nodes, h[-1] = h_wall
    rhou: np.ndarray    # N nodes, consistent mass flux used in continuity
    F: np.ndarray       # N faces
    props: object
    mut_f: np.ndarray
    Gam_h: np.ndarray = None
    dpdx: float = 0.0
    iters: int = 0
    resid: float = 0.0


@dataclass
class Results:
    x: np.ndarray
    r: np.ndarray
    fields: dict
    axial: dict
    meta: dict = field(default_factory=dict)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x=self.x, r=self.r,
                            **{f"f_{k}": v for k, v in self.fields.items()},
                            **{f"a_{k}": v for k, v in self.axial.items()},
                            meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        fields = {k[2:]: d[k] for k in d.files if k.startswith("f_")}
        axial = {k[2:]: d[k] for k in d.files if k.startswith("a_")}
        return cls(d["x"], d["r"], fields, axial, json.loads(str(d["meta"])))


class MarchingSolver:
    def __init__(self, cfg, props=None, turb=None, log=print):
        self.cfg = cfg
        self.log = log
        self.props = props or make_properties(cfg)
        self.turb = turb or make_turbulence(cfg)
        self.grid, self.x = make_grids(cfg, self.props)
        self.h_in = float(self.props.h_of_T(cfg["T_in"]))
        self.h_w = float(self.props.h_of_T(cfg["T_wall"]))
        self.mdot = cfg["G"] * np.pi * cfg["R"] ** 2
        self.mdot_pr = self.mdot / (2 * np.pi)
        s = cfg["solver"]
        self.max_it, self.tol, self.relax = s["max_picard"], s["tol"], s["relax_h"]

    # ------------------------------------------------------------------
    def _ctx(self, st, u, rho, mu, F, rhou_old, dx):
        return FlowContext(self.grid, u, rho, mu, F, rhou_old, dx)

    def initial_state(self):
        g, N = self.grid, self.grid.N
        h = np.full(N + 1, self.h_in)
        h[-1] = self.h_w
        p_in = self.props.at_h(np.full(N + 1, self.h_in))
        rho_in, mu_in = float(p_in.rho[0]), float(p_in.mu[0])
        mode = self.cfg["inlet"]["profile"]
        u = None
        if mode == "fully_developed":
            u = self.turb.fully_developed(g, rho_in, mu_in, self.mdot_pr)
        if u is None and mode in ("fully_developed", "fully_developed_marching"):
            u = self.develop_by_marching()
        if u is None:  # uniform
            u = np.zeros(N + 1)
            u[:-1] = self.mdot_pr / np.sum(rho_in * g.V)
        p = self.props.at_h(h)
        rhou = p.rho[:-1] * u[:-1]
        # rescale so the inlet mass flow is exact with the actual densities
        u[:-1] *= self.mdot_pr / np.sum(rhou * g.V)
        rhou = p.rho[:-1] * u[:-1]
        F = np.zeros(N)
        mut = self.turb.mut_faces(self._ctx(None, u, p.rho, p.mu, F, rhou, 1.0))
        return State(u=u, h=h, rhou=rhou, F=F, props=p, mut_f=mut)

    def develop_by_marching(self, L_over_D=150.0):
        """Generic fallback: march isothermal flow from a uniform profile."""
        g, N = self.grid, self.grid.N
        h = np.full(N + 1, self.h_in)
        p = self.props.at_h(h)
        u = np.zeros(N + 1)
        u[:-1] = self.mdot_pr / np.sum(p.rho[:-1] * g.V)
        rhou = p.rho[:-1] * u[:-1]
        st = State(u=u, h=h, rhou=rhou, F=np.zeros(N), props=p,
                   mut_f=np.zeros(N))
        D = self.cfg["D"]
        xs = np.concatenate([[0], np.geomspace(1e-4 * D, L_over_D * D, 600)])
        for dx in np.diff(xs):
            st = self.step(st, dx, h_wall=self.h_in, energy=False)
        return st.u

    # ------------------------------------------------------------------
    def step(self, st: State, dx: float, h_wall=None, energy=True) -> State:
        g, props, turb = self.grid, self.props, self.turb
        h_wall = self.h_w if h_wall is None else h_wall
        V = g.V
        u_old, h_old, rhou_old = st.u, st.h, st.rhou
        aT = rhou_old * V / dx
        u, h = u_old.copy(), h_old.copy()
        h[-1] = h_wall
        p = props.at_h(h) if energy else st.props
        F = st.F.copy()
        Ub = max(np.max(u_old), 1e-12)
        dh_ref = max(abs(self.h_w - self.h_in), 1.0)
        turb.begin_step(self._ctx(st, u, p.rho, p.mu, F, rhou_old, dx))
        resid, Gam_h = np.inf, st.Gam_h
        for it in range(1, self.max_it + 1):
            rho = p.rho
            ctx = self._ctx(st, u, rho, p.mu, F, rhou_old, dx)
            mut = turb.mut_faces(ctx)
            # --- momentum with exact mass-flow constraint
            aP, aE, aW = assemble(g, aT, F, face_avg(p.mu) + mut)
            rhs = np.column_stack([aT * u_old[:-1], -V])
            sol = solve(aP, aE, aW, rhs)
            m0 = np.sum(rho[:-1] * sol[:, 0] * V)
            m1 = np.sum(rho[:-1] * sol[:, 1] * V)
            dpdx = (self.mdot_pr - m0) / m1
            u_new = sol[:, 0] + dpdx * sol[:, 1]
            rhou_new = rho[:-1] * u_new
            F = continuity_flux(g, rhou_new, rhou_old, dx)
            F[-1] = 0.0
            du = np.max(np.abs(u_new - u[:-1])) / Ub
            u[:-1] = u_new
            # --- energy
            if energy:
                dT = np.diff(p.T)
                dhh = np.diff(h)
                cp_f = face_avg(p.cp)
                ok = np.abs(dT) > 1e-9 * np.maximum(np.abs(p.T[:-1]), 1.0)
                cp_sec = np.where(ok, dhh / np.where(ok, dT, 1.0), cp_f)
                cp_sec = np.clip(cp_sec, 0.2 * cp_f.min(), None)
                Gam_h = face_avg(p.k) / cp_sec + mut / turb.Pr_t
                aP, aE, aW = assemble(g, aT, F, Gam_h)
                rhs = aT * h_old[:-1]
                rhs[-1] += aE[-1] * h_wall
                h_new = solve(aP, aE, aW, rhs)
                dh = np.max(np.abs(h_new - h[:-1])) / dh_ref
                h[:-1] += self.relax * (h_new - h[:-1])
                p = props.at_h(h)
            else:
                dh = 0.0
            resid = max(du, dh)
            if resid < self.tol and it > 1:
                break
        turb.end_step(ctx)
        return State(u=u, h=h, rhou=rhou_new, F=F, props=p, mut_f=mut, Gam_h=Gam_h,
                     dpdx=dpdx, iters=it, resid=resid)

    # ------------------------------------------------------------------
    def _station(self, st: State, x, p_abs, Qcum):
        g, R = self.grid, self.grid.R
        p = st.props
        N = g.N
        rf, dr = g.rf, g.dr
        # node values of v and mu_t
        rho_f = face_avg(p.rho)
        v_f = st.F / (rf * rho_f)
        v = np.zeros(N + 1)
        v[1:N] = 0.5 * (v_f[:-1] + v_f[1:])
        mut = np.zeros(N + 1)
        mut[0] = st.mut_f[0]
        mut[1:N] = 0.5 * (st.mut_f[:-1] + st.mut_f[1:])
        fields = dict(u=st.u, v=v, h=st.h, T=p.T, rho=p.rho, cp=p.cp, mu=p.mu, k=p.k, mut=mut)
        Gam_h = st.Gam_h
        if Gam_h is None:  # inlet station: molecular only at the wall face
            Gam_h = face_avg(p.k) / face_avg(p.cp) + st.mut_f / self.turb.Pr_t
        qw = rf[-1] / R * Gam_h[-1] * (st.h[-1] - st.h[-2]) / dr[-1]
        tauw = rf[-1] / R * (0.5 * (p.mu[-1] + p.mu[-2]) + st.mut_f[-1]) * st.u[-2] / dr[-1]
        E = 2 * np.pi * np.sum(st.rhou * st.h[:-1] * g.V)
        hb = E / self.mdot
        Tb = float(self.props.at_h(np.array([hb])).T[0])
        yplus_w = g.dy1 * np.sqrt(tauw * p.rho[-1]) / p.mu[-1]
        yplus_sl = g.dy1 * np.sqrt(tauw * p.rho[-2]) / p.mu[-2]
        mass = 2 * np.pi * np.sum(p.rho[:-1] * st.u[:-1] * g.V)
        ax = dict(hb=hb, Tb=Tb, qw=qw, tauw=tauw, dpdx=st.dpdx, p=p_abs, E=E, Qcum=Qcum,
                  yplus_w=yplus_w, yplus_sl=yplus_sl, mass_err=mass / self.mdot - 1,
                  iters=st.iters, resid=st.resid)
        return fields, ax

    def run(self) -> Results:
        t0 = time.time()
        cfg, g, x = self.cfg, self.grid, self.x
        self.log(f"[solver] {g}, {len(x) - 1} axial steps, props={type(self.props).__name__}"
                 f", turbulence={self.turb.name}")
        st = self.initial_state()
        fields = {k: np.empty((len(x), g.N + 1)) for k in FIELD_NAMES}
        axial = {k: np.empty(len(x)) for k in AXIAL_NAMES}
        p_abs, Qcum = cfg["P"], 0.0
        f0, a0 = self._station(st, 0.0, p_abs, Qcum)
        for k in FIELD_NAMES:
            fields[k][0] = f0[k]
        for k in AXIAL_NAMES:
            axial[k][0] = a0[k]
        every = cfg["solver"]["verbose_every"]
        for i in range(1, len(x)):
            dx = x[i] - x[i - 1]
            st = self.step(st, dx)
            p_abs += st.dpdx * dx
            fi, ai = self._station(st, x[i], p_abs, Qcum)
            Qcum += ai["qw"] * 2 * np.pi * g.R * dx   # implicit Euler: q at new station
            ai["Qcum"] = Qcum
            for k in FIELD_NAMES:
                fields[k][i] = fi[k]
            for k in AXIAL_NAMES:
                axial[k][i] = ai[k]
            if st.iters >= self.max_it:
                self.log(f"  ! Picard not converged at x={x[i]:.4g} m (resid {st.resid:.2e})")
            if every and (i % every == 0 or i == len(x) - 1):
                self.log(f"  x={x[i]:7.4f} m  Tb={ai['Tb'] - 273.15:7.2f} C  "
                         f"qw={ai['qw'] / 1e6:6.3f} MW/m2  it={st.iters:2d}  "
                         f"y+1={ai['yplus_w']:.3f}")
        meta = dict(
            case_name=cfg["case_name"], P=cfg["P"], T_in=cfg["T_in"], T_wall=cfg["T_wall"],
            D=cfg["D"], R=cfg["R"], G=cfg["G"], L=cfg["L"], mdot=self.mdot,
            h_in=self.h_in, h_w=self.h_w,
            T_pc=getattr(self.props, "T_pc", None), h_pc=getattr(self.props, "h_pc", None),
            property_model=cfg["properties"]["model"], turbulence=cfg["turbulence"],
            N_radial=int(g.N), N_axial=int(len(x) - 1), dy1=float(g.dy1),
            runtime_s=time.time() - t0,
        )
        self.log(f"[solver] done in {meta['runtime_s']:.1f} s")
        return Results(x=x, r=g.r.copy(), fields=fields, axial=axial, meta=meta)

"""Radial (wall-clustered) and axial (inlet-clustered) grids.

Radial nodes r_0 = 0 (axis) ... r_N = R (wall). Unknowns live on nodes
0..N-1; node N is the wall (Dirichlet). Finite-volume faces sit midway
between nodes: face j joins node j and j+1 (j = 0..N-1). Volumes are per
radian: V_j = (r_{j+1/2}^2 - r_{j-1/2}^2)/2.
"""
from __future__ import annotations

import numpy as np


class RadialGrid:
    def __init__(self, R, dy_wall, growth=1.08, dy_max=None):
        dy_max = dy_max or R / 50
        dys, s = [], 0.0
        d = dy_wall
        while s < R:
            dys.append(d)
            s += d
            d = min(d * growth, dy_max)
        dys = np.array(dys) * (R / s)          # rescale to fit exactly
        y = np.concatenate([[0.0], np.cumsum(dys)])  # distance from wall
        self.R = R
        self.r = R - y[::-1]                   # 0 .. R
        self.r[0] = 0.0
        self.N = len(self.r) - 1
        self.dr = np.diff(self.r)              # face spacings, len N
        self.rf = 0.5 * (self.r[:-1] + self.r[1:])  # faces, len N
        rm = np.concatenate([[0.0], self.rf[:-1]])
        self.V = 0.5 * (self.rf**2 - rm**2)    # CV volume per radian, nodes 0..N-1
        self.y = R - self.r                    # wall distance at nodes
        self.yf = R - self.rf
        self.dy1 = self.dr[-1]

    def __repr__(self):
        return f"RadialGrid(N={self.N}, dy1={self.dy1:.3e} m, dr_axis={self.dr[0]:.3e} m)"


def axial_grid(L, dx_first, growth, dx_max):
    xs, x, dx = [0.0], 0.0, dx_first
    while x < L - 1e-12:
        dx = min(dx, L - x)
        x += dx
        xs.append(x)
        dx = min(dx * growth, dx_max)
    xs = np.array(xs)
    # avoid a sliver last step
    if len(xs) > 2 and xs[-1] - xs[-2] < 0.25 * (xs[-2] - xs[-3]):
        xs = np.delete(xs, -2)
    return xs


def estimate_wall_unit(cfg, props):
    """Viscous length nu/u_tau at inlet conditions (Blasius/Petukhov friction)."""
    h_in = props.h_of_T(cfg["T_in"])
    p = props.at_h(np.array([h_in]))
    rho, mu = float(p.rho[0]), float(p.mu[0])
    Re = cfg["G"] * cfg["D"] / mu
    f = (0.790 * np.log(Re) - 1.64) ** -2
    U = cfg["G"] / rho
    tau = f / 8 * rho * U**2
    utau = np.sqrt(tau / rho)
    return mu / rho / utau, Re


def make_grids(cfg, props):
    g = cfg["grid"]
    fr = float(g["refinement"])
    lw, _ = estimate_wall_unit(cfg, props)
    rg = g["radial"]
    grid = RadialGrid(cfg["R"],
                      dy_wall=rg["yplus_first_target"] * lw / fr,
                      growth=rg["growth"] ** (1.0 / fr),
                      dy_max=rg["dy_max_over_R"] * cfg["R"] / fr)
    ag = g["axial"]
    x = axial_grid(cfg["L"], ag["dx_first_m"] / fr, ag["growth"] ** (1.0 / fr), ag["dx_max_m"] / fr)
    return grid, x

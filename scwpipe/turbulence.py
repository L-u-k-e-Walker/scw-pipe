"""Turbulence closures.

The solver talks to a model only through `TurbulenceModel`:

    model.begin_step(ctx)   once per marching step, before Picard iterations
    model.mut_faces(ctx)    every Picard iteration -> eddy viscosity at faces
    model.end_step(ctx)     once the step has converged (commit transported state)
    model.fully_developed(grid, rho, mu, mdot_per_rad) -> u or None

`ctx` (FlowContext) carries everything a transport-equation model needs to
march its own equations with `discretization.assemble/solve`: the upstream
(rho u), the face mass fluxes F, dx and the current u/property iterate.
A low-Re k-epsilon model would keep k, eps arrays as state, solve them inside
`mut_faces` (or a dedicated hook) using the same upwind/implicit operator,
and return mu_t = C_mu f_mu rho k^2/eps at faces.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class FlowContext:
    grid: object
    u: np.ndarray        # nodes incl. wall (N+1)
    rho: np.ndarray      # nodes incl. wall (N+1)
    mu: np.ndarray       # nodes incl. wall (N+1)
    F: np.ndarray        # faces (N)
    rhou_old: np.ndarray  # nodes 0..N-1
    dx: float

    @property
    def tau_w(self):
        g = self.grid
        return self.mu[-1] * abs(self.u[-2] - self.u[-1]) / g.dy1


class TurbulenceModel(ABC):
    name = "base"
    Pr_t = 0.9

    def begin_step(self, ctx: FlowContext):
        pass

    @abstractmethod
    def mut_faces(self, ctx: FlowContext) -> np.ndarray:
        ...

    def end_step(self, ctx: FlowContext):
        pass

    def fully_developed(self, grid, rho, mu, mdot_per_rad):
        """Return a fully developed u profile (nodes incl. wall) or None to let
        the solver develop one by isothermal marching."""
        return None


class MixingLength(TurbulenceModel):
    """Prandtl mixing length with Van Driest damping.

    l = l0(y) * (1 - exp(-y+/A+)),  mu_t = rho l^2 |du/dr|
    l0: Nikuradse pipe formula (default) or kappa*y.
    y+ scaling: 'wall' (u_tau, nu at the wall) or 'semilocal'
    (y* = y sqrt(tau_w rho)/mu with local rho, mu - Huang/Coleman style).
    """

    name = "mixing_length"

    def __init__(self, Pr_t=0.9, kappa=0.41, A_plus=26.0, length_scale="nikuradse",
                 damping_scaling="wall"):
        self.Pr_t, self.kappa, self.A_plus = Pr_t, kappa, A_plus
        self.length_scale, self.damping_scaling = length_scale, damping_scaling

    def _l0(self, y, R):
        if self.length_scale == "nikuradse":
            eta = 1.0 - y / R
            return R * (0.14 - 0.08 * eta**2 - 0.06 * eta**4)
        if self.length_scale == "kappa_y":
            return np.minimum(self.kappa * y, 0.085 * R)
        raise ValueError(self.length_scale)

    def length(self, grid, tau_w, rho_f, mu_f, rho_w, mu_w):
        y = grid.yf
        if self.damping_scaling == "wall":
            yp = y * np.sqrt(tau_w * rho_w) / mu_w
        else:
            yp = y * np.sqrt(tau_w * rho_f) / mu_f
        return self._l0(y, grid.R) * (1.0 - np.exp(-yp / self.A_plus))

    def mut_faces(self, ctx):
        g = ctx.grid
        rho_f = 0.5 * (ctx.rho[:-1] + ctx.rho[1:])
        mu_f = 0.5 * (ctx.mu[:-1] + ctx.mu[1:])
        l = self.length(g, ctx.tau_w, rho_f, mu_f, ctx.rho[-1], ctx.mu[-1])
        dudr = np.diff(ctx.u) / g.dr
        return rho_f * l**2 * np.abs(dudr)

    def fully_developed(self, grid, rho, mu, mdot_per_rad):
        """Exact algebraic profile: tau(r) = tau_w r/R, solve
        mu g + rho l^2 g^2 = tau for g = -du/dr at each face, integrate from wall."""
        def profile(tau_w):
            tau = tau_w * grid.rf / grid.R
            l = self.length(grid, tau_w, rho, mu, rho, mu)
            a = rho * l**2
            g = np.where(a > 1e-30,
                         (-mu + np.sqrt(mu**2 + 4 * a * tau)) / (2 * np.maximum(a, 1e-300)),
                         tau / mu)
            u = np.zeros(grid.N + 1)
            u[:-1] = np.cumsum((g * grid.dr)[::-1])[::-1]
            return u

        def resid(tau_w):
            u = profile(tau_w)
            return np.sum(rho * u[:-1] * grid.V) - mdot_per_rad

        tau_w = brentq(resid, 1e-8, 1e6, xtol=1e-14, rtol=1e-13)
        return profile(tau_w)


class LowReKEpsilon(TurbulenceModel):
    """Placeholder for a low-Re k-epsilon model (e.g. Launder-Sharma, Abe-Kondoh-Nagano,
    Myong-Kasagi). To implement:
      * hold k, eps (nodes 0..N-1) for the upstream station as state;
      * begin_step: copy upstream state;
      * mut_faces: solve the k and eps equations with discretization.assemble/solve
        using ctx.rhou_old*V/dx, ctx.F, Gamma = mu + mu_t/sigma, wall BCs k=0 and
        eps_wall (or the model's eps-tilde = 0), sources P_k = mu_t (du/dr)^2 etc.,
        then return C_mu f_mu rho k^2/eps at faces;
      * end_step: commit; fully_developed: return None (solver marches isothermally)
        or solve the 1-D fully developed problem.
    """

    name = "low_re_k_epsilon"

    def __init__(self, **kw):
        raise NotImplementedError("Low-Re k-epsilon is a documented stub; see class docstring.")

    def mut_faces(self, ctx):  # pragma: no cover
        raise NotImplementedError


def make_turbulence(cfg) -> TurbulenceModel:
    t = dict(cfg["turbulence"])
    name = t.pop("model")
    if name == "mixing_length":
        return MixingLength(**t)
    if name == "low_re_k_epsilon":
        return LowReKEpsilon(**t)
    raise ValueError(f"unknown turbulence model {name!r}")

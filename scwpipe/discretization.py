"""Implicit finite-volume discretization for parabolic marching.

Generic transport equation for phi at station n+1 (cylindrical, per radian):

    (rho u)^n V (phi - phi^n)/dx  + upwind radial convection
        = d/dr( r Gamma dphi/dr ) V-integrated + S V

Using (rho u) from the *upstream* station in the x-term together with the
discrete continuity equation makes this algebraically identical to the
conservative form, so integrated fluxes telescope exactly (energy balance
closes to round-off). Any transported scalar - u, h, or later k and epsilon -
uses `assemble` + `solve`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def assemble(grid, aT, F, Gamma_f):
    """Coefficients for unknown nodes 0..N-1.

    aT      : (rho u)^n V / dx at nodes (len N)
    F       : radial mass flux r*rho*v at faces (len N; F[-1] is the wall face)
    Gamma_f : diffusivity at faces (len N)
    Returns aP, aE, aW (len N each). aE[-1] couples to the wall node.
    """
    D = grid.rf * Gamma_f / grid.dr
    aE = D + np.maximum(-F, 0.0)
    aW = np.zeros_like(aE)
    aW[1:] = D[:-1] + np.maximum(F[:-1], 0.0)
    aP = aE + aW + aT
    return aP, aE, aW


def solve(aP, aE, aW, rhs):
    """Solve aP phi_j - aE phi_{j+1} - aW phi_{j-1} = rhs (rhs may be 2-D)."""
    n = len(aP)
    ab = np.zeros((3, n))
    ab[0, 1:] = -aE[:-1]
    ab[1] = aP
    ab[2, :-1] = -aW[1:]
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, check_finite=False)


def continuity_flux(grid, rhou_new, rhou_old, dx):
    """Face mass flux F = r rho v from discrete continuity, F=0 on axis."""
    dm = (rhou_new - rhou_old) * grid.V / dx
    F = -np.cumsum(dm)
    return F


def face_avg(a_full):
    """Arithmetic face average from node values incl. wall (len N+1 -> N)."""
    return 0.5 * (a_full[:-1] + a_full[1:])

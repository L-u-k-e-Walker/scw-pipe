"""Heat-transfer correlations (temperatures in K, bulk properties)."""
from __future__ import annotations

import numpy as np


def dittus_boelter(Re, Pr, n=0.4):
    return 0.023 * Re**0.8 * Pr**n


def gnielinski(Re, Pr):
    f = (0.790 * np.log(Re) - 1.64) ** -2
    return (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * np.sqrt(f / 8) * (Pr ** (2 / 3) - 1))


def petukhov_friction(Re):
    return (0.790 * np.log(Re) - 1.64) ** -2


def jackson_exponent(Tb, Tw, Tpc):
    """Exponent n of (cp_bar/cp_b)^n in Jackson (2002)."""
    Tb, Tw = np.asarray(Tb, float), np.asarray(Tw, float)
    n = np.full(np.broadcast(Tb, Tw).shape, 0.4)
    a = 0.4 + 0.2 * (Tw / Tpc - 1.0)
    case2 = (Tb < Tpc) & (Tpc < Tw)
    case3 = (Tpc <= Tb) & (Tb <= 1.2 * Tpc) & (Tb < Tw)
    n = np.where(case2, a, n)
    n = np.where(case3, 0.4 + 0.2 * (Tw / Tpc - 1.0) * (1.0 - 5.0 * (Tb / Tpc - 1.0)), n)
    return n


def jackson2002(Re_b, Pr_b, rho_w, rho_b, cp_bar, cp_b, Tb, Tw, Tpc):
    """Jackson (2002): Nu_b = 0.0183 Re_b^0.82 Pr_b^0.5 (rho_w/rho_b)^0.3 (cp_bar/cp_b)^n,
    cp_bar = (h_w - h_b)/(T_w - T_b)."""
    n = jackson_exponent(Tb, Tw, Tpc)
    return 0.0183 * Re_b**0.82 * Pr_b**0.5 * (rho_w / rho_b) ** 0.3 * (cp_bar / cp_b) ** n

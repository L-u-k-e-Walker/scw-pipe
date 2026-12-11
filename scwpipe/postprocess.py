"""Derived quantities, CSV output and static plots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import correlations as corr
from .style import C_REF, C_S1, C_S2, C_S3, apply_style, seq_cmap


def derive(res, props):
    """Axial derived quantities (bulk properties, h, Nu, correlations)."""
    m, a, f = res.meta, res.axial, res.fields
    D, G = m["D"], m["G"]
    x = res.x
    Tb, hb, qw = a["Tb"], a["hb"], a["qw"]
    Tw = f["T"][:, -1]
    hw = f["h"][:, -1]
    pb = props.at_h(hb)
    rho_b, cp_b, mu_b, k_b = pb.rho, pb.cp, pb.mu, pb.k
    rho_w = f["rho"][:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        htc = qw / (Tw - Tb)
        Nu = htc * D / k_b
        cp_bar = (hw - hb) / (Tw - Tb)
    Re_b = G * D / mu_b
    Pr_b = cp_b * mu_b / k_b
    d = dict(x=x, x_over_D=x / D, Tb=Tb, Tw=Tw, hb=hb, qw=qw, htc=htc, Nu=Nu,
             Re_b=Re_b, Pr_b=Pr_b, rho_b=rho_b, rho_w=rho_w, cp_b=cp_b, cp_bar=cp_bar,
             k_b=k_b, mu_b=mu_b,
             Nu_DB=corr.dittus_boelter(Re_b, Pr_b, 0.4),
             Nu_Gnielinski=corr.gnielinski(Re_b, Pr_b),
             tauw=a["tauw"], f_fanning4=8 * a["tauw"] * rho_b / G**2,
             dpdx=a["dpdx"], p=a["p"], yplus_w=a["yplus_w"], yplus_sl=a["yplus_sl"],
             mass_err=a["mass_err"], iters=a["iters"], E=a["E"], Qcum=a["Qcum"])
    Tpc = m.get("T_pc")
    if Tpc:
        with np.errstate(divide="ignore", invalid="ignore"):
            d["Nu_Jackson"] = corr.jackson2002(Re_b, Pr_b, rho_w, rho_b, cp_bar, cp_b, Tb, Tw, Tpc)
    return d


def x_at_Tpc(d, Tpc):
    Tb = d["Tb"]
    if Tpc is None or Tb.max() < Tpc or Tb.min() > Tpc:
        return None
    i = int(np.argmax(Tb >= Tpc))
    return float(np.interp(Tpc, Tb[i - 1:i + 1], d["x"][i - 1:i + 1]))


def energy_balance(res):
    """Discrete closure (exact by construction) and an independent check that
    integrates q_w with the trapezoid rule and recomputes the bulk enthalpy flux
    from rho(h)*u."""
    a, f, m = res.axial, res.fields, res.meta
    R = m["R"]
    r = res.r
    rf = 0.5 * (r[:-1] + r[1:])
    rm = np.concatenate([[0.0], rf[:-1]])
    V = 0.5 * (rf**2 - rm**2)
    dE_disc = a["E"][-1] - a["E"][0]
    Q_disc = a["Qcum"][-1]
    E_ind = 2 * np.pi * np.sum(f["rho"][:, :-1] * f["u"][:, :-1] * f["h"][:, :-1] * V, axis=1)
    x = res.x
    Q_trap = np.trapezoid(a["qw"][1:], x[1:]) * 2 * np.pi * R  # skip singular x=0 value
    Q_trap += a["qw"][1] * x[1] * 2 * np.pi * R
    return dict(
        Q_wall_W=Q_disc, dH_W=dE_disc, closure_discrete=dE_disc / Q_disc - 1.0,
        Q_trapezoid_W=Q_trap, dH_independent_W=E_ind[-1] - E_ind[0],
        closure_independent=(E_ind[-1] - E_ind[0]) / Q_trap - 1.0,
        max_mass_error=float(np.max(np.abs(a["mass_err"]))),
    )


# ---------------------------------------------------------------------- CSV
def station_indices(x, n, extra_x=()):
    targets = np.linspace(x[0], x[-1], n)
    idx = set(int(np.argmin(np.abs(x - t))) for t in targets)
    idx |= set(int(np.argmin(np.abs(x - t))) for t in extra_x)
    return sorted(idx)


def write_csv(res, d, outdir, n_stations, extra_x=()):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ax = pd.DataFrame({
        "x_m": d["x"], "x_over_D": d["x_over_D"],
        "Tb_C": d["Tb"] - 273.15, "Tw_C": d["Tw"] - 273.15, "hb_J_kg": d["hb"],
        "qw_W_m2": d["qw"], "htc_W_m2K": d["htc"], "Nu": d["Nu"],
        "Re_b": d["Re_b"], "Pr_b": d["Pr_b"], "rho_b": d["rho_b"], "rho_w": d["rho_w"],
        "cp_b": d["cp_b"], "cp_bar": d["cp_bar"],
        "Nu_DittusBoelter": d["Nu_DB"], "Nu_Gnielinski": d["Nu_Gnielinski"],
        "Nu_Jackson2002": d.get("Nu_Jackson", np.full_like(d["x"], np.nan)),
        "tauw_Pa": d["tauw"], "f_darcy": d["f_fanning4"], "dpdx_Pa_m": d["dpdx"],
        "p_Pa": d["p"], "yplus_first_wall": d["yplus_w"],
        "yplus_first_semilocal": d["yplus_sl"], "mass_err": d["mass_err"],
        "picard_iters": d["iters"],
    })
    ax.to_csv(outdir / "axial.csv", index=False, float_format="%.8g")
    idx = station_indices(res.x, n_stations, extra_x)
    R = res.meta["R"]
    rows = []
    for i in idx:
        df = pd.DataFrame({
            "x_m": res.x[i], "r_m": res.r, "y_m": R - res.r,
            "u_m_s": res.fields["u"][i], "v_m_s": res.fields["v"][i],
            "T_C": res.fields["T"][i] - 273.15, "h_J_kg": res.fields["h"][i],
            "rho_kg_m3": res.fields["rho"][i], "cp_J_kgK": res.fields["cp"][i],
            "mu_Pa_s": res.fields["mu"][i], "k_W_mK": res.fields["k"][i],
            "mut_Pa_s": res.fields["mut"][i],
        })
        rows.append(df)
    pd.concat(rows).to_csv(outdir / "fields.csv", index=False, float_format="%.8g")
    return outdir / "axial.csv", outdir / "fields.csv"


# -------------------------------------------------------------------- plots
def _tpc_marks(ax, xpc, horizontal=None):
    if horizontal is not None:
        ax.axhline(horizontal, color=C_REF, ls="--", lw=1.2)
    if xpc is not None:
        ax.axvline(xpc, color=C_REF, ls=":", lw=1.2)


def _ylim_from(ax, x, ys, x_min, pad=0.08):
    msk = x >= x_min
    vals = np.concatenate([np.asarray(y)[msk] for y in ys])
    vals = vals[np.isfinite(vals)]
    lo, hi = vals.min(), vals.max()
    span = hi - lo if hi > lo else abs(hi) + 1
    ax.set_ylim(lo - pad * span, hi + pad * span)


def plot_axial(res, d, outpath):
    import matplotlib.pyplot as plt

    apply_style()
    m = res.meta
    Tpc = m.get("T_pc")
    xpc = x_at_Tpc(d, Tpc)
    x = d["x"]
    s = slice(1, None)  # x=0 is singular (step change in wall temperature)
    xclip = 5 * m["D"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True, constrained_layout=True)

    ax = axs[0, 0]
    ax.plot(x, d["Tb"] - 273.15, color=C_S1, label="Bulk $T_b$")
    ax.plot(x, d["Tw"] - 273.15, color=C_S2, label="Wall $T_w$")
    if Tpc:
        _tpc_marks(ax, xpc, Tpc - 273.15)
        ax.text(0.01 * x[-1], Tpc - 273.15 + 1.0, f"$T_{{pc}}$ = {Tpc - 273.15:.1f} °C",
                ha="left", va="bottom", color=C_REF, fontsize=9)
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Bulk and wall temperature")
    ax.legend(loc="center right")

    ax = axs[0, 1]
    ax.plot(x[s], d["qw"][s] / 1e6, color=C_S1)
    _tpc_marks(ax, xpc)
    _ylim_from(ax, x, [d["qw"] / 1e6], xclip)
    ax.set_ylabel("$q_w$ (MW/m²)")
    ax.set_title("Wall heat flux")

    ax = axs[1, 0]
    ax.plot(x[s], d["htc"][s] / 1e3, color=C_S1)
    _tpc_marks(ax, xpc)
    _ylim_from(ax, x, [d["htc"] / 1e3], xclip)
    ax.set_ylabel("$h$ (kW/m²K)")
    ax.set_title("Heat transfer coefficient  $q_w/(T_w-T_b)$")

    ax = axs[1, 1]
    ax.plot(x[s], d["Nu"][s], color=C_S1, label="Simulation")
    ax.plot(x[s], d["Nu_DB"][s], color=C_S2, label="Dittus–Boelter")
    curves = [d["Nu"], d["Nu_DB"]]
    if "Nu_Jackson" in d:
        ax.plot(x[s], d["Nu_Jackson"][s], color=C_S3, label="Jackson (2002)")
        curves.append(d["Nu_Jackson"])
    _tpc_marks(ax, xpc)
    _ylim_from(ax, x, curves, xclip)
    ax.set_ylabel("$Nu_b$")
    ax.set_title("Nusselt number (bulk properties)")
    ax.legend(loc="upper right")
    for ax in axs[1]:
        ax.set_xlabel("x (m)")
    for ax in axs.flat:
        ax.set_xlim(0, x[-1])
    note = f"Entry region x < {xclip * 100:.0f} cm is off-scale in the h, q, Nu panels."
    if xpc is not None:
        note += f"  Dotted line: $T_b = T_{{pc}}$ at x = {xpc:.3f} m."
    fig.suptitle(f"{m['case_name']}: P = {m['P'] / 1e6:.1f} MPa, G = {m['G']:.0f} kg/m²s, "
                 f"D = {m['D'] * 1e3:.0f} mm, $T_{{in}}$ = {m['T_in'] - 273.15:.0f} °C, "
                 f"$T_w$ = {m['T_wall'] - 273.15:.0f} °C\n{note}", fontsize=10)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def _profile_stations(res, xs):
    idx = []
    for xv in xs:
        if xv <= res.x[-1] + 1e-12:
            idx.append(int(np.argmin(np.abs(res.x - xv))))
    return sorted(set(idx))


def plot_profiles(res, xs, outpath, wall=False):
    """Profiles at several x. Radial: r vertical, mirrored -R..+R. Wall: vs log y+."""
    import matplotlib.pyplot as plt

    from .animate import mirror_r, mirror_v
    apply_style()
    m = res.meta
    R, Tpc = m["R"], m.get("T_pc")
    idx = _profile_stations(res, xs)
    # ordinal single-hue ramp, light (inlet) -> dark (outlet), evenly spread
    colors = [seq_cmap()(t) for t in np.linspace(0.25, 1.0, len(idx))]
    specs = [("T", "T (°C)", lambda v: v - 273.15), ("rho", "ρ (kg/m³)", lambda v: v),
             ("cp", "$c_p$ (kJ/kg K)", lambda v: v / 1e3),
             ("u", "u, axial velocity (m/s)", lambda v: v)]
    if wall:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        axs = axs.flat
    else:
        fig, axs = plt.subplots(1, 4, figsize=(15, 6), sharey=True, constrained_layout=True)
    rm = mirror_r(res.r) * 1e3
    for ax, (key, lab, fn) in zip(axs, specs):
        for c, i in zip(colors, idx):
            prof = fn(res.fields[key][i])
            if wall:
                yplus = (R - res.r) * np.sqrt(res.axial["tauw"][i] * res.fields["rho"][i, -1]) \
                    / res.fields["mu"][i, -1]
                ax.semilogx(yplus[:-1], prof[:-1], color=c, label=f"x = {res.x[i]:.2f} m")
            else:
                ax.plot(mirror_v(prof), rm, color=c, label=f"x = {res.x[i]:.2f} m")
        if wall:
            ax.set_ylabel(lab)
            ax.set_xlabel("$y^+$ (wall units at the wall)")
            if key == "T" and Tpc:
                ax.axhline(Tpc - 273.15, color=C_REF, ls="--", lw=1.2)
                ax.text(ax.get_xlim()[0], Tpc - 273.15, "  $T_{pc}$", va="bottom", color=C_REF)
        else:
            ax.set_xlabel(lab)
            ax.set_ylim(-R * 1e3, R * 1e3)
            if key == "T" and Tpc:
                ax.axvline(Tpc - 273.15, color=C_REF, ls="--", lw=1.2)
                ax.text(Tpc - 273.15, 1.0, "$T_{pc}$", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", color=C_REF)
    if not wall:
        axs[0].set_ylabel("r (mm)")
    axs[0].legend(loc="center right" if not wall else "best", fontsize=8)
    title = "Near-wall profiles" if wall else "Radial profiles (mirrored about the axis)"
    fig.suptitle(f"{title} — {m['case_name']}", fontsize=11)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_field_map(res, outpath, var="rho", exaggeration=15.0):
    import matplotlib.pyplot as plt

    from .animate import section_figure
    apply_style()
    fig = section_figure(res, var, exaggeration)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def summarize(res, d):
    m = res.meta
    eb = energy_balance(res)
    Tpc = m.get("T_pc")
    lines = [
        f"case: {m['case_name']}",
        f"grid: N_radial={m['N_radial']}, N_axial={m['N_axial']}, dy1={m['dy1']:.3e} m, "
        f"runtime={m['runtime_s']:.1f} s",
        f"y+ of first node: max (wall units) = {np.max(d['yplus_w'][1:]):.3f}, "
        f"max (semi-local) = {np.max(d['yplus_sl'][1:]):.3f}"
        + ("   OK (<1)" if max(np.max(d['yplus_w'][1:]), np.max(d['yplus_sl'][1:])) < 1 else
           "   WARNING: y+ >= 1, refine radial grid"),
        f"T_pc = {Tpc - 273.15:.3f} C" if Tpc else "T_pc: n/a (constant properties)",
        f"outlet: Tb = {d['Tb'][-1] - 273.15:.2f} C, qw = {d['qw'][-1] / 1e6:.4f} MW/m2, "
        f"Nu = {d['Nu'][-1]:.1f}, pressure drop = {(m['P'] - d['p'][-1]) / 1e3:.3f} kPa",
        f"x(Tb = T_pc) = {x_at_Tpc(d, Tpc)}",
        f"energy balance: Q_wall = {eb['Q_wall_W']:.2f} W, dH = {eb['dH_W']:.2f} W, "
        f"discrete closure = {eb['closure_discrete']:.2e}",
        f"   independent (trapz q_w, rho(h)u h): closure = {eb['closure_independent']:.2e}",
        f"max |mass-flow error| = {eb['max_mass_error']:.2e}; "
        f"Picard iterations mean/max = {np.mean(d['iters'][1:]):.1f}/{int(np.max(d['iters']))}",
    ]
    return "\n".join(lines), eb

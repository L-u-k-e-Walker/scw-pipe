"""Verification suite.

  1. Energy balance closure (discrete and independent) for the base case.
  2. Grid independence: refinement 0.5 / 1 / 2 (radial and axial together),
     Richardson extrapolation and GCI on key outputs.
  3. Constant-property case vs Dittus-Boelter (and Gnielinski), plus friction
     factor vs Petukhov.
  4. Inlet profile: algebraic fully developed vs isothermal marching.
  5. Sensitivity: Van Driest damping with wall vs semi-local scaling.

python -m scwpipe.verify [config/default.yaml] [--out outputs/verification]
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import correlations as corr  # noqa: E402
from . import postprocess as pp  # noqa: E402
from .config import load_config  # noqa: E402
from .solver import MarchingSolver  # noqa: E402
from .style import C_REF, C_S1, C_S2, C_S3, apply_style, seq_cmap  # noqa: E402

QUIET = lambda *a, **k: None  # noqa: E731


def _run(cfg, log=QUIET):
    s = MarchingSolver(cfg, log=log)
    res = s.run()
    return res, pp.derive(res, s.props), s


def _at(d, key, xq):
    return float(np.interp(xq, d["x"], d[key]))


def grid_study(cfg, out, lines):
    levels = [0.5, 1.0, 2.0]
    xq = [0.1, 0.5, 1.0, 1.5, 2.0]
    runs = {}
    for f in levels:
        c = copy.deepcopy(cfg)
        c["grid"]["refinement"] = f
        res, d, s = _run(c)
        runs[f] = (res, d)
        lines.append(f"  refinement {f:>3}: N_r={res.meta['N_radial']:4d}, N_x={res.meta['N_axial']:5d}, "
                     f"max y+1={np.max(d['yplus_w'][1:]):.3f}, runtime {res.meta['runtime_s']:.1f} s")
    Tpc = cfg and runs[1.0][0].meta.get("T_pc")
    metrics = {"Tb_out [C]": lambda r, d: d["Tb"][-1] - 273.15,
               "Q_wall [W]": lambda r, d: d["Qcum"][-1],
               "dp [kPa]": lambda r, d: (r.meta["P"] - d["p"][-1]) / 1e3}
    for xv in xq:
        metrics[f"Nu(x={xv})"] = (lambda xv: lambda r, d: _at(d, "Nu", xv))(xv)
    if Tpc:
        metrics["x(Tb=Tpc) [m]"] = lambda r, d: pp.x_at_Tpc(d, Tpc) or np.nan
    lines.append("")
    lines.append(f"  {'quantity':<16}{'coarse':>12}{'medium':>12}{'fine':>12}{'extrap.':>12}"
                 f"{'p_obs':>7}{'GCI_fine':>10}{'fine-med':>10}")
    for name, fn in metrics.items():
        f1, f2, f3 = (fn(*runs[l]) for l in (2.0, 1.0, 0.5))  # fine, medium, coarse
        e21, e32 = f2 - f1, f3 - f2
        r = 2.0
        if e21 != 0 and e32 / e21 > 0:
            p = np.log(e32 / e21) / np.log(r)
            ext = f1 + (f1 - f2) / (r**p - 1)
            gci = 1.25 * abs((f1 - f2) / f1) / (r**p - 1)
            ptxt, gtxt, etxt = f"{p:7.2f}", f"{100 * gci:9.3f}%", f"{ext:12.5g}"
        else:
            ptxt, gtxt, etxt = "    osc", "      n/a", "         n/a"
        lines.append(f"  {name:<16}{f3:12.5g}{f2:12.5g}{f1:12.5g}{etxt}{ptxt}{gtxt}"
                     f"{100 * (f1 - f2) / f1:9.3f}%")
    apply_style()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    cols = {0.5: C_S1, 1.0: C_S2, 2.0: C_S3}
    for f, (res, d) in runs.items():
        lab = f"refinement {f} (N_r={res.meta['N_radial']}, N_x={res.meta['N_axial']})"
        axs[0].plot(d["x"][1:], d["Tb"][1:] - 273.15, color=cols[f], label=lab)
        axs[1].plot(d["x"][1:], d["Nu"][1:], color=cols[f], label=lab)
    axs[0].set_ylabel("$T_b$ (°C)")
    axs[1].set_ylabel("$Nu_b$")
    pp._ylim_from(axs[1], d["x"], [d["Nu"]], 5 * cfg["D"])
    for ax in axs:
        ax.set_xlabel("x (m)")
    axs[0].legend(loc="lower right", fontsize=8)
    axs[0].set_title("Bulk temperature")
    axs[1].set_title("Nusselt number")
    fig.suptitle("Grid independence (radial + axial refined together)", fontsize=11)
    fig.savefig(out / "grid_independence.png", dpi=150)
    plt.close(fig)
    return runs


def constant_property(cfg_path, out, lines):
    cfg = load_config(cfg_path)
    res, d, s = _run(cfg)
    D = cfg["D"]
    xD = d["x"] / D
    Re, Pr = d["Re_b"][-1], d["Pr_b"][-1]
    lines.append(f"  Re = {Re:.4g}, Pr = {Pr:.4f}, T_w - T_in = {cfg['T_wall'] - cfg['T_in']:.1f} K "
                 f"(N_r={res.meta['N_radial']}, N_x={res.meta['N_axial']})")
    msk = xD >= 100
    Nu_fd = float(np.mean(d["Nu"][msk]))
    Nu_db, Nu_gn = corr.dittus_boelter(Re, Pr, 0.4), corr.gnielinski(Re, Pr)
    lines.append(f"  Nu (mean over x/D >= 100) = {Nu_fd:.2f}")
    lines.append(f"  Dittus-Boelter (n=0.4)    = {Nu_db:.2f}   -> sim/DB = {Nu_fd / Nu_db:.3f}")
    lines.append(f"  Gnielinski                = {Nu_gn:.2f}   -> sim/Gn = {Nu_fd / Nu_gn:.3f}")
    f_sim = float(np.mean(d["f_fanning4"][msk]))
    f_pet = corr.petukhov_friction(Re)
    lines.append(f"  Darcy friction factor: sim = {f_sim:.5f}, Petukhov = {f_pet:.5f} "
                 f"-> ratio {f_sim / f_pet:.3f}")
    eb = pp.energy_balance(res)
    lines.append(f"  energy closure (discrete / independent): {eb['closure_discrete']:.2e} / "
                 f"{eb['closure_independent']:.2e}")
    lines.append("  note: correlations are for uniform heat flux; for constant wall temperature the "
                 "fully developed turbulent Nu is typically a few % lower at Pr ~ 1.")
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(xD[1:], d["Nu"][1:], color=C_S1, label="Simulation (constant properties)")
    ax.axhline(Nu_db, color=C_S2, label=f"Dittus–Boelter = {Nu_db:.0f}")
    ax.axhline(Nu_gn, color=C_S3, label=f"Gnielinski = {Nu_gn:.0f}")
    ax.set_ylim(0, 2.0 * Nu_db)
    ax.set_xlim(0, xD[-1])
    ax.set_xlabel("x/D")
    ax.set_ylabel("Nu")
    ax.set_title(f"Constant-property verification, Re = {Re:.3g}, Pr = {Pr:.3f}")
    ax.legend(loc="upper right")
    fig.savefig(out / "constant_property_nu.png", dpi=150)
    plt.close(fig)


def inlet_check(cfg, lines, out):
    s = MarchingSolver(cfg, log=QUIET)
    g = s.grid
    p = s.props.at_h(np.array([s.h_in]))
    rho, mu = float(p.rho[0]), float(p.mu[0])
    u_alg = s.turb.fully_developed(g, rho, mu, s.mdot_pr)
    u_mar = s.develop_by_marching()
    Ub = cfg["G"] / rho
    Re = cfg["G"] * cfg["D"] / mu
    tw = lambda u: mu * u[-2] / g.dy1  # noqa: E731
    f_alg, f_mar = 8 * tw(u_alg) / (rho * Ub**2), 8 * tw(u_mar) / (rho * Ub**2)
    lines.append(f"  Re_in = {Re:.4g}; max |u_alg - u_march|/U_b = "
                 f"{np.max(np.abs(u_alg - u_mar)) / Ub:.2e}")
    lines.append(f"  Darcy f: algebraic = {f_alg:.5f}, marched = {f_mar:.5f}, "
                 f"Petukhov = {corr.petukhov_friction(Re):.5f}, Blasius = {0.316 * Re**-0.25:.5f}")
    lines.append(f"  centreline/bulk velocity = {u_alg[0] / Ub:.3f}")


def sensitivity(cfg, base_d, out, lines):
    c = copy.deepcopy(cfg)
    c["turbulence"]["damping_scaling"] = "semilocal"
    res, d, _ = _run(c)
    xs = [0.25, 0.5, 1.0, 1.5, 2.0]
    lines.append("  x [m]   Nu(wall)  Nu(semilocal)  Nu_DB   Nu_Jackson")
    for xv in xs:
        lines.append(f"  {xv:5.2f} {_at(base_d, 'Nu', xv):9.1f} {_at(d, 'Nu', xv):13.1f} "
                     f"{_at(base_d, 'Nu_DB', xv):8.1f} {_at(base_d, 'Nu_Jackson', xv):10.1f}")
    lines.append(f"  Tb_out: wall {base_d['Tb'][-1] - 273.15:.2f} C, semilocal {d['Tb'][-1] - 273.15:.2f} C")
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    s = slice(1, None)
    ax.plot(base_d["x"][s], base_d["Nu"][s], color=C_S1, label="Van Driest, wall scaling")
    ax.plot(d["x"][s], d["Nu"][s], color=C_S2, label="Van Driest, semi-local scaling")
    ax.plot(base_d["x"][s], base_d["Nu_Jackson"][s], color=C_S3, label="Jackson (2002)")
    pp._ylim_from(ax, d["x"], [base_d["Nu"], d["Nu"], base_d["Nu_Jackson"]], 5 * cfg["D"])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("$Nu_b$")
    ax.set_title("Sensitivity to Van Driest y⁺ scaling")
    ax.legend(loc="upper left")
    fig.savefig(out / "damping_sensitivity.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", nargs="?", default="config/default.yaml")
    ap.add_argument("--constprop", default="config/constprop.yaml")
    ap.add_argument("--out", default="outputs/verification")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    L = []

    print("[verify] 1/5 base case + energy balance")
    res, d, s = _run(cfg)
    text, eb = pp.summarize(res, d)
    L += ["== 1. Base case and energy balance", *("  " + t for t in text.splitlines()),
          f"  table: {getattr(s.props, 'n_points', 'n/a')} points in h"]
    print("[verify] 2/5 grid independence (3 levels)")
    L += ["", "== 2. Grid independence (refinement factor 2 between levels, radial + axial)"]
    grid_study(cfg, out, L)
    print("[verify] 3/5 constant-property case")
    L += ["", "== 3. Constant-property case vs correlations"]
    constant_property(a.constprop, out, L)
    print("[verify] 4/5 inlet profile")
    L += ["", "== 4. Inlet fully developed profile"]
    inlet_check(cfg, L, out)
    print("[verify] 5/5 damping sensitivity")
    L += ["", "== 5. Turbulence-model sensitivity (base case)"]
    sensitivity(cfg, d, out, L)
    txt = "\n".join(L) + "\n"
    (out / "verification.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

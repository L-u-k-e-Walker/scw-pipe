"""Animation: mirrored pipe section heatmap + radial profiles at a moving marker.

Usage: python -m scwpipe.animate outputs/base/results.npz [--var T] [--frames 120]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from .style import C_REF, C_S1, C_S2, C_S3, TEXT, apply_style, seq_cmap

LABELS = {"rho": ("ρ", "kg/m³", lambda v: v), "T": ("T", "°C", lambda v: v - 273.15),
          "cp": ("$c_p$", "kJ/kg K", lambda v: v / 1e3), "u": ("u", "m/s", lambda v: v)}
C_PC = C_S2  # highlight colour for the T = T_pc isotherm / pseudocritical crossing


def _mirror(res, var, max_cols=900):
    x = res.x
    step = max(1, len(x) // max_cols)
    idx = np.arange(0, len(x), step)
    if idx[-1] != len(x) - 1:
        idx = np.append(idx, len(x) - 1)
    r = res.r * 1e3
    rr = np.concatenate([-r[::-1], r[1:]])
    Z = res.fields[var][idx]
    ZZ = np.concatenate([Z[:, ::-1], Z[:, 1:]], axis=1)
    return x[idx], rr, ZZ


def draw_section(ax, res, var="rho", fig=None, cbar=True, n_r=400):
    """Mirrored x-r heatmap (resampled to a uniform radial grid for a fast imshow)."""
    sym, unit, fn = LABELS[var]
    xs, rr, ZZ = _mirror(res, var)
    ru = np.linspace(rr[0], rr[-1], n_r)
    Zu = np.array([np.interp(ru, rr, row) for row in fn(ZZ)])
    pc = ax.imshow(Zu.T, origin="lower", aspect="auto", cmap=seq_cmap(),
                   extent=[xs[0], xs[-1], rr[0], rr[-1]], interpolation="bilinear")
    Tpc = res.meta.get("T_pc")
    handles = []
    if Tpc:
        _, _, TT = _mirror(res, "T")
        cs = ax.contour(xs, rr, TT.T, levels=[Tpc], colors=[C_PC], linewidths=1.6,
                        linestyles="--")
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=C_PC, ls="--", lw=1.6,
                              label=f"T = $T_{{pc}}$ ({Tpc - 273.15:.1f} °C)"))
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(rr[0], rr[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("r (mm)")
    ax.grid(False)
    ax.set_title(f"Pipe section, {sym} (radius exaggerated ≈ {res.meta['L'] / res.meta['D'] / 4:.0f}×)")
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=True, framealpha=0.85)
    if cbar and fig is not None:
        cb = fig.colorbar(pc, ax=ax, pad=0.01, fraction=0.03)
        cb.set_label(f"{sym} ({unit})")
    return pc


def _r_pc(T, r, Tpc):
    """Radius where T first exceeds T_pc moving from axis to wall (None if never)."""
    if Tpc is None or T.max() < Tpc:
        return None
    if T[0] >= Tpc:
        return 0.0
    i = int(np.argmax(T >= Tpc))
    return float(np.interp(Tpc, T[i - 1:i + 1], r[i - 1:i + 1]))


def find_ffmpeg(cfg_path=None):
    for cand in (cfg_path, os.environ.get("FFMPEG_PATH"), shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def make_animation(res, outdir, var="rho", frames=160, fps=16, dpi=100, gif_dpi=70,
                   ffmpeg_path=None, log=print):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    apply_style()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    m = res.meta
    R, Tpc = m["R"], m.get("T_pc")
    x, r = res.x, res.r
    rR = r / R
    f = res.fields
    idx = np.unique(np.searchsorted(x, np.linspace(x[1], x[-1], frames)))

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.32,
                          left=0.05, right=0.97, top=0.9, bottom=0.08)
    ax_top = fig.add_subplot(gs[0, :])
    draw_section(ax_top, res, var, fig=fig)
    marker = ax_top.axvline(x[idx[0]], color=TEXT, lw=1.8)

    panels = []
    for j, key in enumerate(["rho", "cp", "u"]):
        ax = fig.add_subplot(gs[1, j])
        sym, unit, fn = LABELS[key]
        data = fn(f[key][idx])
        ax.plot(rR, fn(f[key][0]), color=C_REF, lw=1.0, ls=":", label="inlet")
        (ln,) = ax.plot(rR, data[0], color=C_S1, lw=2)
        lo, hi = data.min(), data.max()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_xlim(0, 1)
        ax.set_xlabel("r/R")
        ax.set_title(f"{sym} ({unit})")
        vline = ax.axvline(np.nan, color=C_PC, ls="--", lw=1.4)
        span = ax.axvspan(0, 0, color=C_PC, alpha=0.12, lw=0)
        panels.append((key, fn, ln, vline, span, ax))
    panels[0][5].legend(loc="lower left", fontsize=8)

    # wall-region zoom: normalized quantities vs y+ (log)
    axw = fig.add_subplot(gs[1, 3])
    rho_in = f["rho"][0, 0]
    cp_ref = max(np.max(f["cp"]), 1e-30)
    wl = {}
    for key, c, lab in [("rho", C_S1, "ρ/ρ$_{in}$"), ("cp", C_S2, "$c_p/c_{p,max}$"),
                        ("u", C_S3, "u/$u_{axis}$")]:
        (wl[key],) = axw.semilogx([], [], color=c, lw=2, label=lab)
    wv = axw.axvline(np.nan, color=TEXT, ls="--", lw=1.2, label="T = $T_{pc}$")
    axw.set_xlim(0.1, 2000)
    axw.set_ylim(0, 1.08)
    axw.set_xlabel("$y^+$ (wall units at the wall)")
    axw.set_title("Wall region (normalized)")
    axw.legend(loc="upper left", fontsize=8)
    title = fig.suptitle("", fontsize=12)

    def update(n):
        i = idx[n]
        marker.set_xdata([x[i], x[i]])
        T = f["T"][i]
        rpc = _r_pc(T, r, Tpc)
        for key, fn, ln, vline, span, ax in panels:
            ln.set_ydata(fn(f[key][i]))
            if rpc is not None:
                vline.set_xdata([rpc / R] * 2)
                span.set_x(rpc / R)
                span.set_width(1.0 - rpc / R)
            else:
                vline.set_xdata([np.nan] * 2)
                span.set_width(0.0)
        yplus = (R - r) * np.sqrt(res.axial["tauw"][i] * f["rho"][i, -1]) / f["mu"][i, -1]
        s = slice(0, -1)
        wl["rho"].set_data(yplus[s], f["rho"][i][s] / rho_in)
        wl["cp"].set_data(yplus[s], f["cp"][i][s] / cp_ref)
        wl["u"].set_data(yplus[s], f["u"][i][s] / f["u"][i, 0])
        if rpc is not None:
            wv.set_xdata([(R - rpc) * np.sqrt(res.axial["tauw"][i] * f["rho"][i, -1])
                          / f["mu"][i, -1]] * 2)
        else:
            wv.set_xdata([np.nan] * 2)
        hb = res.axial["Tb"][i] - 273.15
        pc_txt = ""
        if Tpc:
            if rpc is None:
                pc_txt = "   |   T < $T_{pc}$ everywhere"
            else:
                pc_txt = (f"   |   T > $T_{{pc}}$ for r/R > {rpc / R:.3f} "
                          f"(y = {(R - rpc) * 1e6:.0f} µm, shaded)")
        title.set_text(f"x = {x[i]:.3f} m  (x/D = {x[i] / m['D']:.0f})   "
                       f"$T_b$ = {hb:.1f} °C   $T_w$ = {m['T_wall'] - 273.15:.0f} °C{pc_txt}")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    out = {}
    ff = find_ffmpeg(ffmpeg_path)
    if ff:
        mpl.rcParams["animation.ffmpeg_path"] = ff
        w = animation.FFMpegWriter(fps=fps, bitrate=3000,
                                   extra_args=["-pix_fmt", "yuv420p", "-vcodec", "libx264"])
        p = outdir / f"animation_{var}.mp4"
        anim.save(p, writer=w, dpi=dpi)
        out["mp4"] = p
        log(f"[anim] wrote {p}")
    else:
        log("[anim] ffmpeg not found (set animation.ffmpeg_path or $FFMPEG_PATH); MP4 skipped")
    p = outdir / f"animation_{var}.gif"
    anim.save(p, writer=animation.PillowWriter(fps=fps), dpi=gif_dpi)
    out["gif"] = p
    log(f"[anim] wrote {p}")
    # also save one representative still
    update(len(idx) * 3 // 4)
    fig.savefig(outdir / f"animation_{var}_frame.png", dpi=dpi)
    plt.close(fig)
    return out


def main(argv=None):
    from .solver import Results
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results")
    ap.add_argument("--var", default="rho", choices=["rho", "T"])
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--ffmpeg", default=None)
    a = ap.parse_args(argv)
    res = Results.load(a.results)
    make_animation(res, Path(a.results).parent, a.var, a.frames, a.fps, ffmpeg_path=a.ffmpeg)


if __name__ == "__main__":
    main()

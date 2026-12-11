"""Animation: mirrored pipe section heatmap + radial profiles at a moving marker.

Usage: python -m scwpipe.animate outputs/base/results.npz [--var rho T] [--frames 120]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from .style import C_REF, C_S1, C_S2, C_S3, TEXT, apply_style, seq_cmap

LABELS = {"rho": ("ρ", "kg/m³", lambda v: v), "T": ("T", "°C", lambda v: v - 273.15),
          "cp": ("$c_p$", "kJ/kg K", lambda v: v / 1e3), "u": ("u (axial)", "m/s", lambda v: v),
          "v": ("v", "mm/s, + outward", lambda v: v * 1e3)}
C_PC = C_S2  # highlight colour for the T > T_pc region in the profile panels
# per heatmap variable: colormap hue, colour of the T = T_pc isotherm drawn on it
MAP_STYLE = {"rho": ("rho", "white"), "T": ("temp", TEXT)}
PHASE_NAMES = ("liquid-like core (T < $T_{pc}$ except a thin wall layer)",
               "transition: $T_{pc}$ front moving from wall to axis",
               "gas-like: T > $T_{pc}$ across the whole section")
DEFAULT_EXAGGERATION = 15.0

# layout (inches)
FIG_W = 16.0
LEFT, RIGHT_MAP = 0.75, 1.15          # margins around the heatmap (right holds colorbar)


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


def mirror_r(r):
    """Radial coordinate mirrored through the axis: -R..0..R."""
    return np.concatenate([-r[::-1], r[1:]])


def mirror_v(v):
    """Node values mirrored to match mirror_r."""
    return np.concatenate([v[::-1], v[1:]])


def section_height_in(res, width_in, exaggeration):
    """Drawn height of the pipe for a given drawn length and radial stretch."""
    m = res.meta
    return width_in * m["D"] * exaggeration / m["L"]


def draw_section(ax, res, var="rho", cax=None, exaggeration=DEFAULT_EXAGGERATION, n_r=300):
    """Mirrored x-r heatmap with a true aspect (radius stretched `exaggeration` times)."""
    sym, unit, fn = LABELS[var]
    hue, c_iso = MAP_STYLE[var]
    xs, rr, ZZ = _mirror(res, var)
    ru = rr[0] + (np.arange(n_r) + 0.5) * (rr[-1] - rr[0]) / n_r   # pixel centres
    Zu = np.array([np.interp(ru, rr, row) for row in fn(ZZ)])
    # colour range from what is drawn; the micron-thin wall layer goes on an extend arrow
    vmin, vmax = float(Zu.min()), float(Zu.max())
    full = fn(ZZ)
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max",
              (True, True): "both"}[(full.min() < vmin - 1e-9, full.max() > vmax + 1e-9)]
    im = ax.imshow(Zu.T, origin="lower", cmap=seq_cmap(hue), vmin=vmin, vmax=vmax,
                   extent=[xs[0], xs[-1], rr[0], rr[-1]], interpolation="bilinear")
    ax.set_aspect(exaggeration * 1e-3)   # x in m, r in mm
    Tpc = res.meta.get("T_pc")
    if Tpc:
        _, _, TT = _mirror(res, "T")
        ax.contour(xs, rr, TT.T, levels=[Tpc], colors=[c_iso], linewidths=1.4,
                   linestyles="--")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(rr[0], rr[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("r (mm)")
    ax.grid(False)
    iso = f";  dashed: T = $T_{{pc}}$ = {Tpc - 273.15:.1f} °C" if Tpc else ""
    ax.set_title(f"Pipe section, {sym}  (radius stretched {exaggeration:g}×){iso}")
    if cax is not None:
        cax.grid(False)
        cb = ax.figure.colorbar(im, cax=cax, extend=extend)
        cb.set_label(f"{sym} ({unit})")
        if extend != "neither":
            wall = fn(res.fields[var][1:, -1]).mean()
            cb.ax.set_title(f"wall\n{wall:.0f}", fontsize=7, color=C_REF, loc="left")
        cb.outline.set_visible(False)
    return im


def section_figure(res, var, exaggeration=DEFAULT_EXAGGERATION, width=14.0):
    """Stand-alone section figure sized to the pipe's drawn aspect."""
    import matplotlib.pyplot as plt
    w_ax = width - LEFT - RIGHT_MAP
    h_ax = section_height_in(res, w_ax, exaggeration)
    top, bot = 0.45, 0.6
    H = h_ax + top + bot
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([LEFT / width, bot / H, w_ax / width, h_ax / H])
    cax = fig.add_axes([(LEFT + w_ax + 0.15) / width, bot / H, 0.15 / width, h_ax / H])
    draw_section(ax, res, var, cax=cax, exaggeration=exaggeration)
    return fig


def _r_pc(T, r, Tpc):
    """Radius where T first exceeds T_pc moving from axis to wall (None if never)."""
    if Tpc is None or T.max() < Tpc:
        return None
    if T[0] >= Tpc:
        return 0.0
    i = int(np.argmax(T >= Tpc))
    return float(np.interp(Tpc, T[i - 1:i + 1], r[i - 1:i + 1]))


def phase_bounds(res, layer_frac=0.05):
    """x where the T > T_pc wall layer reaches layer_frac*R, and where the axis passes T_pc."""
    Tpc, R = res.meta.get("T_pc"), res.meta["R"]
    if not Tpc:
        return None
    T = res.fields["T"]
    rpc = np.array([_r_pc(t, res.r, Tpc) if _r_pc(t, res.r, Tpc) is not None else R for t in T])
    a = np.flatnonzero(rpc <= (1 - layer_frac) * R)
    b = np.flatnonzero(T[:, 0] >= Tpc)
    if len(a) == 0 or len(b) == 0:
        return None
    return float(res.x[a[0]]), float(res.x[b[0]])


def frame_indices(res, frames, pacing="phase", fractions=(0.25, 0.5, 0.25)):
    """Station indices for each frame: uniform in x, or paced so each phase gets a set
    share of the animation time (the marker moves at a different speed in each phase)."""
    x = res.x
    pb = phase_bounds(res) if pacing == "phase" else None
    if pb is None:
        xs = np.linspace(x[1], x[-1], frames)
    else:
        edges = [x[1], pb[0], pb[1], x[-1]]
        n = np.round(np.asarray(fractions) / np.sum(fractions) * frames).astype(int)
        xs = np.concatenate([np.linspace(edges[k], edges[k + 1], n[k], endpoint=(k == 2))
                             for k in range(3)])
    idx = np.searchsorted(x, xs).clip(1, len(x) - 1)
    return np.unique(idx), pb


def find_ffmpeg(cfg_path=None):
    for cand in (cfg_path, os.environ.get("FFMPEG_PATH"), shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def make_animation(res, outdir, var="rho", frames=320, fps=20, dpi=100, gif_dpi=70,
                   ffmpeg_path=None, exaggeration=DEFAULT_EXAGGERATION, pacing="phase",
                   phase_fractions=(0.25, 0.5, 0.25), log=print):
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
    f = res.fields
    idx, pb = frame_indices(res, frames, pacing, phase_fractions)

    # --- layout in inches: title | heatmap | x label | profiles row
    W = FIG_W
    w_map = W - LEFT - RIGHT_MAP
    h_map = section_height_in(res, w_map, exaggeration)
    t_title, t_maptitle, gap, h_prof, b_bot = 0.8, 0.35, 0.95, 3.6, 0.65
    H = t_title + t_maptitle + h_map + gap + 0.35 + h_prof + b_bot
    fig = plt.figure(figsize=(W, H))
    y_map = H - t_title - t_maptitle - h_map
    ax_top = fig.add_axes([LEFT / W, y_map / H, w_map / W, h_map / H])
    cax = fig.add_axes([(LEFT + w_map + 0.15) / W, y_map / H, 0.15 / W, h_map / H])
    draw_section(ax_top, res, var, cax=cax, exaggeration=exaggeration)
    if pb is not None:   # phase boundaries
        for xb in pb:
            ax_top.axvline(xb, color=C_REF, ls=":", lw=1.2)
    marker = ax_top.axvline(x[idx[0]], color=TEXT, lw=1.8)

    n_p = 5
    p_left, p_right, p_gap = 0.75, 0.3, 0.35
    zoom_gap = 0.9                      # wall zoom has its own y axis
    p_w = (W - p_left - p_right - (n_p - 2) * p_gap - zoom_gap) / n_p
    xs_in = [p_left + j * (p_w + p_gap) for j in range(n_p - 1)]
    xs_in.append(xs_in[-1] + p_w + zoom_gap)
    prof_axes = [fig.add_axes([xl / W, b_bot / H, p_w / W, h_prof / H]) for xl in xs_in]

    # profile panels: r vertical (-R..+R, mm), profile mirrored about the axis
    Rmm = R * 1e3
    rm = mirror_r(r) * 1e3
    panels = []
    for j, (ax, key) in enumerate(zip(prof_axes, ["T", "rho", "cp", "u"])):
        sym, unit, fn = LABELS[key]
        data = fn(f[key][idx])
        inlet = fn(f[key][0])
        ax.plot(mirror_v(inlet), rm, color=C_REF, lw=1.0, ls=":", label="inlet")
        (ln,) = ax.plot(mirror_v(data[0]), rm, color=C_S1, lw=2, label="at marker")
        if key == "v":   # v spikes right at the inlet step; scale to the developing region
            dd = data[x[idx] >= 5 * m["D"]]
            lo, hi = min(dd.min(), 0.0), max(dd.max(), 0.0)
        else:
            lo, hi = min(data.min(), inlet.min()), max(data.max(), inlet.max())
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.set_ylim(-Rmm, Rmm)
        ax.set_xlabel(f"{sym} ({unit})")
        ax.set_title(f"{sym} profile")
        if j == 0:
            ax.set_ylabel("r (mm)")
        else:
            ax.tick_params(labelleft=False)
        if key == "T" and Tpc:
            ax.axvline(Tpc - 273.15, color=C_REF, ls="--", lw=1.0)
            ax.text(Tpc - 273.15, 1.0, "$T_{pc}$", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=C_REF, fontsize=9)
        lines = (ax.axhline(np.nan, color=C_PC, ls="--", lw=1.4),
                 ax.axhline(np.nan, color=C_PC, ls="--", lw=1.4))
        spans = (ax.axhspan(0, 0, color=C_PC, alpha=0.12, lw=0),
                 ax.axhspan(0, 0, color=C_PC, alpha=0.12, lw=0))
        panels.append((key, fn, ln, lines, spans, ax))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h0, _ = panels[0][5].get_legend_handles_labels()
    if Tpc:
        h0 += [Line2D([], [], color=C_PC, ls="--", lw=1.4, label="T = $T_{pc}$ at marker"),
               Patch(color=C_PC, alpha=0.25, lw=0, label="T > $T_{pc}$ (gas-like)")]
    panels[0][5].legend(handles=h0, loc="center right", fontsize=8, frameon=True,
                        framealpha=0.9, edgecolor="none")

    # wall-region zoom: normalized quantities vs y+ (log)
    axw = prof_axes[4]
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
    title = fig.text(0.5, 1 - 0.4 / H, "", ha="center", va="center", fontsize=12)

    def update(n):
        i = idx[n]
        marker.set_xdata([x[i], x[i]])
        T = f["T"][i]
        rpc = _r_pc(T, r, Tpc)
        for key, fn, ln, (l_up, l_dn), (s_up, s_dn), ax in panels:
            ln.set_xdata(mirror_v(fn(f[key][i])))
            if rpc is not None:
                rp = rpc * 1e3
                yl = [rp, rp] if rpc > 0 else [np.nan] * 2   # front has reached the axis
                l_up.set_ydata(yl)
                l_dn.set_ydata([-v for v in yl])
                s_up.set_y(rp)
                s_up.set_height(Rmm - rp)
                s_dn.set_y(-Rmm)
                s_dn.set_height(Rmm - rp)
            else:
                l_up.set_ydata([np.nan] * 2)
                l_dn.set_ydata([np.nan] * 2)
                s_up.set_height(0.0)
                s_dn.set_height(0.0)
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
            elif rpc <= 0:
                pc_txt = "   |   T > $T_{pc}$ across the whole section (shaded)"
            else:
                pc_txt = (f"   |   T > $T_{{pc}}$ for |r| > {rpc * 1e3:.2f} mm "
                          f"(y = {(R - rpc) * 1e6:.0f} µm, shaded)")
        ph = ""
        if pb is not None:
            k = 0 if x[i] < pb[0] else (1 if x[i] < pb[1] else 2)
            ph = f"\nPhase {k + 1}/3: {PHASE_NAMES[k]}   (dotted lines on the section)"
        title.set_text(f"x = {x[i]:.3f} m  (x/D = {x[i] / m['D']:.0f})   "
                       f"$T_b$ = {hb:.1f} °C   $T_w$ = {m['T_wall'] - 273.15:.0f} °C{pc_txt}{ph}")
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
    update(len(idx) // 2)   # mid-transition when paced by phase
    fig.savefig(outdir / f"animation_{var}_frame.png", dpi=dpi)
    plt.close(fig)
    return out


def main(argv=None):
    from .solver import Results
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results")
    ap.add_argument("--var", nargs="+", default=["rho", "T"], choices=["rho", "T"])
    ap.add_argument("--frames", type=int, default=320)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--pacing", default="phase", choices=["phase", "uniform"])
    ap.add_argument("--exaggeration", type=float, default=DEFAULT_EXAGGERATION)
    ap.add_argument("--ffmpeg", default=None)
    a = ap.parse_args(argv)
    res = Results.load(a.results)
    for v in a.var:
        make_animation(res, Path(a.results).parent, v, a.frames, a.fps, ffmpeg_path=a.ffmpeg,
                       exaggeration=a.exaggeration, pacing=a.pacing)


if __name__ == "__main__":
    main()

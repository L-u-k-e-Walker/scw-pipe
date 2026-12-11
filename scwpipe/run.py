"""Run a case: python -m scwpipe.run config/default.yaml [--no-anim] [--out DIR]"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from .config import load_config  # noqa: E402
from . import postprocess as pp  # noqa: E402
from .solver import MarchingSolver  # noqa: E402


def _variables(cfg):
    a = cfg["animation"]
    v = a.get("variable") or a["variables"]   # legacy single 'variable' key still accepted
    return [v] if isinstance(v, str) else list(v)


def run_case(cfg, outdir=None, animate=None, plots=None, log=print):
    outdir = Path(outdir or cfg["output"]["dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    solver = MarchingSolver(cfg, log=log)
    res = solver.run()
    res.meta["cfg"] = {k: v for k, v in cfg.items()}
    res.save(outdir / "results.npz")
    d = pp.derive(res, solver.props)
    pp.write_csv(res, d, outdir, cfg["output"]["n_field_stations"], cfg["output"]["profile_x_m"])
    text, eb = pp.summarize(res, d)
    (outdir / "summary.txt").write_text(text + "\n")
    log(text)
    if plots if plots is not None else cfg["output"]["plots"]:
        pp.plot_axial(res, d, outdir / "axial.png")
        pp.plot_profiles(res, cfg["output"]["profile_x_m"], outdir / "radial_profiles.png")
        pp.plot_profiles(res, cfg["output"]["profile_x_m"], outdir / "wall_profiles.png", wall=True)
        for v in _variables(cfg):
            pp.plot_field_map(res, outdir / f"section_{v}.png", v,
                              cfg["animation"]["radial_exaggeration"])
    a = cfg["animation"]
    if animate if animate is not None else a["enabled"]:
        from .animate import make_animation
        for v in _variables(cfg):
            make_animation(res, outdir, v, a["frames"], a["fps"], a["dpi"], a["gif_dpi"],
                           a["ffmpeg_path"], exaggeration=a["radial_exaggeration"],
                           pacing=a["pacing"], phase_fractions=a["phase_fractions"], log=log)
    return res, d, solver


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", nargs="?", default="config/default.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-anim", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run_case(cfg, a.out, animate=False if a.no_anim else None)


if __name__ == "__main__":
    main()

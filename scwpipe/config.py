"""Configuration loading (YAML) with defaults and derived SI quantities."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "case_name": "base",
    "fluid": "Water",
    "pressure_MPa": 25.0,
    "T_in_C": 350.0,
    "T_wall_C": 450.0,
    "D_mm": 10.0,
    "G_kg_m2s": 1000.0,
    "L_m": 2.0,
    "properties": {
        "model": "coolprop",        # coolprop | constant
        "T_ref_C": None,            # constant model: evaluate props here (default T_in)
        "table_T_margin_C": 25.0,   # table spans [T_in - m, T_wall + m]
        "table_tol": 5.0e-5,        # max rel. linear-interp error at bisection midpoints
        "table_n0": 200,
        "table_max_points": 40000,
        "cache_dir": "cache",
    },
    "turbulence": {
        "model": "mixing_length",   # mixing_length | low_re_k_epsilon (stub)
        "Pr_t": 0.9,
        "kappa": 0.41,
        "A_plus": 26.0,
        "length_scale": "nikuradse",  # nikuradse | kappa_y
        "damping_scaling": "wall",    # wall | semilocal
    },
    "grid": {
        "refinement": 1.0,          # >1 refines both radial and axial grids
        "radial": {
            "yplus_first_target": 0.3,
            "growth": 1.08,
            "dy_max_over_R": 0.02,
        },
        "axial": {
            "dx_first_m": 1.0e-5,
            "growth": 1.03,
            "dx_max_m": 1.0e-3,
        },
    },
    "solver": {
        "max_picard": 60,
        "tol": 1.0e-8,
        "relax_h": 1.0,
        "verbose_every": 250,
    },
    "inlet": {
        "profile": "fully_developed",  # fully_developed | fully_developed_marching | uniform
    },
    "output": {
        "dir": "outputs/base",
        "n_field_stations": 200,
        "profile_x_m": [0.01, 0.05, 0.2, 0.5, 1.0, 1.5, 2.0],
        "plots": True,
    },
    "animation": {
        "enabled": True,
        "variables": ["rho", "T"],   # heatmap variable(s): rho and/or T
        "radial_exaggeration": 15.0, # radius drawn this many times its true scale
        "frames": 320,
        "fps": 20,
        "pacing": "phase",           # phase | uniform (frames evenly spaced in x)
        "phase_fractions": [0.25, 0.5, 0.25],  # share of animation time per phase
        "dpi": 100,
        "gif_dpi": 70,
        "ffmpeg_path": None,         # else $FFMPEG_PATH, else ffmpeg on PATH
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    user = {}
    if path is not None:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, user)
    if overrides:
        cfg = _merge(cfg, overrides)
    # derived SI values
    cfg["P"] = cfg["pressure_MPa"] * 1e6
    cfg["T_in"] = cfg["T_in_C"] + 273.15
    cfg["T_wall"] = cfg["T_wall_C"] + 273.15
    cfg["D"] = cfg["D_mm"] * 1e-3
    cfg["R"] = 0.5 * cfg["D"]
    cfg["G"] = cfg["G_kg_m2s"]
    cfg["L"] = cfg["L_m"]
    return cfg

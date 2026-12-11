# scw-pipe — heating of supercritical water in a pipe with fixed wall temperature

Steady, axisymmetric, parabolic (boundary-layer) marching solver for turbulent pipe
flow of water at supercritical pressure, resolving radial profiles of u, v, h, T, ρ,
c_p, μ, k and μ_t through the pseudocritical region.

![Temperature animation](docs/animation_T.gif)

*Base case (25 MPa, T_in = 350 °C, T_w = 450 °C, G = 1000 kg/m²s, D = 10 mm, L = 3 m).
Top: mirrored pipe section coloured by temperature (radius stretched 15×); the black dashed
curve is the pseudocritical isotherm T = T_pc = 384.9 °C and the dotted lines mark the three
phases. Bottom: T, ρ, c_p and axial velocity profiles at the moving marker, with the gas-like
region (T > T_pc) shaded, and a wall-region zoom. Animation time is split 25/50/25 % between
the liquid-like core, the transition and the fully gas-like section, so the marker moves at a
different speed in each.*

## Quick start

```bash
conda activate proc                       # or: conda env create -f environment.yml
export FFMPEG_PATH=$(which ffmpeg)        # only needed if ffmpeg is not on PATH
python -m scwpipe.run config/default.yaml # solve + CSV + plots + MP4/GIF  (~5 s solve, ~1 min animation)
python -m scwpipe.run config/default.yaml --no-anim
python -m scwpipe.verify                  # verification suite (~30 s)
python -m scwpipe.animate outputs/base/results.npz --var rho T   # re-animate from saved results
```

## Model

| | |
|---|---|
| Equations | continuity, axial momentum, energy in enthalpy form; no axial diffusion, no buoyancy, no viscous dissipation |
| Properties | evaluated at constant system pressure P; `dp/dx` only drives the flow |
| Discretization | finite volume in r (wall-clustered, geometric), implicit Euler in x, upwind radial convection |
| Per step | Picard iteration: μ_t → momentum (two tridiagonal solves, `u = u_a + (dp/dx)·u_b`, dp/dx chosen so mass flow is exact) → continuity (radial mass flux) → energy (tridiagonal) → properties from h |
| Energy flux | Γ_h = k/c_p,sec + μ_t/Pr_t with c_p,sec = Δh/ΔT across each face, so k ∂T/∂r is exact even where c_p peaks |
| Conservation | the x-term uses the upstream (ρu) and the discrete continuity equation, which makes the scheme identical to the conservative form: discrete energy balance closes to round-off |
| Turbulence | Prandtl mixing length (Nikuradse or κy) with Van Driest damping (A⁺ = 26), Pr_t = 0.9; y⁺ scaling `wall` (default) or `semilocal` |
| Inlet | fully developed turbulent profile (exact algebraic solution of the same mixing-length model), uniform T |
| Properties | CoolProp HEOS, pre-tabulated vs h at P with adaptive bisection (dense near T_pc); linear interpolation; cached in `cache/` |

### Swapping in a low-Re k–ε model
`scwpipe/turbulence.py` defines `TurbulenceModel` with hooks `begin_step`, `mut_faces`,
`end_step`, `fully_developed`. Each call gets a `FlowContext` (upstream ρu, face mass
fluxes, dx, current u/ρ/μ), which is everything needed to march k and ε with the same
operator (`discretization.assemble/solve`). `LowReKEpsilon` is a documented stub; if
`fully_developed` returns `None` the solver builds the inlet profile by isothermal marching
(`inlet.profile: fully_developed_marching` exercises that path).

## Configuration
`config/default.yaml` (P = 25 MPa, T_in = 350 °C, T_w = 450 °C, D = 10 mm,
G = 1000 kg/m²s, L = 3 m; the T_pc front reaches the axis at x ≈ 2.06 m). `grid.refinement` scales both grids; `grid.radial.yplus_first_target`
sets the first-cell size from an inlet estimate, and the actual first-node y⁺ (wall and
semi-local scaling) is reported along x.

## Outputs (`outputs/<case>/`)
| file | content |
|---|---|
| `axial.csv` | x, T_b, T_w, q_w, h, Nu, Re_b, Pr_b, Dittus–Boelter, Gnielinski, Jackson (2002), τ_w, f, dp/dx, p, y⁺, mass error |
| `fields.csv` | radial profiles (u, v, T, h, ρ, c_p, μ, k, μ_t) at ~200 stations |
| `results.npz` | all stations, all fields (used by the animation) |
| `summary.txt` | y⁺ check, energy balance, outlet values |
| `axial.png` | T_b/T_w, q_w, h, Nu vs x with T_pc and x(T_b = T_pc) marked |
| `radial_profiles.png`, `wall_profiles.png` | T, ρ, c_p, u vs r/R and vs y⁺ at several x |
| `section_{rho,T}.png`, `animation_{rho,T}.{mp4,gif}` | mirrored section heatmap of ρ and of T (radius stretched `animation.radial_exaggeration`×, default 15) with the T = T_pc isotherm; T, ρ, c_p, u (axial velocity) profiles (r vertical, mirrored about the axis) at a moving marker with the T > T_pc region shaded; wall-region zoom. Frames are paced by phase (`animation.pacing`): liquid-like core / transition (T_pc front moving wall → axis) / gas-like, 25/50/25 % of the run time, so the marker speed differs per phase |

Correlations: Dittus–Boelter Nu = 0.023 Re_b^0.8 Pr_b^0.4; Jackson (2002)
Nu = 0.0183 Re_b^0.82 Pr_b^0.5 (ρ_w/ρ_b)^0.3 (c̄_p/c_p,b)^n with
c̄_p = (h_w − h_b)/(T_w − T_b). Both are uniform-heat-flux correlations, while this case
has constant wall temperature.

## Verification (`python -m scwpipe.verify`, results in `outputs/verification/`)
1. **Energy balance**: discrete closure ~1e-15; independent check (trapezoidal ∫q_w dx
   vs Σρ(h)u h) ~1e-4. Mass-flow error ~1e-11.
2. **Grid independence**: three levels, ratio 2 in both directions; observed order ≈ 1.9,
   GCI ≈ 0.1 % on Nu, Q, Δp, outlet T_b.
3. **Constant properties** (Re = 1.4e5, Pr = 1.04): fully developed Nu within 3 % of
   Dittus–Boelter and 0.4 % of Gnielinski; friction factor within 1.5 % of Petukhov.
4. **Inlet**: algebraic and marched fully developed profiles agree to 2e-6 U_b.
5. **Sensitivity**: Van Driest wall vs semi-local y⁺ scaling changes Nu by ~10–20 % in
   the variable-property case (model-form uncertainty, not discretization).

## Limitations
No buoyancy (strongly relevant to real heat-transfer deterioration in vertical flow). No
axial conduction. Mixing-length closure is not calibrated for strong property variation.
Properties use the constant system pressure. The wall-temperature step at x = 0 makes
q_w singular there, so plots start at the first station downstream.

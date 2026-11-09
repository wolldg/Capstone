# PINN loss for the axisymmetric shallow-shell (Marguerre / Föppl–von Kármán) snap-through problem

Notes for `MFvK_loss.py` and `networks.py`. A prime (′) means d/dρ unless a row says d/dr.

## Variables and constants

| Symbol | Formula | Meaning | Value |
|---|---|---|---|
| r | | Radial distance from the disk axis | 0 to 6.35 mm |
| a | constant | Disk radius | 6.35 mm |
| ρ (rho) | ρ = r/a | Dimensionless radius: ρ = 0 at the apex, ρ = 1 at the rim | 0 to 1 |
| t | constant | Total thickness (both layers) | 0.2286 mm |
| h | | Stress-free dome rise: height of the alloy interface at the apex above the alloy interface at the rim | variable |
| w(r) | | Height of the alloy interface at radius r, measured from the interface at the rim | |
| μ (mu) | μ = h/t | Dome rise relative to the thickness | 1.75 to 2.84 for h = 0.40 to 0.65 mm |
| W(ρ) | W = w/t | Dimensionless interface height | |
| W0(ρ) | W0 ≈ μ(1 − ρ²) | Dimensionless stress-free dome shape (shallow spherical cap). W − W0 is the change of shape that the disk resists by bending | |
| ν (nu) | constant | Poisson's ratio, assumed from literature | 0.3 |
| E | constant | Young's modulus, from the material datasheet | 172 GPa |
| D | D = Et³/(12(1 − ν²)) | Bending stiffness | 189 N·mm = 0.189 N·m |

h here is the rise of the interface (mid-surface). `stress_free_dome.py --heights` takes the height of the bottom face after
spring-back, which is slightly larger (0.5000 mm bottom face = 0.4986 mm interface); convert before computing μ.

## Temperature

| Symbol | Formula | Meaning | Value |
|---|---|---|---|
| T | | Temperature | |
| T0 | | Temperature at which W0 is stress-free (start of the cycle) | 22.777 °C |
| θ(T) | fitted `spec_theta(T)` | Differential thermal strain between the two alloys, relative to 25 °C. Fitted to the supplier specific curvature: 27.0×10⁻⁶ /°C (10–93 °C) and 26.3×10⁻⁶ /°C (38–149 °C); extrapolated linearly above 149 °C | [EMS Designer's Guide](https://www.emsclad.com/wp-content/uploads/sites/12/2023/02/Bimetal-Desingers-Guide.pdf) |
| F | F = t Δκ/ΔT | Specific curvature (flexivity), from the material datasheet | 27.0×10⁻⁶ /°C (10–93 °C) |
| κ_T | κ_T = 1.5 (θ(T) − θ(T0))/t ≈ F (T − T0)/t | Free thermal curvature of a flat two-layer strip with equal layer thickness and modulus | [Timoshenko 1925](https://doi.org/10.1364/josa.11.000233) |
| Θ (Theta) | Θ = κ_T a²/t = 1.5 (θ(T) − θ(T0)) a²/t² | Dimensionless thermal load: the free thermal curvature in units of t/a². Θ = 0 at T0. Temperature enters the equations only through Θ, in the edge-moment condition | Scaling checked against CalculiX runs at two thicknesses and diameters |
| c | c = F (a/t)² | Linear approximation Θ ≈ c (T − T0); used by `thermal_gain()` in the notebook | 27×10⁻⁶ × (6.35/0.2286)² ≈ 0.0208 per °C |

The exact relation uses the fitted θ(T) (`theta_to_celsius()` in `networks.py` inverts it). The linear form with a constant F
drifts from it as the temperature rises, because the fitted flexivity falls with temperature.

## Stress function

| Symbol | Formula | Meaning | Reference |
|---|---|---|---|
| φ (phi) | N_r = φ′/r, N_θ = φ″  (′ = d/dr) | Airy stress function, dimensional (N·mm). One function whose derivatives give both in-plane membrane forces per unit length, so in-plane equilibrium is satisfied automatically | [Airy stress function](https://www.fracturemechanics.org/airy.html) |
| Φ (Phi) | Φ = φ/(Et³);  N_r a²/(Et³) = Φ′/ρ,  N_θ a²/(Et³) = Φ″ | Dimensionless Airy stress function. A free edge (zero radial force) becomes Φ′(1) = 0 | Scaled stress components as in the Airy reference |

## Axisymmetric operators

| Operator | Formula | Meaning | Reference |
|---|---|---|---|
| lap(f), ∇²f | f″ + f′/ρ = (1/ρ)(ρf′)′ | Axisymmetric Laplacian (the angular derivatives of the polar form are dropped) | [Polar form](https://www.fracturemechanics.org/airy.html); [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941) |
| lap2(f), ∇⁴f | ∇²(∇²f) = f⁗ + 2f‴/ρ − f″/ρ² + f′/ρ³ | Axisymmetric biharmonic operator. It is the bending operator in equation 1 and the compatibility operator in equation 2 | [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941), Eq. 1 |
| \[f, g] | (1/ρ)(f′g′)′ = (f″g′ + f′g″)/ρ | Von Kármán bracket: how in-plane force on a curved surface becomes a transverse load. General form f_xx g_yy + f_yy g_xx − 2 f_xy g_xy | [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941); [Ciarlet & Gratie 2006](https://doi.org/10.1016/j.cam.2005.04.008); Marguerre (1938) |

## Equations

| Description | Equation |
|---|---|
| 1. Transverse force balance | 1/(12(1 − ν²)) · lap2(W − W0) = \[Φ, W] |
| 2. Compatibility | lap2(Φ) = −½ (\[W, W] − \[W0, W0]) |

What is solved for and what is supplied:

| Quantity | Role | Where its value comes from |
|---|---|---|
| W(ρ) | unknown | Solved for: the deflected shape at the current temperature |
| Φ(ρ) | unknown | Solved for: the membrane stress state that goes with that shape |
| W0(ρ) | given | The shape of the disk before heating. It is fixed by one number, the dome rise: μ = h/t, then W0 = μ(1 − ρ²). Example: h = 0.50 mm gives μ = 2.19 |
| Θ | given | The temperature, converted to the dimensionless load: Θ = 1.5 (θ(T) − θ(T0)) a²/t². It appears only in the edge-moment condition below |
| ν | given | Material constant, 0.3 |

So one solve answers: "for a disk of rise μ at temperature Θ, what are W and Φ?" When tracing through a snap the roles of Θ and
the apex height swap: W(0) is prescribed and Θ becomes an unknown (see `learn_theta` below).

## Boundary conditions

| Where | Condition | Meaning |
|---|---|---|
| Axis, ρ = 0 | W′ = 0, Φ′ = 0 | Symmetry: no kink at the apex |
| Edge, ρ = 1 | Φ′ = 0 | Free edge: no radial membrane force |
| Edge, ρ = 1 | (W − W0)″ + ν (W − W0)′/ρ = (1 + ν) Θ | Free edge: zero bending moment. The moment is proportional to the change of curvature minus the free thermal curvature, so this is where Θ enters |
| Edge, ρ = 1 | d/dρ lap(W − W0) = 0 | Free edge: zero effective shear. The N_r W′ term vanishes because Φ′(1) = 0 |

Sign: with W0 = μ(1 − ρ²) (apex up) a positive Θ flattens the dome. For a flat disk (W0 = 0) the solution at small Θ is
W = Θ(ρ² − 1)/2, so W(0) = −Θ/2. If W is measured the other way, flip `THETA_SIGN` in `MFvK_loss.py`.

## The network (`ShellPINN`)

| | Quantity | Notes |
|---|---|---|
| Input | ρ | The only network input. The network is fed ρ², so W − W0 and Φ are even in ρ and the axis conditions hold exactly |
| Outputs | W(ρ), Φ(ρ) | W = W0 + `w_scale` × (network output), Φ = `phi_scale` × (network output). The last layer starts at zero, so the untrained model is the stress-free state W = W0, Φ = 0, the exact solution at Θ = 0 |
| Gauge | W(1) = W0(1), Φ(1) = 0 | The equations contain only derivatives, so the network's edge value is subtracted to fix the constants. W(0) is then the current dome rise in units of t |
| Parameters | μ, ν, Θ | Not network inputs: μ sets W0, ν and Θ enter through the loss. One trained network is one equilibrium state for one (μ, Θ) |
| Optional | Θ trainable | With `learn_theta=True` Θ is a trainable scalar. Together with `w_center` it prescribes W(0) and solves for Θ, which traces the curve through the folds (snap points) |

## The loss (`MFvK_loss`)

| Term | Definition | Weight |
|---|---|---|
| pde1 | mean square of the residual of equation 1 over the collocation points | 1 |
| pde2 | mean square of the residual of equation 2 over the collocation points | 1 |
| edge | sum of squares of the three edge conditions at ρ = 1 | 100 |
| axis | sum of squares of W′(0) and Φ′(0) (zero by construction with `ShellPINN`) | 100 |
| center | (W(0) − `w_center`)², only when `w_center` is given | 100 |

Collocation points must stay away from ρ = 0 because the operators divide by ρ (the notebook starts at ρ = 0.001).
`theta_res` is a fixed calibration offset added to Θ in the edge-moment condition (Θ_total = Θ + `theta_res`). It stands for
the part of the forming residual stress that acts like a uniform built-in curvature, and is fitted to measured snap temperatures, not trained.

## Reference solver for the PINN equations (`marguerre_solver.py`)

An ordinary boundary-value solver for the same dimensionless equations, so that they can be checked against CalculiX before any
network is trained. Inputs are only μ = h/t, ν = 0.3 and Θ = 1.5 (θ(T) − θ(T0)) a²/t², with θ(T) taken from the same expansion
table as the CalculiX models. Nothing is fitted to the CalculiX results. Θ is treated as the unknown and the apex height is
prescribed, so the whole equilibrium curve, including the unstable middle branch, and both folds (snap-through on heating,
snap-back on cooling) come out directly.

    python marguerre_solver.py --selftest                      # flat-plate limit, residuals of the original equations, fold check (2 s)
    python marguerre_solver.py --heights 0.40 0.45 0.50 0.55 0.60 0.65 --out marguerre_out
    python compare_marguerre_ccx.py "C:\path\to\dome_runs" --heights 0.45 0.50 0.55 0.60 --out compare_out    # folder with dome_hX.XXX.inp/.frd/_cycle.csv (the .frd files are ~220 MB each)

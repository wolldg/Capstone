# PINN loss for the axisymmetric shallow-shell (von Karman / Marguerre) snap-through problem.

## PINN varables and constants
| Variable | Formula | Meaning | Simulation Information |
|---       |---      |---      |---                     |
|r         |        | Radian distance | 0 mm to 6.35 mm|
|a         |    constant     | Radius | 6.35 mm|
|rho,  ρ   | ρ = r/a | A proportion of the radius, where rho = 0 the apex is.|
|t         |    constant     | The total thickness. | 0.2286 mm|
|h         |        | An interface apex height. | variable|
|w(r)      |        | An interface height at r. |
|mu, μ        | μ = h/t | Dome height proporion relative to thickness. Measured from the plane of the alloy interface at the rim, to the alloy interface at the apex.|
|W         | W = w(r)/t | Relative inteface height at a radian distance.|
|W0         | W0 ≈ μ(1 − ρ²) | Dimensionless | W − W0 is the change of shape the disk bends against|
|v         | constant | Poisson's ratio, assumed from literature | 0.3|
|E         | constant | Young's modulus (stress / strain) from material datasheet.| 172GPa|
|D         | D = Et³/(12(1−ν²)) | Bending stiffness | 0.189 N·m or 189 N·mm|

## Temperature Expressions
| Variable | Formula | Meaning | Simulation Information |
|---       |---      |---      |---                     |
| T        |             |Temperature     |
| T0       |             |Initial temperature | 22.777C|
| θ(T)     |             |Differential thermal strain between alloys relative to 25C|
| F        | F = tΔκ/ΔT  |Specific curvature (flexivity) from material datasheet.     | 27.0×10⁻⁶ /°C|
| k_T      | κ_T = FΔT/t |Free curvature of a flat strip | 1.5θ/t for equal layers|
| c     | F · (a/h)² |27e-6 × (6.35/0.2286)² ≈ 0.0208 per °C 1.5θ/t for equal layers| 

## PINN expressions and functions
| Object name, Symbol    | Formula | Meaning | Reference |
|---        |---      |---      |---        |
| phi, φ  | N_r = φ′/r, N_θ = φ″  (′ = d/dr) | Airy stress function, dimensional (N·mm). One function whose derivatives give both in-plane membrane forces per unit length, so 2-D equilibrium is satisfied automatically | [Airy stress function](https://www.fracturemechanics.org/airy.html) |
| Phi, Φ         | Φ = φ/(Et³);  N_r a²/(Et³) = Φ′/ρ,  N_θ a²/(Et³) = Φ″  (′ = d/dρ) | Dimensionless Airy stress function, the PINN output. Free edge (zero radial force) becomes Φ′(1) = 0 | Scaled stress components as in the Airy reference above |
| lap(), ∇²        | ∇²f = f″ + f′/ρ = (1/ρ)(ρf′)′ | Axisymmetric Laplacian (the θ-derivatives of the polar form are dropped). ′ = d/dρ | [Polar form](https://www.fracturemechanics.org/airy.html); [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941) |
| lap2(), ∇⁴        | ∇⁴f = ∇²(∇²f) = f″″ + 2f‴/ρ − f″/ρ² + f′/ρ³ | Axisymmetric biharmonic operator (Laplacian applied twice). It is the bending operator in equation 1 and the compatibility operator in equation 2. ′ = d/dρ | [Polar form](https://www.fracturemechanics.org/airy.html); [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941), Eq. 1 |
| \[f,g]    | \[f,g] = (1/ρ)(f′g′)′ = (f″g′ + f′g″)/ρ | Von Kármán bracket: describes how in-plane force on a curved surface becomes a transverse load. General form f_xx g_yy + f_yy g_xx − 2 f_xy g_xy | [Batista, arXiv:1811.08941](https://arxiv.org/pdf/1811.08941) (nonlinear terms written out); [Ciarlet & Gratie 2006](https://doi.org/10.1016/j.cam.2005.04.008); Marguerre (1938) |
| θ(T)      | fitted `spec_theta(T)`, reference 25 °C | Differential thermal strain between the two alloys, fitted to the supplier specific curvature (27.0×10⁻⁶ /°C, 10–93 °C) | [EMS Designer's Guide](https://www.emsclad.com/wp-content/uploads/sites/12/2023/02/Bimetal-Desingers-Guide.pdf) |
| κ_T       | κ_T = 1.5 θ(T)/t  (= F ΔT/t) | Free thermal curvature of a flat two-layer strip (equal thickness and E), with F the specific curvature | [Timoshenko 1925](https://doi.org/10.1364/josa.11.000233); EMS guide above |
| Θ (Theta) | Θ = κ_T a²/t = 1.5 θ(T) a²/t² | Dimensionless thermal load: the free thermal curvature in units of t/a². Temperature enters the equations only through Θ, in the free-edge moment condition | Scaling checked against CalculiX runs at two thicknesses and diameters |

# Used in MFvK loss function

## Equations
| Description | Equation |
|---       |---      |
| Transverse force balance| 1/(12(1-nu^2)) * lap2(W - W0) = \[Phi, W]|
| Compatability condition| lap2(Phi) = -1/2 * (\[W, W] - \[W0, W0])|

## Unknowns
| Object | Description |
|---       |---      |
| W(rho)| total deflection|
| Phi(rho)| Airy stress function|

## Given
| Object | Description |
|---       |---      |
| W0(rho)| stress-free dome shape (e.g. a shallow spherical cap)|
| theta| thermal loading parameter|
| nu| Poisson's ratio|


## Axisymmetric Operators
| Object | Formula | 
|---       |---      |
| lap(f)| f'' + f'/rho|
| lap2(f)| lap(lap(f))|
| \[a, b]| (a'' b' + a' b'') / rho|

## Boundary conditions
| Boundary | Parameters | Meaning |
|---       |---      |---      |
| Center, rho = 0| W' = 0, Phi' = 0| | 
| Edge,   rho = 1| Phi' = 0| no radial force| 
| Edge,   rho = 1 | (W-W0)'' + nu (W-W0)'/rho = (1+nu) Theta| edge moment (movement along the rim due to movement along the cap)|
| Edge,   rho = 1| d/drho lap(W - W0) = 0| effective shear, the N_r*W' term vanishes since Phi'(1)=0| 

## PINN inputs
| Variable | Formula | Meaning | Simulation Information |
|---       |---      |---      |---                     |
|rho,  ρ   | ρ = r/a | A proportion of the radius, where rho = 0 the apex is.|
|Θ (or T through Θ(T)) | Θ = κ_T a²/t = 1.5 θ(T) a²/t² | Dimensionless thermal load: the free thermal curvature in units of t/a². Temperature enters the equations only through Θ, in the free-edge moment condition | Scaling checked against CalculiX runs at two thicknesses and diameters |
|μ        | μ = h/t | Dome height proporion relative to thickness. Measured from the plane of the alloy interface at the rim, to the alloy interface at the apex.|

## PINN outputs
| Variable | Formula | Meaning | Simulation Information |
|---       |---      |---      |---                     |
|W(ρ)         | W(ρ) = w(r)/t(r/a) |  Relative inteface height at a radian distance for the current ρ value.|
|rho,  ρ   | ρ = r/a | A proportion of the radius, where rho = 0 the apex is.|
| Θ (or T through Θ(T)) | Θ = κ_T a²/t = 1.5 θ(T) a²/t² | Dimensionless thermal load: the free thermal curvature in units of t/a². Temperature enters the equations only through Θ, in the free-edge moment condition | Scaling checked against CalculiX runs at two thicknesses and diameters |
| Φ(ρ)         | Φ = φ/(Et³);  N_r a²/(Et³) = Φ′/ρ,  N_θ a²/(Et³) = Φ″  (′ = d/dρ) | Dimensionless Airy stress function, the PINN output. Free edge (zero radial force) becomes Φ′(1) = 0 | Scaled stress components as in the Airy reference above |

## Reference solver for the PINN equations (`marguerre_solver.py`)

An ordinary boundary-value solver for the dimensionless axisymmetric shallow-shell (Marguerre / Foppl-von Karman) equations, so that the equations can be checked
against CalculiX before any network is trained. Inputs are only mu = h/t, nu = 0.3 and the thermal load Theta = 1.5 (theta(T) - theta(T0)) a^2/t^2, with theta(T)
taken from the same expansion table as the CalculiX models. Nothing is fitted to the CalculiX results. Theta is treated as the unknown and the apex height is
prescribed, so the whole equilibrium curve, including the unstable middle branch, and both folds (snap-through on heating, snap-back on cooling) come out directly.

    python marguerre_solver.py --selftest                      # flat-plate limit, residuals of the original equations, fold check (2 s)
    python marguerre_solver.py --heights 0.40 0.45 0.50 0.55 0.60 0.65 --out marguerre_out
    python compare_marguerre_ccx.py "C:\path\to\dome_runs" --heights 0.45 0.50 0.55 0.60 --out compare_out    # folder with dome_hX.XXX.inp/.frd/_cycle.csv (the .frd files are ~220 MB each)
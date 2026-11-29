# Bimetal disk: stress-free dome snap model (CalculiX)

One FE simulation: an axisymmetric CalculiX model (CAX8R, second order) of a 12.7 mm Truflex B1 (ASTM TM1) disk, two bonded
0.1143 mm layers, built as a **stress-free spherical dome** and put through a free-disk temperature cycle. `stress_free_dome.py`

The dome is entered at the height the disk has **after forming and spring-back**.

Units mm, N, MPa, tonne, deg C. Solver axes: X = radius, Y = disk axis.

## What `--heights` means

`--heights` is the dome height of the released, free disk at room temperature: apex-to-rim height of the convex (bottom) face,
i.e. what a height gauge reads on the part after it comes off the tooling.

The spherical cap is defined by its mid-surface (the bonded interface), so the script converts:
bottom-face height = h + 2 t h^2 / (a^2 + h^2), with h the mid-surface rise, t = 0.1143 mm and a = 6.35 mm. The difference is small
(0.5000 mm after spring-back is a mid-surface rise of 0.4986 mm). Both are printed and written to the input header and `dome_summary.csv`.

The model takes the height only. The disk is assumed to be a spherical cap with no residual forming stress, which a pressed disk is not exactly (see Limits).

## Run

** Install [PrePoMax v3](https://prepomax.fs.um.si/downloads/) ** This is where "C:\path\to\ccx_dynamic.exe" comes from.

** Install [Gmsh](https://gmsh.info/) ** making the cad package and exporting visualizations.

    python stress_free_dome.py --heights 0.45 0.50 0.55 0.60 --run --ccx "C:\path\to\ccx_dynamic.exe" --outdir sf
    python plot_results.py results "sf/dome_h*_cycle.csv"
    python make_cad_package.py cad --heights 0.45 0.50 0.55 0.60

| Option (`stress_free_dome.py`) | Meaning |
|---|---|
| `--heights` | dome height(s) after forming spring-back, mm; one model per value |
| `--cycle` | temperature history as `time:T` pairs (default `0:22.777,1:370,2:-70,3:22.777`) |
| `--concave high\|low` | alloy on the concave side: `high` (default, snaps on heating) or `low` (flattens on cooling; needs a cycle that goes colder than -70 C, where the expansion table is held constant) |
| `--sy`, `--H` | add plasticity with this yield stress and hardening modulus, MPa (assumed values); default elastic |
| `--alpha-const` | constant alphas 2.3e-5 / 5.184e-6 instead of the supplier-fitted table |
| `--dtmax`, `--ne-r`, `--nz` | time increment and mesh |
| `--tag` | suffix for file names |
| `--run`, `--ccx`, `--outdir` | run CalculiX, executable, output folder |

Outputs per case: `dome_h<height>.inp`, and with `--run` `dome_h<height>_cycle.csv` (cycle time, temperature, dome rise) plus `dome_summary.csv`.

Heights used (mm):
0.2052 0.2165 0.228 0.2395 0.2511 0.2629 0.2748 0.2867 0.2987 0.3107 0.3227 0.3348 0.3468 0.3589 0.371 0.3831 0.3951 0.4072 0.4193 0.4314 0.4435 0.4557 0.4678 0.48 0.4922 0.5044 0.5167 0.5287 0.5412 0.5538 0.5667 0.5795 0.5925 0.6054 0.6184 0.6313 0.6442 0.6571 0.6698 0.6826 0.6954 0.7079 0.7204 0.7331 0.7457 0.7583 0.7708 0.7833 0.7956 0.8081 0.8201 0.8323 0.8446 0.857 0.8693 0.8816 0.8941 0.9062 0.9183 0.9303 0.9423 0.9542 0.9661 0.9776 0.9894 1.0012 1.013 1.0248 1.0365 1.0481 1.0602 1.0718 1.0834 1.0949 1.1064 1.1179 1.1294

* Dome rise = apex minus rim of the bottom face.
  * negative '--heights` value is simply a concave dome.
* Snap detection: a change of the dome rise larger than 0.03 mm between saved increments
  * larger than 6 times the median change
  * steeper than 0.1 mm/K.

## Results from the earlier runs

These were run before the change of `--heights`, when the argument was the mid-surface rise. The first column gives the equivalent
after-spring-back height to enter now. They have not been re-run with the simplified script; the generated input for 0.5014 was compared with the
old 0.50 input and matches to rounding in the 8th decimal of the node coordinates.

| `--heights` now (after spring-back) | Mid-surface rise | Snap-through, heating | Snap-back, cooling | Hysteresis |
|---|---|---|---|---|
| 0.4009 mm | 0.40 mm | none (continuous flip, flat at 195 C) | none | - |
| 0.4511 mm | 0.45 mm | 218.9 C | 215.7 C | 3.2 K |
| 0.5014 mm | 0.50 mm | 253.3 C | 225.5 C | 27.8 K |
| 0.5517 mm | 0.55 mm | 295.6 C | 227.4 C | 68.2 K |
| 0.6020 mm | 0.60 mm | 344.7 C | 222.4 C | 122.3 K |
| 0.6524 mm | 0.65 mm | none by 370 C | none | - |

Elastic, supplier-fitted properties, cycle 22.8 -> 370 -> -70 -> 22.8 C. The snaps lie inside the supplier's useful deflection range
(-70 to 370 C) and outside its maximum-sensitivity range (-20 to 150 C). After a jump the dome rings (HHT damping); that is inertia, not a second snap.

Sensitivity of the 0.50 mm mid-surface dome (same caveat):

| Change | Snap-through / snap-back (C) |
|---|---|
| Baseline (dt max 0.005, 100 radial elements, elastic) | 253.3 / 225.5 |
| Time step halved; mesh 150 radial x 4 per layer | 253.3 / 225.5 |
| Constant alphas (`--alpha-const`) | 246.7 / 221.3 |
| Plastic, yield 600 MPa, hardening 3000 MPa (assumed) | 251.8 / 218.0 |
| Plastic, yield 300 MPa, hardening 3000 MPa (assumed) | 266.3 / none |

## Material data

| Property | Supplier (EMS Designer's Guide, Truflex B1) | Model |
|---|---|---|
| Composite modulus | 172 GPa | E = 172,369 MPa in both layers |
| Specific curvature 10-93 C / 38-149 C | 27.0e-6 / 26.3e-6 per C | alpha_hi(T) table fitted to both; alpha_lo = 5.184e-6 |
| Density | 8.17 g/cm3 | 8.17e-9 t/mm3 |
| Poisson's ratio, yield, hardening | not published | nu = 0.30; yield and hardening assumed, used only with `--sy` |

Above 149 C the differential-expansion slope is held constant (an extrapolation).

## Files

| File | Purpose |
|---|---|
| `stress_free_dome.py` | the model: parameters, input generator, CalculiX runner, snap detector. Self-contained |
| `plot_results.py` | dome rise against temperature for all cycle CSVs, and `thermal_cycle_summary.csv` |
| `export_cad.py`, `make_cad_package.py` | STEP files of the domes, a section preview and a volume check table (needs `pip install gmsh`) |


## Limits

- **Shape and stress are idealised.** Only the after-spring-back height comes from the formed part. The earlier forming runs gave disks closer to a cone than a sphere, with residual stress, and those did not snap; this model does not carry that over.
- **Elastic by default.** At the snap the bending strain is about 0.3 % (roughly 500 MPa). The supplier publishes no yield stress, and an assumed 300 MPa yield removes the snap-back.
- **Axisymmetric.** Real snap-through is usually non-axisymmetric and could occur earlier.
- Snap temperatures above 149 C rest on the extrapolated expansion table. Poisson's ratio 0.30 and equal layer moduli are assumptions.

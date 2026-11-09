#!/usr/bin/env python3
"""
Stress-free spherical-cap B1 bimetal disk: axisymmetric CalculiX model (CAX8R) and free-disk temperature cycle.

This is the only FE simulation of the package.  There is no forming simulation: the dome is built directly in the
geometry, stress-free, at the height the disk has AFTER forming and spring-back.

--heights is that after-spring-back dome height in mm: apex-to-rim height of the convex (bottom) face of the free disk
at room temperature, i.e. what a height gauge reads on the released part.  It is NOT the punch stroke or the depth
under load.  The script converts it to the mid-surface rise that defines the spherical cap (about 0.001 to 0.002 mm
smaller, see mid_rise_from_released) and prints both.

Geometry: two bonded concentric spherical layers of 0.1143 mm, planform radius 6.35 mm.  The cap is a CUP in the solver
axes (apex below the rim, concave side up).  By default the concave (top) layer is the HIGH-expansion Alloy B, so
heating flattens the cup and drives it through to the other side.  --concave low swaps the alloys: the cup deepens on
heating and flattens on cooling, so look for its snap on the cooling leg (and pass a --cycle that goes colder).

Dome rise reported = (apex - rim) of the bottom face; negative = cup.  It starts at minus the --heights value.

Units: mm, N, MPa, tonne, deg C.  Axisymmetric: X = radius, Y = disk axis.

    python stress_free_dome.py --heights 0.45 0.50 0.55 0.60 --run --ccx ccx --outdir sf
    python stress_free_dome.py --heights 0.5 --concave low --cycle "0:22.777,1:-150,2:370,3:22.777" --run --outdir sf_low
"""
import argparse, csv, math, os, re, subprocess
from dataclasses import dataclass, field
import numpy as np


@dataclass
class P:
    """Parameter set of the stress-free dome model.  Units mm, N, MPa, tonne, deg C.

    Attributes:
        diameter: planform diameter of the disk, mm (12.7 = 0.5 in).
        t_bot, t_top: thickness of the bottom (convex) and top (concave) layer, mm.
        E, nu: Young's modulus (EMS B1: 172 GPa) and Poisson's ratio (assumed) of both alloys.
        alpha_mode: "spec" = high-expansion alpha(T) fitted to the EMS B1 specific curvature (see spec_theta);
            "const" = constant alpha_hi / alpha_lo.
        alpha_hi: constant expansion coefficient of the high-expansion alloy, 1/C (only for alpha_mode "const").
        alpha_lo: constant expansion coefficient of the low-expansion alloy, 1/C (both modes).
        sy, H: yield stress and linear hardening modulus, MPa.  ASSUMED, and only used when plasticity is requested.
        rho: density, tonne/mm^3 (EMS B1: 8.17 g/cm^3).
        T0: stress-free / initial temperature, C (22.777 C = 73 F).
        ne_r, nz: 8-node elements along the radius / through the thickness of EACH layer.
        k_spring: very weak grounded axial spring on the apex, N/mm (only stops rigid-body drift).
        cycle: list of (time_s, temperature_C) points of the temperature history, starting at time 0 with T0.
        dt0, dtmax: initial and maximum time increment of the dynamic step, s.
        alpha_hht: HHT numerical-damping parameter of CalculiX *DYNAMIC (-0.3 = strong damping).
    """
    diameter: float = 12.7
    t_bot: float = 0.1143
    t_top: float = 0.1143
    E: float = 172369.0
    nu: float = 0.30
    alpha_mode: str = "spec"
    alpha_hi: float = 2.3e-5
    alpha_lo: float = 5.184e-6
    sy: float = 300.0
    H: float = 3000.0
    rho: float = 8.17e-9
    T0: float = 22.777
    ne_r: int = 100
    nz: int = 3
    k_spring: float = 1.0e-3
    cycle: list = field(default_factory=list)
    dt0: float = 0.005
    dtmax: float = 0.005
    alpha_hht: float = -0.3


# ---------------------------------------------------------------------------------------------------
# geometry: height after spring-back -> spherical cap
# ---------------------------------------------------------------------------------------------------
def mid_rise_from_released(height, p: P):
    """Mid-surface rise of the spherical cap whose bottom face has the given apex-to-rim height.

    The height after spring-back is measured on the convex (bottom) face.  That face lies on the sphere of radius
    R + t_bot and the rim edge is radial, so its apex-to-rim height is  h + 2 t_bot h^2 / (a^2 + h^2)  for a
    mid-surface rise h and planform radius a.  This inverts that relation (fixed-point iteration; the correction is
    about 0.3 % of h, so it converges in a few steps).

    Args:
        height: dome height after spring-back, mm (bottom face, apex to rim).
        p: parameter set (uses diameter and t_bot).

    Returns:
        Mid-surface rise h, mm.
    """
    a = p.diameter / 2.0
    h = height
    for _ in range(30):
        h = height - 2.0 * p.t_bot * h * h / (a * a + h * h)
    return h


def cap_geometry(p: P, h_mid):
    """Sphere radius and half angle of a spherical cap of planform radius a = diameter/2 and mid-surface rise h_mid.

    Returns:
        (R, phi_max): R = (a^2 + h^2) / (2h) in mm, phi_max = asin(a / R) in radians.
    """
    a = p.diameter / 2.0
    R = (a * a + h_mid * h_mid) / (2.0 * h_mid)
    return R, math.asin(a / R)


# ---------------------------------------------------------------------------------------------------
# material: supplier-fitted expansion
# ---------------------------------------------------------------------------------------------------
# differential thermal strain theta(T) = a (T-25) + b (T-25)^2 up to 149 C, then constant slope (extrapolation).
SPEC_A, SPEC_B, SPEC_TREF, SPEC_TMAX = 1.82980608e-05, -5.07059166e-09, 25.0, 149.0
SPEC_TEMPS = (-70, -20, 0, 10, 25, 38, 60, 93, 120, 149, 175, 200, 250, 300, 350, 370)


def spec_theta(T):
    """Differential thermal strain between the two alloys relative to 25 C.

    Fitted so that a flat free bonded disk reproduces the EMS B1 specific curvature (27.0e-6 /C for 10-93 C and
    26.3e-6 /C for 38-149 C).  Quadratic in (T - 25) up to 149 C; above that the slope at 149 C is continued
    linearly (an extrapolation beyond the supplier data).
    """
    d = T - SPEC_TREF
    if T <= SPEC_TMAX:
        return SPEC_A * d + SPEC_B * d * d
    d1 = SPEC_TMAX - SPEC_TREF
    return SPEC_A * d1 + SPEC_B * d1 * d1 + (SPEC_A + 2 * SPEC_B * d1) * (T - SPEC_TMAX)


def expansion_lines(p: P, high_layer):
    """CalculiX *EXPANSION card (list of lines) of one layer.

    "const" mode: a constant coefficient.  "spec" mode: the low alloy keeps alpha_lo, the high alloy gets the table
    alpha_hi(T) = alpha_lo + theta(T)/(T - 25) at SPEC_TEMPS; both use ZERO=25 (secant values relative to 25 C).
    Outside the table CalculiX holds the end values.
    """
    if p.alpha_mode == "const":
        return ["*EXPANSION", f"{p.alpha_hi if high_layer else p.alpha_lo}"]
    if not high_layer:
        return ["*EXPANSION, ZERO=25.", f"{p.alpha_lo}"]
    rows = []
    for T in SPEC_TEMPS:
        al = p.alpha_lo + (SPEC_A if T == SPEC_TREF else spec_theta(T) / (T - SPEC_TREF))
        rows.append(f"{al:.6e},{T}")
    return ["*EXPANSION, ZERO=25."] + rows


def amplitude_lines(name, pts):
    """CalculiX *AMPLITUDE card from (time, value) points, 4 pairs per data line.

    CalculiX reads at most 8 numbers from one data line and silently ignores the rest (the last value read is then
    held), so longer histories must be split over several lines.
    """
    return ["*AMPLITUDE, NAME=%s" % name] + [",".join("%s,%s" % (t, v) for t, v in pts[i:i + 4]) for i in range(0, len(pts), 4)]


def parse_cycle(txt):
    """Convert "0:22.777,1:370,2:-70,3:22.777" (time s : temperature C) into a list of (time, temperature) tuples."""
    return [tuple(float(x) for x in seg.split(":")) for seg in txt.split(",")]


# ---------------------------------------------------------------------------------------------------
# input file
# ---------------------------------------------------------------------------------------------------
def build_dome(p: P, height, name, elastic=True, concave="high"):
    """Write the CalculiX input of a stress-free spherical-cap disk followed by a free-disk temperature cycle.

    The cap is a cup (apex below the rim).  Element set TOP is the concave layer, BOT the convex layer.  With
    concave="high" TOP is the high-expansion Alloy B and BOT the low-expansion Alloy 10 (heating flattens the cup);
    concave="low" swaps the alloys (identical geometry; cooling flattens it).  The rim edge is a radial line of the
    sphere.  Only a very weak grounded spring holds the apex.  Output node sets: APEX (bottom-face centre) and RIMB
    (bottom-face rim).

    Args:
        p: parameter set.
        height: dome height AFTER forming spring-back, mm (bottom face, apex to rim).
        name: base name; name + ".inp" is written in the current directory.
        elastic: True = elastic only; False = add the assumed plasticity (p.sy, p.H).
        concave: alloy of the concave layer, "high" or "low".

    Returns:
        dict with h_mid (mid-surface rise, mm), R (mid-surface sphere radius, mm) and h_bottom_face (apex-to-rim
        height of the bottom face as built, mm; equals `height`).
    """
    if concave not in ("high", "low"):
        raise ValueError('concave must be "high" or "low", got %r' % (concave,))
    if height <= 0:
        raise ValueError("the dome height must be positive, got %r" % (height,))
    a = p.diameter / 2.0
    h = mid_rise_from_released(height, p)
    R, phi_max = cap_geometry(p, h)
    t_b, t_t = p.t_bot, p.t_top
    ni, nk = 2 * p.ne_r + 1, 4 * p.nz + 1                # nodes along / through the cap
    phis = np.linspace(0.0, phi_max, ni)                  # polar angles of the radial node columns
    zz = np.concatenate([np.linspace(-t_b, 0.0, 2 * p.nz + 1), np.linspace(0.0, t_t, 2 * p.nz + 1)[1:]])  # offset from mid-surface
    yc = R                                                # sphere centre above the mid-surface apex (y = 0): cup
    bid = lambda i, k: i * nk + k + 1
    nodes = {}
    for i in range(ni):
        for k in range(nk):
            rho = R - zz[k]                               # top (z > 0) is nearer the centre
            x = rho * math.sin(phis[i]); y = yc - rho * math.cos(phis[i])
            nodes[bid(i, k)] = (0.0 if i == 0 else x, y)
    elems = {"BOT": [], "TOP": []}
    eid = 1
    for i in range(0, ni - 1, 2):
        for k in range(0, nk - 1, 2):
            n = [bid(i, k), bid(i + 2, k), bid(i + 2, k + 2), bid(i, k + 2),
                 bid(i + 1, k), bid(i + 2, k + 1), bid(i + 1, k + 2), bid(i, k + 1)]
            elems["BOT" if k < 2 * p.nz else "TOP"].append((eid, n)); eid += 1
    top_is_high = (concave == "high")
    layers_txt = ("HIGH-expansion Alloy B, BOTTOM = low-expansion Alloy 10." if top_is_high
                  else "LOW-expansion Alloy 10, BOTTOM = high-expansion Alloy B.")
    L = ["** B1 bimetal disk, STRESS-FREE spherical cup, axisymmetric CAX8R.  Units: mm N MPa tonne C.  X=radius, Y=axis.",
         f"** dome height after forming spring-back (bottom face, apex to rim) = {height} mm; mid-surface rise h = {h:.5f} mm, "
         f"sphere radius R = {R:.4f} mm, planform radius {a} mm.",
         f"** cup (apex below rim), TOP (concave) layer = {layers_txt}",
         f"** Properties: E {p.E} MPa, nu {p.nu}, "
         + ("high-expansion alpha(T) fitted to EMS B1 specific curvature 27.0e-6 (10-93 C) and 26.3e-6 (38-149 C); "
            if p.alpha_mode == "spec" else f"constant alpha_hi {p.alpha_hi}; ")
         + f"alpha_lo {p.alpha_lo}.  " + ("Elastic only." if elastic else f"Plastic: sy={p.sy} MPa, H={p.H} MPa (ASSUMED)."),
         f"** Free disk: only a very weak grounded spring ({p.k_spring} N/mm) on the apex.  Results: node sets APEX, RIMB.",
         "*NODE"]
    L += [f"{i},{x:.8f},{y:.8f}" for i, (x, y) in nodes.items()]
    L += ["*ELEMENT, TYPE=SPRING1, ELSET=SPR", f"30000,{bid(0, 0)}"]
    for nm in ("BOT", "TOP"):
        L.append(f"*ELEMENT, TYPE=CAX8R, ELSET={nm}")
        L += [f"{e}," + ",".join(map(str, n)) for e, n in elems[nm]]
    L += ["*NSET, NSET=BLANK, GENERATE", f"1,{len(nodes)},1",
          "*NSET, NSET=BAXIS", *[",".join(str(bid(0, k)) for k in range(j, min(j + 8, nk))) for j in range(0, nk, 8)],
          f"*NSET, NSET=APEX\n{bid(0, 0)}", f"*NSET, NSET=RIMB\n{bid(ni - 1, 0)}"]
    plastic = [] if elastic else ["*PLASTIC", f"{p.sy},0.", f"{p.sy + p.H * 0.5},0.5"]
    L += ["*MATERIAL, NAME=MBOT", "*ELASTIC", f"{p.E},{p.nu}", *plastic, *expansion_lines(p, not top_is_high), "*DENSITY", f"{p.rho}",
          "*MATERIAL, NAME=MTOP", "*ELASTIC", f"{p.E},{p.nu}", *plastic, *expansion_lines(p, top_is_high), "*DENSITY", f"{p.rho}",
          "*SPRING, ELSET=SPR", "2", f"{p.k_spring}",
          "*SOLID SECTION, ELSET=BOT, MATERIAL=MBOT", "*SOLID SECTION, ELSET=TOP, MATERIAL=MTOP",
          "*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"BLANK,{p.T0}",
          "*BOUNDARY", "BAXIS,1,1"]
    L += amplitude_lines("CYC", list(p.cycle))
    L += ["*STEP, NLGEOM, INC=200000", f"*DYNAMIC, ALPHA={p.alpha_hht}", f"{p.dt0},{p.cycle[-1][0]},1e-10,{p.dtmax}",
          "*TEMPERATURE, AMPLITUDE=CYC", "BLANK,1.",
          "*NODE PRINT, NSET=APEX", "U", "*NODE PRINT, NSET=RIMB", "U", "*NODE FILE", "U", "*EL FILE", "S",
          "*END STEP"]
    with open(name + ".inp", "w") as f:
        f.write("\n".join(L) + "\n")
    return dict(h_mid=h, R=R, h_bottom_face=(R + t_b) * (1 - math.cos(phi_max)))


# ---------------------------------------------------------------------------------------------------
# running and reading results
# ---------------------------------------------------------------------------------------------------
def run(name, ccx="ccx", timeout=3600):
    """Run CalculiX on name.inp; "Job finished" in the returned stdout means success."""
    return subprocess.run([ccx, "-i", name], capture_output=True, text=True, timeout=timeout)


def series(name, setname):
    """Displacement history of a single-node set (APEX or RIMB) from name.dat.

    Returns:
        numpy array, one row per printed increment: [analysis time (s), U1 (mm), U2 (mm)].
    """
    txt = open(name + ".dat").read()
    out = []
    for blk in re.split(r"displacements \(vx,vy,vz\) for set %s and time" % setname, txt)[1:]:
        ls = [l for l in blk.strip().splitlines() if l.strip()]
        out.append((float(ls[0].split()[0]), float(ls[1].split()[1]), float(ls[1].split()[2])))
    return np.array(out)


def cycle_curve(name, p: P):
    """Change of the dome rise versus temperature during the cycle.

    Returns:
        (t, T, d): cycle time (s), temperature interpolated from p.cycle (C) and U2(APEX) - U2(RIMB) (mm), which is
        the CHANGE of the rise from the initial cup (subtract the initial bottom-face height for the absolute rise).
    """
    a = series(name, "APEX"); r = series(name, "RIMB")
    n = min(len(a), len(r))
    t = a[:n, 0]
    return t, np.interp(t, [c[0] for c in p.cycle], [c[1] for c in p.cycle]), a[:n, 2] - r[:n, 2]


def cycle_events(tc, T, dome, min_jump=0.03, factor=6.0, min_slope=0.1):
    """Find snap-through / snap-back events in a dome-rise-versus-temperature history.

    A snap is an abrupt change of the rise between two saved increments: larger than min_jump mm, larger than
    `factor` times the median increment change, AND steeper than min_slope mm/K (a steep but continuous flip is of
    order 0.01 mm/K, a real snap of order 10 mm/K because the solver cuts the time increment).  Consecutive jumping
    increments are merged into one event.

    Returns:
        List of dicts with T (temperature at the start of the jump, C), leg ("heating", "cooling" or "hold"), before
        (rise before the jump, mm), after (rise three saved increments after the jump, mm) and time (s).
    """
    dd = np.diff(dome)
    slope = np.abs(dd) / np.maximum(np.abs(np.diff(T)), 1e-9)
    thr = max(min_jump, factor * float(np.median(np.abs(dd))))
    idx = np.where((np.abs(dd) > thr) & (slope > min_slope))[0]
    ev, k = [], 0
    while k < len(idx):
        g = [idx[k]]
        while k + 1 < len(idx) and idx[k + 1] - g[-1] <= 3:
            k += 1; g.append(idx[k])
        a, b = g[0], g[-1] + 1
        dT = T[min(b, len(T) - 1)] - T[a]
        ev.append(dict(T=float(T[a]), leg="heating" if dT > 0 else ("cooling" if dT < 0 else "hold"),
                       before=float(dome[a]), after=float(dome[min(b + 3, len(dome) - 1)]), time=float(tc[a])))
        k += 1
    return ev


# ---------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------
def case_name(height, sy=None, concave="high", tag=""):
    """Base file name of a case, e.g. dome_h0.500, dome_h0.500_sy300, dome_h0.500_concavelow."""
    return "dome_h%.3f%s%s%s" % (height, "" if sy is None else "_sy%g" % sy, "" if concave == "high" else "_concavelow", tag)


def main(argv=None):
    """Write (and with --run, run) one stress-free dome model per --heights value.

    Files per case: dome_h<height>.inp and, with --run, dome_h<height>_cycle.csv (cycle time, temperature, dome rise;
    negative = cup).  With --run it also prints the snap events and writes dome_summary.csv.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heights", type=float, nargs="+", required=True,
                    help="dome height(s) AFTER forming spring-back, mm: apex-to-rim height of the convex (bottom) face of the "
                         "free disk at room temperature.  One model per value")
    ap.add_argument("--cycle", default="0:22.777,1:370,2:-70,3:22.777",
                    help='temperature history as time(s):temperature(C) pairs (default "%(default)s": heat to 370 C, cool to '
                         '-70 C, return to 22.777 C)')
    ap.add_argument("--concave", choices=["high", "low"], default="high",
                    help="alloy on the concave side: high = high-expansion Alloy B (default; snaps on HEATING) or low = "
                         "low-expansion Alloy 10 (flattens on COOLING; pass a --cycle that goes colder than -70 C, where the "
                         "expansion table is held constant, an extrapolation)")
    ap.add_argument("--sy", type=float, default=None, help="add plasticity with this yield stress, MPa (assumed); default elastic")
    ap.add_argument("--H", type=float, default=P.H, help="hardening modulus used with --sy, MPa (default %(default)g, assumed)")
    ap.add_argument("--alpha-const", action="store_true", help="constant alphas 2.3e-5 / 5.184e-6 instead of the supplier-fitted table")
    ap.add_argument("--dtmax", type=float, default=P.dtmax, help="maximum (and initial) time increment, s (default %(default)g)")
    ap.add_argument("--ne-r", type=int, default=P.ne_r, help="radial elements (default %(default)d)")
    ap.add_argument("--nz", type=int, default=P.nz, help="elements per layer through the thickness (default %(default)d)")
    ap.add_argument("--tag", default="", help="suffix for the file names (sensitivity runs)")
    ap.add_argument("--run", action="store_true", help="run CalculiX after writing the input")
    ap.add_argument("--ccx", default="ccx", help="CalculiX executable (ccx_dynamic.exe in PrePoMax)")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args(argv)
    if min(a.heights) <= 0:
        ap.error("--heights must be positive")
    os.makedirs(a.outdir, exist_ok=True); os.chdir(a.outdir)
    p = P(alpha_mode="const" if a.alpha_const else "spec", cycle=parse_cycle(a.cycle), dtmax=a.dtmax, dt0=a.dtmax,
          sy=a.sy or P.sy, H=a.H, ne_r=a.ne_r, nz=a.nz)
    rows = []
    for height in a.heights:
        name = case_name(height, a.sy, a.concave, a.tag)
        info = build_dome(p, height, name, elastic=a.sy is None, concave=a.concave)
        print("wrote %s.inp (height after spring-back %.4f mm, mid-surface rise %.4f mm, R = %.3f mm)"
              % (name, height, info["h_mid"], info["R"]), flush=True)
        row = dict(case=name, height_after_springback_mm=height, h_mid_mm=round(info["h_mid"], 5), R_mm=round(info["R"], 3))
        if a.run:
            r = run(name, a.ccx)
            if "Job finished" not in r.stdout:
                print("  CalculiX did not finish, see %s.sta" % name, flush=True)
                row["error"] = "did not finish"; rows.append(row); continue
            tc, T, d = cycle_curve(name, p)
            d = d - info["h_bottom_face"]            # solver output is the change from the initial cup: make it the absolute rise
            np.savetxt(name + "_cycle.csv", np.column_stack([tc, T, d]), delimiter=",",
                       header="cycle_time_s,temperature_C,dome_rise_mm", comments="")
            ev = cycle_events(tc, T, d)
            for e in ev:
                print("  snap on %s at %.1f C: %+.3f -> %+.3f mm" % (e["leg"], e["T"], e["before"], e["after"]), flush=True)
            if not ev:
                print("  no snap event", flush=True)
            row["start_dome_mm"] = round(float(d[0]), 4)
            row["events"] = "; ".join("%s %.1fC" % (e["leg"], e["T"]) for e in ev)
        rows.append(row)
    if a.run:
        with open("dome_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, restval="", fieldnames=["case", "height_after_springback_mm", "h_mid_mm", "R_mm",
                                                           "start_dome_mm", "events", "error"])
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the CAD inspection package of the stress-free domes: STEP files + section preview + numeric check table.
   python make_cad_package.py OUTDIR --heights 0.45 0.50 0.55 0.60
--heights has the same meaning as in stress_free_dome.py: dome height AFTER forming spring-back (bottom face, apex to rim), mm."""
import argparse, csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stress_free_dome import P, mid_rise_from_released, cap_geometry
from export_cad import add_cup_layers, cup_section_lines, cup_volume, gmsh_session, finish, inspect_step


def main():
    """Write OUTDIR/stress_free_cup_h<height>.step (two solids each), preview_stress_free_cups.png and
    cad_check_table.csv (solid volumes against the spherical-shell formula)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--heights", type=float, nargs="+", required=True, help="dome height(s) after forming spring-back, mm")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    p = P()
    rows = []
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    cm = plt.get_cmap("plasma")
    for k, height in enumerate(a.heights):
        h = mid_rise_from_released(height, p)
        R, _ = cap_geometry(p, h)
        f = os.path.join(a.outdir, "stress_free_cup_h%.3f.step" % height)
        g = gmsh_session(); add_cup_layers(g.model.occ, p, h); finish(g, f)
        v = [s["vol"] for s in inspect_step(f)]
        rows.append(dict(file=os.path.basename(f), height_after_springback_mm=height, h_mid_mm="%.5f" % h, R_mm="%.3f" % R,
                         volumes_mm3=" / ".join("%.4f" % x for x in v),
                         expected_mm3=" / ".join("%.4f" % x for x in cup_volume(p, h))))
        L = cup_section_lines(p, h)
        c = cm(0.05 + 0.9 * k / max(1, len(a.heights) - 1))
        for key, lw in (("bottom", 1.4), ("interface", 0.6), ("top", 1.4)):
            ax.plot([q[0] for q in L[key]], [q[1] for q in L[key]], color=c, lw=lw, label="%.3f" % height if key == "bottom" else None)
    ax.set_xlabel("radius (mm)", fontsize=9); ax.set_ylabel("z (mm), vertical scale stretched", fontsize=9)
    ax.set_title("Stress-free spherical cups: bottom face, interface, top face", fontsize=10, loc="left")
    ax.legend(title="height after spring-back (mm)", fontsize=7, title_fontsize=7, ncol=2); ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "preview_stress_free_cups.png"), dpi=150)
    with open(os.path.join(a.outdir, "cad_check_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot + summary table of the thermal cycles of the stress-free domes.
   python plot_results.py OUTDIR "sf/dome_h*_cycle.csv" [more patterns ...]"""
import argparse, csv, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stress_free_dome import cycle_events

INK = "#222222"


def load(path):
    """Read a *_cycle.csv (columns cycle_time_s, temperature_C, dome_rise_mm).

    Returns:
        (t, T, h): cycle time (s), temperature (C) and dome rise (mm; negative = cup).
    """
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1], d[:, 2]


def legs(T):
    """Slices of a temperature history: heating (start to peak), cooling (peak to minimum), return (minimum to end)."""
    ipk, imin = int(np.argmax(T)), int(np.argmin(T))
    return slice(0, ipk + 1), slice(ipk, imin + 1), slice(imin, None)


def analyse(path):
    """Summarise one cycle CSV.

    Returns:
        dict with start (rise at the first saved point, mm), max_step and med_step (largest and median change of the
        rise between saved increments, mm), events (snap events) and flat_heating / flat_cooling (temperature, C, of
        the first zero crossing of the rise on that leg, interpolated between saved increments; empty list if none).
    """
    t, T, h = load(path)
    heat, cool, _ = legs(T)
    res = dict(start=float(h[0]), max_step=float(np.max(np.abs(np.diff(h)))), med_step=float(np.median(np.abs(np.diff(h)))),
               events=cycle_events(t, T, h))

    def cross(sl):
        """First temperature at which the rise changes sign within one leg (ringing after a snap re-crosses zero)."""
        tt, hh = T[sl], h[sl]
        for i in np.where(np.diff(np.sign(hh)) != 0)[0]:
            dh = float(hh[i + 1] - hh[i])
            return [float(tt[i]) if dh == 0.0 else float(tt[i] - hh[i] * (tt[i + 1] - tt[i]) / dh)]
        return []
    res["flat_heating"], res["flat_cooling"] = cross(heat), cross(cool)
    return res


def dome_label(f):
    """Legend label from the file name: the text between "dome_h" and "_cycle" (the height after spring-back in mm plus
    any variant suffix such as "_sy600" or "_concavelow"); None if the name has no "dome_h"."""
    m = re.search(r"dome_h(.+?)_cycle", os.path.basename(f))
    return m.group(1) if m else None


def label_key(lab):
    """Sort key of a label: its leading number, then the text."""
    m = re.match(r"[0-9]+\.?[0-9]*", lab)
    return (float(m.group(0)) if m else float("inf"), lab)


def main():
    """Write thermal_cycles.png and thermal_cycle_summary.csv into OUTDIR from the dome cycle CSVs matching the patterns."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("patterns", nargs="*", default=["dome_h*_cycle.csv"], help='glob pattern(s) (default "dome_h*_cycle.csv")')
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    hits = {f for pat in a.patterns for f in glob.glob(pat)}
    for f in sorted(f for f in hits if dome_label(f) is None):
        print("skipped %s: the name has no 'dome_h<value>' part" % f)
    files = sorted((f for f in hits if dome_label(f) is not None), key=lambda f: label_key(dome_label(f)))
    if not files:
        ap.error("no matching dome_h*_cycle.csv files found (check the patterns and the current folder)")
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    cm = plt.get_cmap("plasma")
    rows, Tall = [], []
    for k, f in enumerate(files):
        lab = dome_label(f)
        t, T, h = load(f); Tall += [T.min(), T.max()]
        c = cm(0.05 + 0.9 * k / max(1, len(files) - 1))
        heat, cool, ret = legs(T)
        ax.plot(T[heat], h[heat], color=c, lw=1.5, label=lab)
        ax.plot(T[cool], h[cool], color=c, lw=1.1, ls="--")
        ax.plot(T[ret], h[ret], color=c, lw=1.1, ls=":")
        r = analyse(f)
        for e in r["events"]:
            ax.plot([e["T"]], [e["before"]], marker="v" if e["leg"] == "heating" else "^", ms=6, color=c, mec=INK, mew=0.6, zorder=5)
        num, _, extra = lab.partition("_")
        rows.append(dict(case=("height %s mm %s" % (num, extra)).strip(), start_rise_mm=round(r["start"], 3),
                         flat_on_heating_C=", ".join("%.0f" % x for x in r["flat_heating"]) or "-",
                         flat_on_cooling_C=", ".join("%.0f" % x for x in r["flat_cooling"]) or "-",
                         max_step_over_median=round(r["max_step"] / r["med_step"], 1),
                         snap_events="; ".join("%s %.1f C" % (e["leg"], e["T"]) for e in r["events"]) or "none"))
    ax.axhline(0, color="#888", lw=0.7)
    ax.axvspan(-20, 150, color="#999", alpha=0.10, lw=0)
    ax.set_xlim(min(-75, min(Tall) - 5), max(375, max(Tall) + 5)); ax.grid(alpha=0.25, lw=0.4)
    ax.text(-18, ax.get_ylim()[1], "supplier maximum-sensitivity range", fontsize=7, va="top", color="#555")
    ax.set_xlabel("temperature (C)", fontsize=9)
    ax.set_ylabel("dome rise, apex - rim of bottom face (mm)   (negative = cup)", fontsize=8.5)
    ax.set_title("Stress-free spherical domes (supplier-fitted properties)", fontsize=10, loc="left"); ax.tick_params(labelsize=8)
    ax.legend(title="height after spring-back (mm)", fontsize=7, title_fontsize=7, ncol=2, loc="lower right")
    fig.text(0.01, 0.005, "solid = first leg up to the highest temperature, dashed = down to the lowest, dotted = return;  triangles mark a snap\n"
             "(v on heating, ^ on cooling).  Grey band = supplier maximum-sensitivity range -20 to 150 C.", fontsize=7, color="#444")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(a.outdir, "thermal_cycles.png"), dpi=150)
    with open(os.path.join(a.outdir, "thermal_cycle_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    main()

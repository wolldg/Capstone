#!/usr/bin/env python3
"""
STEP export of the stress-free spherical domes (same geometry as stress_free_dome.py), for inspection.

CAD axes: X = radius, Z = disk axis (the solver's Y).  Units mm.  The cup opens upward: mid-surface apex at z = 0.
    TOP layer (concave side)    = high-expansion Alloy B   (default orientation of stress_free_dome.py)
    BOTTOM layer (convex side)  = low-expansion Alloy 10
Library only; make_cad_package.py is the command line.  Needs `pip install gmsh`.
"""
import math
import numpy as np
from stress_free_dome import P, cap_geometry


def revolve_face(occ, loop_curves):
    """Revolve a closed profile in the X-Z plane 360 degrees about Z; returns the volume tag."""
    sf = occ.addPlaneSurface([occ.addCurveLoop(loop_curves)])
    out = occ.revolve([(2, sf)], 0, 0, 0, 0, 0, 1, 2 * math.pi)
    vols = [t for d, t in out if d == 3]
    assert len(vols) == 1, out
    return vols[0]


def add_cup_layers(occ, p: P, h_mid):
    """Add the two layers of a stress-free spherical cup (concentric spheres, radial rim edge).

    Args:
        occ: gmsh OpenCASCADE kernel.
        p: parameter set (t_bot, t_top, diameter).
        h_mid: mid-surface rise, mm (stress_free_dome.mid_rise_from_released converts the after-spring-back height).

    Returns:
        (v_bot, v_top): volume tags of the bottom (radius R..R + t_bot) and top (R - t_top..R) layers.
    """
    R, phi = cap_geometry(p, h_mid)
    c = occ.addPoint(0, 0, R)
    pt = lambda rho, ph: occ.addPoint(rho * math.sin(ph), 0, R - rho * math.cos(ph))
    rb, rm, rt = R + p.t_bot, R, R - p.t_top
    ab, am, at = pt(rb, 0), pt(rm, 0), pt(rt, 0)
    qb, qm, qt = pt(rb, phi), pt(rm, phi), pt(rt, phi)
    arc_b, arc_m, arc_t = occ.addCircleArc(ab, c, qb), occ.addCircleArc(am, c, qm), occ.addCircleArc(at, c, qt)
    r1, r2 = occ.addLine(qb, qm), occ.addLine(qm, qt)
    x1, x2 = occ.addLine(ab, am), occ.addLine(am, at)
    return revolve_face(occ, [arc_b, r1, -arc_m, -x1]), revolve_face(occ, [arc_m, r2, -arc_t, -x2])


def cup_section_lines(p: P, h_mid, n=200):
    """Section profiles of the cup for previews.

    Returns:
        dict of lists of (r, z) points: bottom, interface, top (arcs of radius R + t_bot, R, R - t_top).
    """
    R, phi = cap_geometry(p, h_mid)
    ph = np.linspace(0, phi, n)
    line = lambda rho: [(rho * math.sin(a), R - rho * math.cos(a)) for a in ph]
    return {"bottom": line(R + p.t_bot), "interface": line(R), "top": line(R - p.t_top)}


def cup_volume(p: P, h_mid):
    """Analytic layer volumes (spherical shell sectors, V = 2 pi/3 (r1^3 - r2^3)(1 - cos phi_max)).

    Returns:
        (V_bottom, V_top) in mm^3.
    """
    R, phi = cap_geometry(p, h_mid)
    f = lambda r1, r2: 2 * math.pi / 3 * (r1 ** 3 - r2 ** 3) * (1 - math.cos(phi))
    return f(R + p.t_bot, R), f(R, R - p.t_top)


def gmsh_session():
    """Start (or reset) a silent gmsh session with an empty model; returns the gmsh module."""
    import gmsh
    if not gmsh.isInitialized(): gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.clear()
    gmsh.model.add("m")
    return gmsh


def finish(gmsh, path):
    """Synchronise the kernel and write the model (format from the extension, ".step")."""
    gmsh.model.occ.synchronize()
    gmsh.write(path)


def inspect_step(path):
    """Re-import a STEP file; returns one dict per solid with vol (mm^3) and bbox (xmin, ymin, zmin, xmax, ymax, zmax)."""
    gmsh = gmsh_session()
    gmsh.merge(path)
    out = [dict(vol=gmsh.model.occ.getMass(d, t), bbox=gmsh.model.getBoundingBox(d, t)) for d, t in gmsh.model.getEntities(3)]
    gmsh.clear()
    return out

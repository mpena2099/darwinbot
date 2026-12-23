"""
part_stress.py
--------------
Static stress of the printed parts that carry a servo, on their real shape,
with free tools: gmsh meshes the STEP file and CalculiX (`ccx`) solves it. The
body rule (morphology.violations) only checks the plate of a link, as a beam.

  pip install gmsh ; sudo apt install calculix-ccx
  python tools/part_stress.py                 # every case
  python tools/part_stress.py --case hip --size 1.0 --keep out/

Loads are the servo's stall torque. A part is held at its horn faces (or its M3
bolts) and loaded at the foot spigot or the servo bore. Stress is the largest
principal (tension), away from the held and loaded faces, at two mesh sizes: a
peak that keeps growing with a finer mesh is a sharp inner corner, not a value.
Linear and isotropic: weak layer bonds, print settings, fatigue and shocks are out.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from darwinbot import morphology, parts  # noqa: E402

E_PLA, NU = 3000.0, 0.35                     # MPa
TORQUE = morphology.SERVO_STALL * 1000.0     # N*mm
LIMIT = morphology.PLA_STRENGTH * morphology.STRENGTH_SAFETY / 1e6
HORN_FACE_R = 10.0                           # the horn disc an arm is clamped to
AXIS = {"pitch": 2, "yaw": 1, "roll": 0}     # output axis in the module frame
TOL = 0.05


def horn_faces(p, axis):
    """Inner faces of the fork arms, where they lie on the horns."""
    a = AXIS[axis]
    d = parts.SERVO_BODY_H / 2 + parts.HORN_T + parts.ARM_GAP
    r = np.linalg.norm(np.delete(p, a, axis=1), axis=1)
    side = p[:, a] if axis == "roll" else np.abs(p[:, a])
    return (np.abs(side - d) < TOL) & (r < HORN_FACE_R)


def bore(p, at, axis):
    """Walls of the servo bore of a cradle whose axis passes through x = at."""
    c, h = parts.servo_body(axis)
    q = np.abs(p - np.array([at, 0, 0]) - np.array(c)) - np.array(h) - parts.SERVO_CLEARANCE
    return (q < TOL).all(axis=1) & (np.abs(q) < TOL).any(axis=1)


def elbow_bore(p, dist, axis):
    """Servo bore of an elbow whose 90 degree side servo sits at y = dist."""
    return bore(np.stack([p[:, 1] - dist, -p[:, 0], p[:, 2]], axis=1), 0.0, axis)


def m3_bolts(p):
    """Walls of the M3 holes of the foot of a torso cradle."""
    h = parts.MOUNT_SIDE / 2
    r = np.hypot(np.abs(p[:, 0]) - h, np.abs(p[:, 2]) - h)
    return (np.abs(r - parts.M3 / 2) < TOL) & (p[:, 1] < 0)


CLAMP_R = 5.0        # an M3 head pressing through a 4 mm strap spreads at 30 degrees


def bolted_bar(width, thick):
    """A 100 mm bar cut in the middle and joined by its two straps, which touch
    it only where the bolts clamp them: the cut faces that press on each other
    and the rest of the strap are left out, so the real joint is stiffer."""
    gap = 0.3
    pad = thick / 2 + parts.STRAP_PAD
    bar = parts.Box(100, width, thick) + parts.Box(2 * parts.STRAP_HALF_L, width, 2 * pad)
    bar -= parts.Box(gap, 2 * width, 4 * pad)
    bolts = [(sign * x, 0) for x in parts.STRAP_BOLTS for sign in (-1, 1)]
    for side in (-1, 1):
        bar += parts.Pos(0, 0, side * (pad + gap + parts.STRAP_T / 2)) \
            * parts.Box(2 * parts.STRAP_HALF_L, width, parts.STRAP_T)
        for x, y in bolts:
            clamp = parts.Pos(x, y, side * (pad + gap / 2)) * parts.Cylinder(CLAMP_R, gap + 0.02)
            bar += clamp - parts.Box(gap, 2 * width, 60)
    for x, y in bolts:
        bar -= parts.Pos(x, y, 0) * parts.Cylinder(parts.M3 / 2, 60)
    return bar


def cases():
    """name -> (part, held nodes, loaded nodes, force, torque, point it acts at)."""
    unit = np.eye(3)
    out = {}
    bar = parts.Box(100, 20, 6)              # the rule's own beam: must give its number
    out["check-beam"] = (bar, lambda p: p[:, 0] < -50 + TOL, lambda p: p[:, 0] > 50 - TOL,
                         0 * unit[0], TORQUE * unit[1], np.array([50.0, 0, 0]))
    for width, thick in ((20, 6), (12, 7.75)):        # the usual section and the narrowest
        joint = bolted_bar(width, thick)
        for name, turn in (("flat", unit[1]), ("edge", unit[2]), ("twist", unit[0])):
            out[f"splice{width}-{name}"] = (
                joint, lambda p: p[:, 0] < -50 + TOL, lambda p: p[:, 0] > 50 - TOL,
                0 * unit[0], TORQUE * turn, np.array([50.0, 0, 0]))
    for name, length, axis in (("leg", 157, "pitch"), ("ankle", 57, "roll")):
        tip = np.array([float(length), 0, 0])
        root = AXIS[axis]
        torque = TORQUE * unit[0] if axis == "roll" else 0 * unit[0]
        force = 0 * unit[0] if axis == "roll" else TORQUE / length * unit[1 if root == 2 else 2]
        out[name] = (parts.link(length, axis=axis, foot_r=10),
                     lambda p, a=axis: horn_faces(p, a),
                     lambda p, x=length: p[:, 0] > x - 12.0, force, torque, tip)
    hip = parts.link(70, axis="yaw", tip_axis="pitch")
    tip = np.array([70.0, 0, 0])
    held, load = (lambda p: horn_faces(p, "yaw")), (lambda p: bore(p, 70.0, "pitch"))
    out["hip-own-servo"] = (hip, held, load, TORQUE / 70 * unit[2], 0 * unit[0], tip)
    out["hip-next-servo"] = (hip, held, load, 0 * unit[0], TORQUE * unit[2], tip)
    hip = parts.link(70, axis="yaw", tip_axis="roll", elbow=(None, None, (), ()))
    load = (lambda p: bore(p, 70.0, "roll"))
    out["hip-roll-servo"] = (hip, held, load, 0 * unit[0], TORQUE * unit[0], tip)
    out["hip-roll-carries"] = (hip, held, load, TORQUE / 70 * unit[2], 0 * unit[0], tip)
    at = 62.0 - parts.CRADLE_BACK - parts.CRADLE_GAP - parts.TONGUE_T    # face on the link's fin
    for axis in ("pitch", "yaw"):
        out[f"elbow-{axis}"] = (parts.elbow_plate(62, axis=axis),
                                lambda p, y=at: np.abs(p[:, 1] - y) < TOL,
                                lambda p, a=axis: elbow_bore(p, 62.0, a), 0 * unit[0],
                                TORQUE * (unit[2] if axis == "pitch" else unit[0]),
                                np.array([0, 62.0, 0]))
    out["torso-cradle"] = (parts.cradle("pitch"), m3_bolts, lambda p: bore(p, 0.0, "pitch"),
                           0 * unit[0], TORQUE * unit[2], np.zeros(3))
    return out


def mesh(step, size):
    import gmsh
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(step)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / 3)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.model.mesh.generate(3)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        _, conn = gmsh.model.mesh.getElementsByType(11)
    finally:
        gmsh.finalize()
    order = np.argsort(tags)
    ids = np.searchsorted(tags[order], conn).reshape(-1, 10)
    # gmsh and CalculiX swap the last two mid-edge nodes
    ids = ids[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
    used, ids = np.unique(ids, return_inverse=True)
    return xyz.reshape(-1, 3)[order][used], ids.reshape(-1, 10)


def nodal_forces(p, force, torque, point):
    """Forces on nodes p with exactly this force and torque about `point`."""
    c = p.mean(axis=0)
    r = p - c
    moment = torque + np.cross(point - c, force)
    inertia = (r ** 2).sum() * np.eye(3) - r.T @ r
    return force / len(p) + np.cross(np.linalg.solve(inertia, moment), r)


def solve(p, tets, held, f_nodes, forces, folder):
    with open(os.path.join(folder, "part.inp"), "w") as f:
        f.write("*NODE, NSET=ALL\n")
        f.writelines(f"{i + 1},{x:.6f},{y:.6f},{z:.6f}\n" for i, (x, y, z) in enumerate(p))
        f.write("*ELEMENT, TYPE=C3D10, ELSET=PART\n")
        f.writelines(f"{i + 1}," + ",".join(str(n + 1) for n in t) + "\n"
                     for i, t in enumerate(tets))
        f.write(f"*MATERIAL, NAME=PLA\n*ELASTIC\n{E_PLA},{NU}\n"
                "*SOLID SECTION, ELSET=PART, MATERIAL=PLA\n*BOUNDARY\n")
        f.writelines(f"{n + 1},1,3\n" for n in held)
        f.write("*STEP\n*STATIC\n*CLOAD\n")
        f.writelines(f"{n + 1},{k + 1},{v:.8g}\n"
                     for n, row in zip(f_nodes, forces, strict=True) for k, v in enumerate(row))
        f.write("*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    r = subprocess.run(["ccx", "-i", "part"], cwd=folder, capture_output=True, text=True)
    if "Job finished" not in r.stdout:
        raise RuntimeError(f"ccx failed: {r.stdout[-600:]}{r.stderr[-300:]}")
    fields, now = {}, None
    with open(os.path.join(folder, "part.frd")) as f:
        for line in f:
            if line.startswith(" -4"):
                now = fields.setdefault(line.split()[1], np.zeros((len(p), 6)))
            elif line.startswith(" -3"):
                now = None
            elif now is not None and line.startswith(" -1"):
                v = [float(line[k:k + 12]) for k in range(13, len(line.rstrip()), 12)]
                now[int(line[3:13]) - 1, :len(v)] = v
    s = fields["STRESS"]                      # xx yy zz xy yz zx
    t = np.empty((len(p), 3, 3))
    for (i, j), k in {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 2): 4, (0, 2): 5}.items():
        t[:, i, j] = t[:, j, i] = s[:, k]
    return np.linalg.eigvalsh(t)[:, 2], np.linalg.norm(fields["DISP"][:, :3], axis=1)


def run(name, size, folder):
    part, held, load, force, torque, point = cases()[name]
    os.makedirs(folder, exist_ok=True)
    step = os.path.join(folder, "part.step")
    parts.export_step(part, step)
    p, tets = mesh(step, size)
    h, ld = np.flatnonzero(held(p)), np.flatnonzero(load(p))
    if len(h) < 6 or len(ld) < 6:
        raise RuntimeError(f"{name}: {len(h)} held and {len(ld)} loaded nodes")
    s, u = solve(p, tets, h, ld, nodal_forces(p[ld], force, torque, point), folder)
    ends = p[np.concatenate([h, ld])]
    far = cKDTree(ends).query(p)[0] > 2.0
    if name.startswith("splice"):        # the pad's edge is a sharp inner corner
        far &= np.abs(np.abs(p[:, 0]) - parts.STRAP_HALF_L) > 1.0
    k = np.flatnonzero(far)[np.argmax(s[far])]
    return dict(name=name, size=size, nodes=len(p), peak=s[k], at=p[k],
                share=float((s[far] > LIMIT).mean()), p99=float(np.percentile(s[far], 99)), bend=u.max())


def main():
    a = argparse.ArgumentParser(description="stress of the printed parts at stall torque")
    a.add_argument("--case", default="", help="only the cases whose name contains this")
    a.add_argument("--size", type=float, nargs="+", default=[2.5, 1.5], help="mesh sizes, mm")
    a.add_argument("--keep", default=None, help="folder for the CalculiX files")
    a = a.parse_args()
    print(f"stall torque {TORQUE / 1000:.2f} N*m, limit {LIMIT:.0f} MPa "
          f"(half of the {2 * LIMIT:.0f} MPa of printed PLA)")
    with tempfile.TemporaryDirectory() as tmp:
        for name in (n for n in cases() if a.case in n):
            for size in a.size:
                r = run(name, size, os.path.join(a.keep or tmp, f"{name}-{size}"))
                print(f"{name:15} mesh {size:3} mm {r['nodes']:7} nodes  peak {r['peak']:6.1f} MPa "
                      f"at {np.round(r['at'], 1)}  p99 {r['p99']:6.1f}  over the limit "
                      f"{r['share']:5.1%}  moves {r['bend']:.1f} mm", flush=True)


if __name__ == "__main__":
    main()

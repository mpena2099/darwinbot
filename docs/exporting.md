# Exporting a robot

`experiments/export.py --type <type>` writes `exports/<type>/`:

| File | Content |
|------|---------|
| `control.json` | the evolved controller (format 5), described in [formato-controle.md](formato-controle.md); read by the firmware core in `firmware/core`; `firmware/esp32` is the PlatformIO project that runs it on an ESP32 (built in CI, not yet tested on hardware) |
| `bom.md`, `bom.csv` | servos, printed parts with quantities and material, electronics, screws, tyres |
| `assembly.md` | one row per servo in layout order: id, node slot, parent chain in words (for example `core right-front > joint pitch > joint roll`), axis, link length, sign; mounting direction and calibration step |
| `parts/*.stl` | one file per distinct size (needs the `cad` extra): `link_{L}x{W}x{T}.stl` (bent links add `_L{deg}` or `_arc{deg}`; a joint's link adds `_u{axis}` for the fork, a tip cradle `_c{axis}`), `elbow_{D}mm_{A}deg_{W}x{T}.stl`, `foot_{R}.stl` (blade, pad and claw feet: `foot_{shape}_{R}.stl`), `wheel_{R}x{W}.stl`, `spring_{W}x{B}.stl`, `tail_{L}.stl`, `skid.stl`, `spike.stl`, `caster_wheel_{R}.stl`, `caster_fork.stl`, `cradle_{axis}.stl` (variants `_w{deg}`, `_back`, `_free`) with `wedge_{deg}.stl`, `link_{…}_near{mm}.stl` and `_far{mm}.stl`, the two sides of a link cut `mm` along it to fit the bed, `link_strap_{W}.stl`, two of which join each cut, `riser_{height}.stl`, the post between the torso plate and a foot mounted on its top or bottom face, `segment_plate_{L}x{W}.stl` for each spine segment, the torso as `torso_plate.stl` or `torso_tile_{i}.stl`, and `splice_plate_{span}.stl` across each torso cut (sizes in whole millimetres) |
| `step/*.step` | the same parts under the same names, as exact solids to edit in a CAD program such as FreeCAD; print from the STLs |
| `robot.xml` | the MuJoCo model, for inspection |
| `robot.urdf` | the same robot as a URDF file (see [URDF](#urdf)) |

The export walks the module tree: every joint, link and spring needs a link of
its own length and section, every elbow an elbow plate for its distance and
angle, every servo one cradle, every wheel, caster, tail, skid, spike and foot
(explicit, or the free tip of a limb) one print. Links, elbows, feet and springs
get one STL per distinct size. Springs and spikes are printed in TPU, the rest in
PLA. The bill of materials counts everything from the tree.

## URDF

`robot.urdf` describes the same robot for ROS tools (rviz, Gazebo) and other
simulators. It is a plain file, not a ROS package. It is built from the MuJoCo
model of `robot.xml` on the flat terrain: the torso is the root link, every
other body is a link with the simulated mass and principal inertia, and every
servo is a revolute joint with its limits (wheels and casters are continuous,
springs revolute). Collision and visual are simple shapes (box, cylinder,
sphere; a capsule is a cylinder), not the STLs: the torso plates are drawn as
their bounding boxes, and the massless helpers of the assembly check (cradles, bosses,
U forks, horn discs) are skipped too. The file is for seeing and testing the
kinematics, not for printing.

## Power estimate

`bom.md` and `assembly.md` end with a power section, also returned in the
export's info dict. `darwinbot/power.py` runs the evolved gait straight on flat
ground for the archive's episode length and reads the actuator force of every
servo, wheels included. The current of a servo is linear between its idle and
its stall current, from zero to the stall torque the simulation uses; the
board's current is added and the passive modules draw none. The values come from
the kit: 200 mA to 2.7 A for the 12 V STS3215 on a 1200 mAh 3S LiPo (the middle
of the documented 1000 to 1500 mAh range), 10 mA to 2.5 A for the
[MG996R kit](hardware-profiles.md#the-mg996r-kit) on a 2200 mAh 2S pack through
its 6 V regulator. The section gives the mean, peak and 1 s peak draw, the
runtime on that pack, the C
rating the pack would need and a warning when the 1 s peak is above what the
pack can deliver. `validate.py` prints the same lines for the nominal flat run.
This is a report: it never enters the score, and it comes from simulated
torque, not from a meter on a real robot.

## Cradle, U link and wedge

A servo is held by a printed cradle that belongs to its parent, around the body
as the simulation places it (0.4 mm of slack per side). The servo slides in from the main horn side, up to a
cap on the other face, where four countersunk M2 screws enter its tapped holes;
the second horn goes on last, through the opening in the cap. On the torso the cradle is its
own part (`cradle_{axis}.stl`) with a foot carrying the common M3 pattern; at the
tip of a link it is printed as one piece with the link, and an elbow plate ends
in the cradle of its child. The joint's own link starts as a U fork that clasps
both horns of the servo, one arm on each horn face with the horn hole pattern,
and joins the plate beyond the servo, out of the circle the cradle fills, so the
link turns the whole joint range. A roll joint (about X) is the exception: its
link holds only the main horn, with one arm on that face and no strap over the
far end, where the parent holds the servo.

The foot goes down to the torso plate on the side that points down. When the slot
is rolled by an angle that is not a multiple of 90 degrees (up to 20), the foot
is tilted and slid along the axis, and a printed `wedge_{deg}.stl` between the tab
and the foot takes up the tilt; face mounts and segment plates never get one. A
servo whose output axis stands vertical bolts down behind itself (`_back`). A face
mount, a roll joint whose body would stand through the plate, or a roll steeper
than 20 degrees gets a cradle without a foot (`_free`) that you have to hold with
a bracket of your own.

Parts that are rigid with a link and overlap it are printed as one piece with it:
a plain link hung on a joint or on another link (`_k{n}` in the name), the bar to
a passive module on the side of a link (`_b{distance}a{angle}`, ending in a spigot
for a foot), and the cradle of the servo at the tip. The side servos hang on
elbow plates bolted to a fin the link tip narrows to; the fin and the cut beside
it follow the cradle's distance, angle and roll (`_e{at}x{x0}x{x1}`). The torso
plate sits `plate_drop` mm below the joint plane, 22 or more when a servo on an
edge hangs lower. Everything is drawn in whole millimetres and degrees, so a part
can sit half a millimetre from the simulation's frame; the check places the
modules where the printed parts put them.

A link that is longer than the print bed, alone or with the links printed with
it, is cut in two along a plane across one of its pieces. A strap on each face
and four M3 screws join the two sides (the plate is 1.5 mm thicker under each strap), and `assembly.md` lists which parts go
together.

`python tools/check_assembly.py --archive a.pkl --type <type>` builds every part at
its simulation frame and reports each pair of printed parts and servo bodies that
overlap, at the spawn pose and at four poses of a straight walk (0.5, 1.5, 2.5 and
3.5 s). Only the screwed laps (0.5 mm or less: a cradle on its servo, an elbow
tongue on its link, a wedge on its tab) are allowed, and up to 1 mm between
the bolted parts of a cut link. The simulation collides the
same shapes (cradle, fork, bosses, elbow strut, torso plate and tabs), so a body
it accepts is meant to pass this check. `--no-walk` checks the spawn pose only,
and `--servo-step FILE` uses a STEP model of the STS3215 instead of a box for
the servo body.

`python tools/parts_sheet.py exports/<type>` draws every STL of the export on
one image (`exports/<type>/parts.png`), with its bounding box in mm, to check
the parts before slicing.

## Strength of the printed parts

The body rule checks the plate of a link as a beam under the stall torque of the servo
(2.94 N m, at most 25 MPa, half the strength of printed PLA). `tools/part_stress.py`
checks the real shape with gmsh and CalculiX, both free.

**Do not print a robot exported with v0.5.1 or earlier.** Its parts have three faults, all
fixed in the current code:

- the bridge that joins the two arms of a U fork to the plate is too narrow and carries 65
  to 90 MPa at stall torque, more than printed PLA holds (about 50);
- the servo cradles have no cap, so the M2 screws hold nothing;
- some links come out in loose pieces: the pin of a foot, a second link printed with the
  first, or the cradle of a roll servo.

Migrate the archive (`experiments/migrate_archive.py`) and export the robot again.

At the stall torque of the STS3215 the plate, the fork, the roll link and the torso cradle
stay under 25 MPa, apart from peaks of up to 45 MPa at sharp inner corners. The strut
of an elbow plate is the tightest part, at 20 to 25 MPa; its bolted tongue is taken as
perfectly held. The bolted joint of a cut link bends at the same stress as the plate, with
local peaks of 30 to 39 MPa near its bolts and the edge of its pad. The MG996R kit, with a third of the torque, stays under 17 MPa
everywhere.

The analysis is linear and treats the print as solid, uniform PLA. It leaves out weak
layer bonds, shocks and fatigue, and it was not compared with a printed part.

## Hollowed parts (optional)

`experiments/export.py --type <type> --organic` also writes `parts_organic/`:
the plain links hollowed by 2D topology optimisation
(`darwinbot/organic.py`), with the horn end clamped and the stall load at the
far end. Evolution chose each part's size and interfaces; the optimisation only
removes material from the middle, keeping a rim along every edge and a solid
boss at both ends, so holes and outline are unchanged. Only plain links are hollowed: a link with a servo fork, a printed cradle, a foot or an elbow at its tip stays solid, and so do the elbow plates, which all carry a servo cradle. Parts typically keep 50
to 90% of their material, and each takes about 10 s.

The export then re-simulates the robot with the hollow masses, on the archive's
terrains, task and payload, and prints the two scores, for example:

```
organic check: solid 1.204, hollow 1.151 (-4%)
```

If the hollow score falls more than 10% below the solid one, the export warns
and prints the command that re-tunes the controller on the lighter body:

```bash
python experiments/polish.py --archive checkpoints/archive.pkl --types <type> --organic --out <type>-organic.pkl
```

`polish.py --organic` hollows each chosen robot the same way (into a temporary
folder) and runs its longer controller search on those masses, its baseline
included, so the saved archive scores the hollow robot. The check and the
polish use the simulation, not the print: a hollow part is weighed by its
density, and its stiffness is not modelled.

Two cautions: the load case is in-plane only (out-of-plane bending is carried by
the rim, not optimised), and the score is simulated, not measured. Nothing here
has been printed yet.

Servo dimensions in `darwinbot/parts.py` (horn and mounting holes, body size)
come from the SO-ARM100 STEP model of the STS3215, not from a caliper
measurement: check them against a real servo before printing.

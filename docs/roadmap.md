# Roadmap

## Directions

Where the project could go beyond the items below, in the order that makes
sense: the first two need a built robot and come first; the other three build
on them.

1. **Close the loop with reality**: build a robot, measure how it really
   walks (friction, gear play, part masses, speed), and feed the difference
   back into the simulator, so every robot built makes the next ones more
   faithful. Done with cheap home-built robots, this is a research
   contribution in itself.
2. **Adapt on the real robot**: the built robot tunes its own gait in a few
   minutes of guided trials, covering what the simulator got wrong and even a
   broken leg (see "Adapting on the real robot with Bayesian optimisation"
   under Later).
3. **Evolve from the parts you have**: the user lists a parts inventory (eight
   servos, two wheels, a spool of PLA) and evolution only uses what is there;
   the same kit can be taken apart and rebuilt into another robot for another
   task.
4. **A robot compiler for a task**: the user states the job ("carry 300 g over
   gravel, at most this many servos") and gets a printable robot back: parts,
   bill of materials, assembly guide and firmware, without running a training
   by hand.
5. **A community archive**: people who build a robot share photos, video and
   measurements; the measurements feed direction 1 with data from many robots
   and the project becomes a gallery of real builds (GitHub Discussions, and
   the Hugging Face idea under Later).

## Release 3

Release 3 is a fixes and tools release, without new robots: the showcase stays
the robots of showcase-1 and showcase-2. It brings:

- **The elbow fin**: a servo on an elbow no longer hangs off its link, in the
  simulation and in the printed part. The showcase-2 robots with elbows are
  re-exported with it.
- **Coupled oscillators**: each joint's oscillator feels its nearest joint
  ancestor, so evolution can coordinate a limb directly. Strength 0 is the old
  controller.
- **Faster training**: CMA-ES steps focused on the genes a mutation changed and
  one physics variant per candidate, about twice the batches in the same time;
  repeatable runs (`--deterministic`).
- **The ESP32 firmware layer**: a Wi-Fi joystick page, telemetry and USB
  commands, with an optional micro-ROS build. Built in CI, not yet tested on
  hardware.
- **Judging tools**: `critic.py` flags defects before an eye review, the strip
  test checks a change of grip mid-stride, and robots keep stable names.
- **Optional score and search settings**, all off by default: the basal cost,
  turn credit, protecting new bodies, Dominated Novelty Search, re-evaluation
  on new terrains and more.

Release 3 also tested whether those search settings give better robots. Runs
from scratch at equal machine time, with two or more seeds, found none that is
better on both flat ground and terrain, and a census of body shapes showed
that new shapes do appear but rarely find a gait. That question moves to
release 4.

## Release 4

Release 4 aimed at diverse robots that cross rough ground and are fun to watch.
Dragging the body is accepted if the robot crosses. It did not pass its gates
for clean walking, which needs a balance sense (release 7).

What it did:

- **Measurement fixes**:
  - Body contact (PR #121, BODY_MODEL 27): a foot or wheel counts as a whole,
    and passive terminals (skid, caster, tail, spike) and segment plates count
    as body.
  - Duty (PR #127, BODY_MODEL 28): a terminal counts as touching when any of its
    geoms touches. Printed parts (foot hub, claw capsules, link cap) took the
    ground contact, so walkers read duty near 0 and were named belly. Re-measured
    on one archive, belly 54 / roll 6 became belly 42 / trot 11 / walk 1 /
    roll 6.
- **step7 terrain**: one 7 cm step that a robot sliding on its body cannot ride
  over.
- **Opt-in options**, all off by default:
  - rule `walk`: keeps only `1 - body_ground` of a steer episode's straight
    progress and turn credit;
  - rule `torso`: the same with `torso_ground`, the share of ticks the torso
    volume touches the ground (`--device warp` refuses it);
  - `--stand-start N`: a short CMA-ES over the joint offsets of a new body,
    maximising torso height times upright on flat ground before its gait search;
  - `--plastic-range LO,HI`.
- **Gates**, all failed:
  - r6a, rule `walk`: robots that move collapse, the `--axes body` archive is unstable, and
    `--stand-start` has no effect.
  - r9s: failed as written. Legged robots reached 1.7x the control where 2x was
    required, with fewer crossers and unequal compute.
  - r10t, rule `torso`, rule against control, three seeds pooled: walkers 1 vs 3,
    movers 67 vs 73, QD score -1.57 vs 10.54, crossers 50 vs 55.
- **Shipped**: the merged long runs (21 islands), with the default search and score.

The weak point: polishing a chosen robot raises its speed but drifts it
back to dragging. Penalising drag in the score kills movement, so drag is not
penalised by default. Clean walking is still the weak point. It moves to
release 7, where a balance sense (IMU) is the main lever.

## Release 5

Release 5 (`v0.5.0`) brings a cheap hardware kit, in simulation only.

- **A cheap hardware kit**: MG996R PWM hobby servos without load feedback, their
  continuous-rotation version on wheels, and four robots evolved for it
  ([results](results.md#the-mg996r-robots-v050)).
- **Coupled oscillators on the GPU backends**: `sim_gpu.py` (MJX) and
  `sim_warp.py` (MuJoCo Warp) simulate the coupling that release 3 added to the
  controller, so `--device gpu` and `--device warp` train again. The parity
  tests of both pass on a GPU.
- **Rejected options removed**: the search and archive experiments that failed
  their gates are gone from `train.py` and the archive. An archive that stored
  one of them is refused with a message naming it, while a default archive still
  opens and the default run is unchanged.

## Before release 6

A review after `v0.5.0` found that slow robots hardly meet the obstacles they
train on: the first one stands 0.6 m from the start and the MG996R robots cover
0.5 to 0.7 m in an 8 s episode ([known limitations](results.md#known-limitations)).
`v0.5.1` fixed what needed no training; one more release comes first.

- **`v0.6.0`**, a new run from scratch:
  - obstacles within reach of slow robots, in training and in validation;
  - electrical energy in the score, so holding a load is no longer free;
  - physics variations per kit, wider for a hobby servo, with a supply voltage
    that drops under load;
  - a real STS3215 measured and its profile corrected. The long run uses this
    servo, the one the first robot is built with, and waits for these measures,
    because they change the physics. The MG996R kit stays as it is: simulation
    only, with datasheet measures.

## Release 6

Release 6 (`v1.0.0`) is the first robot built and walking.

- **The robot to build has four STS3215 servos**: the bus servo reports its
  position, speed and load, so the robot itself measures where the simulation is
  wrong. It comes from a short run limited to four servos
  (`--body max-servos=4`), wheels and legs both allowed, and is picked by eye
  among the best that pass `validate.py`.
- **Build one robot**: no robot has been built yet. `tools/check_assembly.py`
  and `tools/render_assembled.py` already check the printed parts on screen;
  next, with the servo measured in `v0.6.0`, print one bracket, link and horn
  adapter to test the fit before a whole robot.
- **A speed limit that counts the coupling**: the servo speed clip ignores what
  the coupling adds to the phase rate, so a strongly coupled gait can ask for
  more speed than the real servo has. Needed before the robot to build is picked.

## Next

- **The design challenge**: the project succeeds when it finds a robot that
  neither an experienced person nor an AI model could have designed by hand,
  above all in its shape and in the way it moves. To test that, an AI model
  designs a robot (`experiments/seed.py`), sealed before anyone sees the evolved
  ones, with the same servos, terrains and controller search time, over several
  seeds. The evolved robot wins only if:
  - it scores better than the designed robot;
  - its body and its gait differ from that one, not a tuned version of it;
  - its odd part does a job: without it the robot gets worse.

  The result is published whichever side wins.
- **More ways to move**: measured on 925 robots that move, from the runs behind
  `v0.4.0`, none spends more than 6% of the time off the ground. The archive is
  not what loses the variety: the robots it dropped move like ones it kept. A test
  on 10 of those bodies, scored only for time in the air, points to the servo: none
  jumps with the speed of the STS3215 and the current controller, one does with a
  free controller, and 8 do with an imaginary servo three times faster. Jumping
  needs faster joints or stored elastic energy, not another score. What limits the
  other ways of moving is still open.
- **Curved bodies, evolved** (after the first robot walks): the torso is a flat
  plate with an evolved outline and the limbs are bars. They become curved
  volumes of varying thickness whose shape is in the genome, collided in the
  simulation as printed. It changes the genome, so it needs a run from scratch.
- **Closed loops grown by evolution** (in the same run as the curved bodies): a
  "ligament" gene that pins the tip of one part to another part of the body, so
  linkages such as four-bar mechanisms can arise on their own (a wrasse's jaw
  and the crossed ligaments of a knee are four-bar linkages) instead of being
  handed over as a ready-made module. A servo near the hip could then drive the
  knee through a rod, which leaves the lower leg light and thin. Hard parts: the
  loop must close at the spawn pose to be buildable, closed chains are less
  stable in simulation, and printing needs pins and play.
- **Faster training, the levers left out of release 3**:
  release 3 brings the compiled loop's successors (diagonal and focused
  CMA-ES steps, one physics variant per candidate, a quick screen before the
  inner loop), worth about 2 to 3 times fewer evaluations per body. Still to
  build and gate, each against the current search:
  - a race rule that stops a child early when its first evaluations cannot
    beat the elite of its cell;
  - fewer random bodies once the archive is mature, since most random bodies
    are rejected after a full inner loop;
  - fewer evaluations per body on a mature archive, where children differ
    little from their parents;
  - a cheaper `mj_step`: collision geoms that only matter for assembly, and
    solver iterations, measured first and changed only if the physics stays
    the same.
- **Turning in place**: the `steer` task trains turns while the
  robot walks at full speed, so on the real robot a turn at speed 0 only bends
  its slowest gait. An extra episode, turning with as little displacement as
  possible, would teach it. It enters the score as one more term, weighted
  like the half-speed episode, so a robot that only spins cannot lead; the
  gate checks that variety does not shrink and that spin-only robots gain no
  cells, and weighs the extra quarter of evaluation cost.
- **Balance sense, optional** (release 7): an IMU on the ESP32 (an MPU-6050, for example)
  feeding the torso's tilt back into the controller through evolved gains that
  start at zero, so each leg can correct a lean. Today the controller only
  feels each servo's load, so evolution favours bodies that are stable on their
  own. A robot built without an IMU keeps working: the gains are simply unused.
- **Walking or rolling as the ground asks** (after the balance
  sense; the wheel-stall switch itself needs no IMU): a robot with legs ending in wheels rolls by default and walks
  when it is stuck. The wheels drive while the legs hold a posture; when the
  wheels are commanded to turn but barely move (the gap between commanded and
  measured wheel speed, both reported by the STS3215, with high load) for a
  while, the robot switches to its walking rhythm, and goes back to rolling
  after some time. The stall threshold, the delay and the walking time are
  genes, next to two sets of rhythm genes (roll and walk). Training needs
  courses that mix flat ground and a step or rubble in the same episode, so
  that switching pays. A wheel spinning free on loose ground does not stall and
  is not detected without odometry; stuck against a step or an obstacle is.
  It changes the controller, the firmware and the control file, with a new
  `BODY_MODEL` and its own gate. A first try (branch `tachikoma`) scaled the leg
  amplitude by a low-pass of the wheels' load and did not work: two 8-batch
  runs kept the variety (46 and 52 cells) but scored lower than without it
  (best wheeled-legged 0.35 and 0.25 against 0.46 and 0.45), because a wheel
  rolling freely already carries load (the signal sat between 0.4 and 0.6) and
  evolution used the gene as a fixed leg weakener.
- **A fixed passive wheel** (release 7): a small free-rolling wheel whose axle
  is fixed to its segment, so it rolls easily along the body and resists
  sliding sideways, the way a snake's belly scales do and the way snake robots
  such as Hirose's ACM move. Today `caster` swivels freely and `skid` slides
  the same way in every direction, so lateral undulation has nothing to push
  against. Cheap to print and plain to simulate, since MuJoCo already handles
  free wheels.

## Later

- **Bipeds** (release 7): with the balance sense, a run limited to two legs (`--body "legs=2..2"`), gated against the same run without the IMU; torque at the knee and ankle decides the kit.

- **Shorter release cycles** (how the release is run): release 3
  took about a week from its first gate to the end of training. To shorten it:
  - code-only releases (firmware, tools, docs) ship on their own, without
    waiting for a training run from scratch;
  - every gate is sized right from the start, two seeds and enough batches,
    all arms in parallel, instead of short gates that show nothing
    and have to be run again;
  - the speed levers under Next, worth 2 to 3 times less time per batch;
  - a GPU island when one is available.
- **A review of the body limits**: `MAX_NODES = 20` modules and
  `MAX_SERVOS = 16` servos fit a dog or a two-servo-leg spider, but leave a
  centipede with about five leg pairs once six spine servos are spent. Raising
  them grows the genome and the inner loop's search, and a robot with 24
  servos needs another battery and wiring (16 STS3215 already peak above
  30 A on a 3S pack), so each step up is weighed against training time and
  build cost.
- **A search that learns where to mutate** (CMA-ME / CMA-MAE): in these
  MAP-Elites variants a CMA-ES learns which directions in the genome fill new
  cells or improve old ones; pyribs ships them. A first try perturbed all 300
  genes at once and most bodies came out unbuildable, so the emitter has to
  move only the genes of modules that exist, with smaller steps, or repair
  bodies before they are scored.
- **Adversarial terrains**: keep the terrains and physics variants where the
  current elites fail most and score everyone on them too, the way Hillis
  evolved hard test cases as "parasites" and POET evolves terrains alongside
  its walkers. A hall of fame of these hard cases would also make
  `validate.py` stricter.
- **Getting up** (`--task getup`): the robot starts upside down and scores by
  ending upright, so a fall no longer ends the episode.
- **Mutations proposed by a language model**: an LLM reads a body and its
  scores and proposes a change, as one mutation operator among the others. It
  pulls against the idea of evolution finding bodies on its own, so it is an
  experiment: it supplies only part of the offspring and a run with it is
  compared with a run without it.
- **Grounds drawn as images**: terrains already take parameters on the command
  line and plugins add new ones; next, draw the ground as a greyscale PNG
  (`heightmap:yard.png:height=0.05`), stored inside the archive so `replay`
  and `validate` still work on another machine.
- **Your own parts, controllers and sensors**: today a module kind (wheel,
  joint, foot...) is spread over the genome, the simulator, the printed parts
  and the exporter, so adding one means editing the core. Each kind becomes a
  self-contained package (its genes, mounting rules, simulation model, printed
  parts, bill of materials and hardware numbers), loaded with `--modules`
  like terrain and task plugins. The same goes for the controller (the CPG
  becomes one implementation among others) and for sensors. First example: a
  wheel driven by a DC motor.
- **Hardware profiles, the next steps**: every hardware number already comes
  from a kit of one YAML file per component (servo, battery, electronics,
  material, printer), stored in the archive. Still to do: (1) a hardware tab in
  the command builder page that writes the kit next to the `train.py`
  command; (2) a parametric servo housing, so the cradle,
  fork and elbow parts and `tools/check_assembly.py` work for other servo
  sizes, the largest step; (3) a firmware driver for Dynamixel servos, next to
  the Feetech serial and PWM ones.
- **Archives and exports on Hugging Face** (an idea): publish the showcase archives and the export packages (STLs, bill
  of materials, assembly guide, control file) as a Hugging Face dataset, and
  perhaps a Space that shows the robots walking in the browser.
- **Migration between islands** (an open idea, not a plan): islands train
  apart and only meet when their archives are merged for the showcase. Merging
  them now and then and letting each resume from the merged archive, with its
  own seed, could let a limb found on one island be grafted on a body from
  another. Against it: the islands would grow alike, losing what makes them
  worth having; the showcase merge already keeps the best robot of every
  cell, so the gain is only the new robots cross-island grafts would make,
  which is not shown; a weak island spreads to the others; and every session
  change gets one more step that can fail. `tools/kaggle/islands.py` already
  resumes islands from a merged archive.
- **Tuning the gait on the real robot** (once a robot is built):
  controllers optimised only in simulation lose a large part of their
  performance on a real modular legged robot, and learning on the robot itself
  beat them in 11 of 18 tasks ([a 2024 study, PMC11269725](https://pmc.ncbi.nlm.nih.gov/articles/PMC11269725)).
  The ESP32 starts from the exported control file and runs a short search
  (a few dozen trials of one or two gait cycles) over a handful of genes
  (frequency, amplitudes, offsets), scoring each trial by what the servos
  report: the load feedback and the joint positions, plus distance from an
  external mark or a phone camera until there is odometry. It needs a
  firmware mode, a safe range for every gene and a way to write the tuned
  genes back to the control file.
- **A surrogate model**: a small model trained on the thousands of bodies the
  archive has already scored would predict a new body's score before it is
  simulated, so only promising ones are; it complements cheap evaluation
  first.
- **Learned archive axes** (AURORA): today's axes (contact time, height,
  legs, cost of transport) are chosen by hand. Axes learned from recorded
  behaviour could separate gait styles nobody listed. More experimental.
- **Organic parts on export, beyond flat plates**: `export.py --organic`
  hollows links and elbow plates with 2D topology optimisation. Still to do:
  the torso tiles (many mounts, no single clamp), a 3D optimisation for
  out-of-plane loads, and scoring the lighter robot in simulation before
  trusting it.
- **Elastic tendons across joints**: printed TPU tendons that span one or two
  joints and store energy, as a kangaroo bounces on its tendons and a
  hamstring moves hip and knee together (MuJoCo simulates tendons natively).
- **Direction-dependent friction**: printed scales that slide forwards and
  grip backwards, the way a snake's belly scales push it along.
- **Snakes and centipedes**: the spine already holds up to six segments, but
  lateral undulation also needs the direction-dependent friction above;
  sidewinding and concertina motion work without it.
- **Growth rules for the body**: instead of describing a body part by part,
  the genome would hold a rule that grows it ("a segment sprouts a leg on each
  side and another segment, five times"), as L-systems and Karl Sims'
  recursive graphs do and as genes do in animals. Symmetry and repetition come
  for free, so a centipede or a snake is one short rule rather than twenty
  tuned nodes. It replaces the genome, so it needs a new `BODY_MODEL`.
- **Controllers as evolved programs** (an idea only): genetic programming
  could invent the controller's rules, such as reflexes driven by servo load,
  instead of tuning the fixed CPG. Language is not the obstacle (the ESP32 runs
  MicroPython, and a small expression tree is cheap at 50 Hz); the work is
  making the firmware run any evolved program safely (bounded size and time,
  no division by zero or runaway values) and testing parity with the Python
  for arbitrary programs rather than one formula.
- **Shapes drawn by an evolved network** (layer 4): a small CPPN in the genome
  draws each foot and the torso as an implicit surface (as Cheney et al. did for
  soft robots in 2013), split into convex pieces for MuJoCo and checked for
  strength by finite elements.
- **Adapting on the real robot with Bayesian optimisation**: once a robot is
  built, use the archive as a prior and try a handful of its gaits on the real
  robot (about ten trials), as in Cully et al.'s Intelligent Trial and Error
  (2015), until one works on the real floor; the same method lets a damaged
  robot find a new gait. Bayesian optimisation can also tune the simulator
  (friction, gear play, delay) to match servo measurements on the bench.
- **Formulas that explain the archive** (symbolic regression): search for
  short equations behind the results, such as how speed grows with wheel
  radius or leg length, or condense an evolved controller into a readable
  rule; on the bench, fit the real servo's friction from measurements. An
  analysis tool for the Results page and the simulator, not a source of
  robots.
- **A walk or roll command**: a second command next to steering, with two genes
  per joint, trained by testing each robot in both modes (walking on steps,
  rolling on flat ground). Predictable, and fits the ROS 2 extension, which
  would send "roll" or "walk" as a high-level order; costs more episodes per
  evaluation.
- **Foot contact sensors**: a microswitch or force sensor (FSR) in each foot,
  like the touch receptors of a sole. Today the robot feels the ground only
  through each servo's load, an indirect and noisy signal; the load feedback
  could use real contact instead. Cheap and light, one wire per foot.
- **A mini robot on hobby micro servos** (an idea, a separate line): an
  MG90S costs about a tenth of an STS3215 and weighs 13 g, but gives about
  0.2 N*m (15 times less), takes one PWM wire per servo (16 need a PCA9685
  board), and reports neither its position nor its load, so the load feedback
  of today's controller (Tegotae) would go or need extra sensors. Bodies,
  printed parts and the servo model in the simulation would all shrink and
  change, with a training of its own; robots evolved for the STS3215 would not
  carry over. A cheap way to build a first robot.
- **Servos of different sizes**: Feetech makes smaller servos on the same bus
  (the STS3032, lighter and weaker). Evolution would choose, joint by joint,
  between a strong heavy servo and a weak light one, like the large hip muscles
  and the small ones of the toes.
- **Distance sensing**: a time-of-flight sensor (a VL53L0X, for example) as a
  simple eye that measures how far the obstacle ahead is, and later a camera
  (the ESP32-S3 takes an OV2640). A small 2D time-of-flight lidar on the
  ESP32's serial port goes one step further: evolution would see only a few
  channels of it (free distance ahead, left and right, feeding the steering
  command), while the full scan serves ROS 2 (below). Needed for avoiding
  obstacles, navigating and predator and prey, so it comes with a task that has
  a goal in the world.
- **Predator and prey**, much later: a pursuer to escape or a target to catch,
  first scripted, then evolving in a second archive. It needs the robot to
  sense the other one, so it waits for sensors.

## Extension: missions with ROS 2

Beyond the project's own goal. DarwinBot evolves a body and a way of moving,
roughly what a spinal cord does for an animal; a mission (explore, find
something, come back) needs a brain on top that decides where to go and why.
ROS 2 already has that layer (Nav2 for routes and obstacles, perception,
task state machines), so the idea is to plug a finished robot into it rather
than evolve missions. What it would take:

- **Already in place**: `export.py` writes each robot as URDF next to the STLs,
  so it opens in RViz, Gazebo and MoveIt, and the speed command (a second gene
  pair per joint) lets a robot go slower or faster when told, the forward part
  of a Nav2 `Twist`.
- **Odometry**: navigating needs the robot to estimate where it is. Counting
  steps drifts badly on legs, so this needs the IMU and, better, the distance
  sensor or a camera (see Later).
- **micro-ROS on the ESP32**: an optional firmware layer around the existing
  control core that publishes `joint_states` (position, speed and load of
  every servo, and the IMU once there is one) and takes the `Twist`, mapped to
  the commands the core already takes. The robot does not need ROS 2 to walk.
  This is also the shape of the missing ESP32 layer: the gait stays on the
  robot, the brain runs on a PC over Wi-Fi, as in the small micro-ROS robot
  kits sold for teaching (ESP32, 6-axis IMU, 2D lidar, camera).
- **Mapping**: with the 2D lidar publishing `/scan`, the usual ROS 2 SLAM and
  Nav2 stack builds a map and plans routes; the evolved gait follows the
  `Twist` it sends.
- **Sideways walking**: a third command, lateral speed, would let a robot
  strafe without turning its body (the `linear.y` of a `Twist`), useful to
  dodge or line up with a door. Today the score measures progress along the
  torso's axis and charges sideways drift, so a crab-shaped robot can appear
  but must walk along its own axis. It needs a new gene pair per joint, a
  firmware change and a task that scores lateral motion, with its own gate.
  Only after turning works well.

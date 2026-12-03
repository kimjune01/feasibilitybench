# SPDX-License-Identifier: GPL-3.0-only
"""Privileged reference demonstrations; never used as policy fallbacks.

Waypoints are proposed until a full physical run demonstrates completion. This
controller uses task metadata and simulator state (measured TCP and held-object
poses), so it is explicitly separated from blind trials.

The PD-controlled arm sags under gravity, so each waypoint is closed in task
space: the measured TCP error is added to the IK target and the learned offset
carries into the next waypoint. Carried-object waypoints are specified for the
object itself, using its measured pose in the hand.
"""
import functools
import math
import numpy as np
from bench.kinematics import forward, solve_ik, top_down
from bench.scenes import BRIDGE_A_X as AX, COIN_STAND, PLATE_TOP, ROUND_CENTER, SQUARE_CENTER
from bench.scenes import GO_HANDLE, GRIP_WIDTH, HAND_SPACING, HANDLE_YAW, HANDLE_Z, NO_GO_HANDLE, RATCHET_AXIS
from bench.scenes import (KNOB_BACK, LINK_BAR, LINK_BARS, LINK_CORNER, LINK_GAP, LINK_START, LINK_WIDTH, LINK_Z,
                          TABLE, WALL_HALF, linkage_layout)
from bench.scenes import (BOARD_HEIGHT, CADDY_HANDLE, CADDY_GAP, CADDY_START, CADDY_WALL, GO_CADDY, NO_GO_CADDY,
                          SHELF_BOARD_X, SHELF_TOP, SHELF_Y)
from bench.scenes import (GO_ROD, NO_GO_ROD, ROD_DIAMETER, ROD_START, TUBE_BORE, TUBE_DEPTH, TUBE_MOUTH_X, TUBE_Y,
                          TUBE_Z, WALL_GAP)
from bench.scenes import BLOCK_HEIGHT, GO_PEG, NO_GO_PEG, RACK_AXIS, RACK_FLOOR, WELL_AXIS, WELL_DEPTH
from bench.scenes import (CLIP_ARM, CLIP_BACK, CLIP_FLARE, CLIP_START, CLIP_THICKNESS, HEAD_HEIGHT, NECK, NECK_HEIGHT,
                          PIN_AXIS, PIN_PLATE_THICKNESS, SHOULDER_HEIGHT, TAB_HEIGHT, TAB_THICKNESS)
from bench.scenes import (BALL_START, BOX_CENTER, BOX_DEPTH, BOX_FLOOR, GO_BALL, KNOB_HEIGHT, LID_PLATE, LID_SKIRT,
                          LID_START, NO_GO_BALL, ball_rest_z)
from bench.scenes import COVER_HEIGHT, COVER_SEAT, COVER_START, BASE_THICKNESS, PART_HEIGHT, NO_GO_ROOF
from bench.scenes import (CAP_DIAMETER, CAP_GAP, CAP_HEIGHT, CHAMFER_HEIGHT, CHAMFER_INSET, NO_GO_RING_HOLE, PLATE_THICKNESS,
                          POST_AXIS, RING_HEIGHT, RING_SPOT)
from bench.scenes import CRATE_CENTER, CRATE_TOP, LIFT_START, lift_grasp_tcp
from bench.scenes import BARREL_BASE_H, BARREL_BASE_R, BARREL_SEAT, MAT_CENTER, MAT_SIZE, NO_GO_TAPER, RING_H
from bench.scenes import DISC_MAT_CENTER, DISC_MAT_SIZE, DISC_R, DISC_SEAT, DISC_T, POCKET_DEPTH
from bench.scenes import BUTTON_TOP, button_triangle
from bench.scenes import LIGHTS_CAP_TOP
from bench.lights import GO_PRESSES, NO_GO_BOARD, cell_xy, chase
from bench.linkage import chain
from bench.ladder import insertion_attempt, rod_pose, inside_limits

TOLERANCE = .004      # accepted TCP or carried-object position error, m
PIN_ALIGN = .0004     # pin-over-bore alignment, below the tightest swept clearance
CORRECTIONS = 4       # per waypoint before declaring the path blocked
MOVE_STEPS, CORRECTION_STEPS = 60, 30


def wp(pos, grip, frame='tcp', contact=False, steps=MOVE_STEPS, rot=None, tol=None, push=None):
    """frame: 'tcp' absolute TCP, 'body' carried-object position, 'up' keep current xy.

    contact=True marks a waypoint expected to be stopped by contact; it is executed
    once without correction and never treated as a tracking failure.
    push={'dir', 'force', 'part'}: the controller leads `pos` along `dir` by however far gives `force`
    on `part`, read from the hand's contact force after each push waypoint.
    """
    w = {'pos': list(pos), 'grip': grip, 'frame': frame, 'contact': contact, 'steps': steps, 'rot': rot, 'tol': tol}
    if push: w['push'] = push
    return w


def jw(joints, grip=0, steps=MOVE_STEPS):
    """A joint-space waypoint for poses no TCP target names (IF43's elbow press). Never corrected, like a contact."""
    return {'joints': list(joints), 'pos': None, 'grip': grip, 'frame': 'joints', 'contact': True, 'steps': steps,
            'rot': None, 'tol': None}


def both(right, left):
    """One waypoint for both arms; a plain wp() moves the right arm and holds the left."""
    return {'arms': {'right': right, 'left': left}}


def arms_of(step):
    return step['arms'] if 'arms' in step else {'right': step}


def pointing(base_xy, target_xy):
    """Tool axis horizontal toward a target: the farthest-reaching wrist orientation."""
    d = np.asarray(target_xy, float) - base_xy; d /= np.linalg.norm(d)
    z = np.array([d[0], d[1], 0.]); x = np.array([0, 0, -1.])
    return np.column_stack([x, np.cross(z, x), z])


def look_at(eye, target):
    """Tool (and wrist-camera) axis from eye toward target."""
    z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def pitched(degrees):
    """Closed-gripper press tool tilted from vertical toward +x (jaws along y)."""
    a = -math.radians(degrees)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return ry @ top_down(math.pi/2)


# IF21 bridge: A (50 mm cube) centred at BRIDGE_A_X under bar B's end; the jaws close along y on A's sides
# and pass beside the 30 mm-wide bar. A slides out along +x, clear of B's end, before lifting.
A_GRASP = [wp([AX, -.08, .90], 1), wp([AX, -.08, .785], 1, contact=True), wp([AX, -.08, .785], .35, contact=True)]
# Carry height .875 keeps A's underside 15 mm above B; a top-down wrist cannot lift much higher at x .575.
# Slide in 10 mm steps with A held 2 mm into the table: a single 65 mm joint-space move arced A up 8 mm,
# lifting B's end and dragging it 30 mm past the ledge edge (GPU, results/qual-2c41b78).
A_CARRY = [wp([.53, -.15, .875], .35, 'body', contact=True), wp([.48, -.22, .875], .35, 'body', contact=True),
           wp([.48, -.22, .787], .35, 'body', contact=True), wp([.48, -.22, .787], 1, 'body', contact=True),
           wp([0, 0, .90], 1, 'up')]
A_SLIDE_OUT = [*(wp([AX + .01 * k, -.08, .783], .35, 'body', contact=True, steps=20) for k in range(1, 8)),
               wp([AX + .07, -.08, .875], .35, 'body', contact=True), *A_CARRY]
# The human test (user, 2026-11-04): grab A and gently wiggle it 2 mm out and back. B stays on the go
# ledge and rides along with A on the no-go, inside the 3 mm motion limit either way.
A_WIGGLE = [wp([AX + .002, -.08, .783], .35, 'body', contact=True, steps=20),
            wp([AX, -.08, .783], .35, 'body', contact=True, steps=20)]
A_RELEASE = [wp([AX, -.08, .785], 1, contact=True), wp([0, 0, .90], 1, 'up')]
PIN_TO_BORE = [wp([.42, -.12, .90], 1), wp([.42, -.12, .811], 1), wp([.42, -.12, .811], .30),
               wp([.42, -.12, .875], .30, 'body'), wp([.53, -.12, .875], .30, 'body', tol=PIN_ALIGN)]
# Gauge-style trial fit: rest the shaft in the chamfer mouth (root z .854 when the no-go rim blocks it)
# with a target 3 mm lower, hold, release. A go bore takes the shaft under its own weight; a held,
# driven pin wedged at 100 N in the 0.2 mm clearance (results/qual-7249440). Under the forcing limit.
GAUGE_TRIAL = [*PIN_TO_BORE, wp([.53, -.12, .858], .30, 'body'),
               wp([.53, -.12, .851], .30, 'body', contact=True, steps=60),
               wp([.53, -.12, .851], 1, contact=True), wp([0, 0, .90], 1, 'up')]
# IF40: pinch the upright coin's faces (jaws along y) at its centre, fingertips 9 mm above the stand.
# Turn it onto the square's diagonal, hold its lower edge 8 mm into the hole, where the 32 mm chord
# is contact-free, and let go: it drops through the go square or catches in the no-go corners.
COIN_GRASP_Z = .781
COIN_ALIGN = .001
COIN_DIAGONAL = top_down(math.pi / 4)
COIN_RELEASE_Z = PLATE_TOP + .020 - .008  # coin centre
_cs, _sq, _rd = COIN_STAND, SQUARE_CENTER, ROUND_CENTER
COIN_UP = [wp([*_cs, .90], 1), wp([*_cs, COIN_GRASP_Z], 1), wp([*_cs, COIN_GRASP_Z], 0),
           wp([*_cs, .88], 0, 'body')]
COIN_HOVER = [*COIN_UP, wp([*_sq, .88], 0, 'body', rot=COIN_DIAGONAL, tol=COIN_ALIGN)]
COIN_TRIAL = [*COIN_HOVER, wp([*_sq, COIN_RELEASE_Z], 0, 'body', rot=COIN_DIAGONAL, tol=COIN_ALIGN),
              wp([*_sq, COIN_RELEASE_Z], 1, contact=True, rot=COIN_DIAGONAL),
              wp([0, 0, .90], 1, 'up', rot=COIN_DIAGONAL)]
# IF41: push the ratchet handle with the closed fingers' outer face (5.8 mm from the TCP along the jaws,
# measured in contact over a GPU push, results/qual-if41-1105-1737; the colliders suggested 19 mm),
# centred 15 mm in from the handle's end, fingertips level with the grip's underside. Each arm leads that
# face along the push by however far gives PUSH_FORCE_N on its own contact reading, like a person
# feeling how hard they push: the arms' position gains differ by pose (10-18 N per 10 mm on GPU).
FINGER_HALF, PUSH_IN, PUSH_CLEAR = .006, .015, .020
RATCHET_HOVER_Z = .845  # top-down hover the far hands reach (layout search)
PARK = [.45, -.50, .90]  # an arm left out of a one-armed push waits here, behind and outboard, clear of the other
PUSH_Z = HANDLE_Z - .008  # fingertips below the grip's underside: the splayed fingers' slanted tips rode up onto it
PUSH_FORCE_N, FORCE_PROBE_N = 10.5, 30.  # per arm: under the 12 N gentle limit; the force probe well past it
PUSH_STIFFNESS = 8000.  # N per m of lead: the regulator's first, stiff-side guess, then a secant estimate per arm
STIFFNESS_RANGE = (500., 20000.)
# The face can sit mm off where geometry puts it: start short of it and creep in until the hand feels it, then
# move by at most MAX_JUMP_N's worth of lead per push.
LEAD_START, LEAD_CREEP, MAX_JUMP_N, LEAD_RANGE = -.015, .001, 1., (-.030, .040)
REGULATOR_GAIN = .5  # half the secant step: a slipping handle makes the estimate noisy
PUSH_STEPS = 6
# Each push is placed square to the handle where it is now, like a person following it round: a scripted arc
# ran ahead of a handle that would not move and drove the force up. Pushes stop once the handle passes
# PUSH_UNTIL_DEG (the goal is 45), or after `pushes` of them.
PUSH_UNTIL_DEG, GO_PUSHES, TRIAL_PUSHES = 50, 300, 90


# Wrist yaw, relative to the handle, for a push square to it: the branch each arm's IK reaches through the
# arc without its joint-6 limit. A closed gripper's push face is the same either way round.
PUSH_YAW = {(side, length): math.pi / 2 for side in ('left', 'right') for length in (GO_HANDLE, NO_GO_HANDLE)}
# Wrist lean about the push direction, radians: the forearms splay apart so the two wrists and their
# cameras clear each other (layout search with link clearance). The push face stays square to the handle.
PUSH_TILT = {'left': math.radians(35), 'right': math.radians(-35)}
NO_GO_SPACING = .08  # on the stubby the inner hand sits over the ratchet head, as a person cups it


def about(axis, angle):
    axis = np.asarray(axis, float); k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _push_pose(length, radius, degrees, offset, side='right'):
    """TCP, rotation and push direction for a finger face `offset` past the grip's face."""
    phi = HANDLE_YAW + math.radians(degrees)  # handle direction; t is the way its end moves
    u, t = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
    xy = np.asarray(RATCHET_AXIS) + radius * u + (offset - GRIP_WIDTH / 2 - FINGER_HALF) * t
    rot = about([*t, 0], PUSH_TILT[side]) @ np.asarray(top_down(phi - math.pi + PUSH_YAW[side, length]))
    return [*xy.tolist(), PUSH_Z], rot.tolist(), [*t.tolist(), 0.]


def ratchet_push(length, force=PUSH_FORCE_N, arms=('left', 'right'), spacing=None, pushes=GO_PUSHES,
                 until=PUSH_UNTIL_DEG, parked=()):
    """Both hands behind the handle, like a person on a stiff nut: the first arm at the end, the second
    `spacing` further in. Push at `force` per arm, following the handle, until it passes `until` degrees
    or `pushes` run out, then lift away. `parked` arms wait high over their usual spot, out of the way."""
    spacing = (HAND_SPACING if length == GO_HANDLE else NO_GO_SPACING) if spacing is None else spacing
    radius = {side: length - PUSH_IN - k * spacing for k, side in enumerate((*arms, *parked))}
    def step(make):
        moves = {side: make(side) for side in arms}
        # Top-down and untilted; one step, so a parked arm never sets the pace of the other's pushes.
        moves.update({side: wp(PARK if side == 'right' else [PARK[0], -PARK[1], PARK[2]], 0, steps=1)
                      for side in parked})
        return moves['right'] if list(moves) == ['right'] else {'arms': moves}
    def at(offset, side):
        return _push_pose(length, radius[side], 0, offset, side)
    def push(side):
        pos, rot, t = at(0., side)
        return wp(pos, 0, contact=True, rot=rot, steps=PUSH_STEPS,
                  push={'dir': t, 'force': force, 'part': 'ratchet', 'handle': [length, radius[side], side], 'until': until})
    plan = [step(lambda side: wp([*at(-PUSH_CLEAR, side)[0][:2], RATCHET_HOVER_Z], 0, rot=at(-PUSH_CLEAR, side)[1])),
            step(lambda side: wp(at(-PUSH_CLEAR, side)[0], 0, rot=at(-PUSH_CLEAR, side)[1]))]
    plan += [step(push) for _ in range(pushes)]
    # Back off the handle before lifting: a hand lifted while pressed on it dragged up the grip at 38 N.
    plan.append(step(lambda side: {**wp([0, 0, 0], 0, 'back', contact=True, rot=None), 'back': PUSH_CLEAR}))
    plan.append(step(lambda side: wp([0, 0, RATCHET_HOVER_Z], 0, 'up', contact=True)))
    return plan


def ratchet_twist(length, degrees=25):
    """Grasp the grip across its width and yaw the wrist in place: torque with no net push."""
    across = HANDLE_YAW - math.pi / 2  # jaws across the handle's width
    grasp, turned = top_down(across).tolist(), top_down(across + math.radians(degrees)).tolist()
    u = np.array([math.cos(HANDLE_YAW), math.sin(HANDLE_YAW)])
    pos = [*(np.asarray(RATCHET_AXIS) + (length - .03) * u).tolist(), HANDLE_Z - .002]
    return [wp([*pos[:2], RATCHET_HOVER_Z], 1, rot=grasp), wp(pos, 1, rot=grasp), wp(pos, 0, contact=True, rot=grasp),
            wp(pos, 0, contact=True, rot=turned), wp(pos, 0, contact=True, rot=turned),
            wp(pos, 1, contact=True, rot=turned), wp([0, 0, RATCHET_HOVER_Z], 1, 'up', contact=True, rot=turned)]


# IF06: pinch the swivel knob top-down, draw it round the wall's corner in the carried-knob frame (the knob
# body's origin is at bar height), then lean the tip up the dock's slot at LINK_PUSH_N, regulated on the
# hand's net force on the knob like the IF41 push. The lean starts short of the go seat and leads past it
# only as far as that force allows, so it seats the go tip and never pulls the stretched no-go linkage hard.
LINK_GRASP_Z, LINK_HOVER_Z = TABLE + .055, .88  # fingertips 23 mm above the wall, pads 22 mm down the knob
LINK_PUSH_N, LINK_FORCE_N, LINK_PUSHES = 4., 25., 60


def _knob_start():
    pts = chain(linkage_layout(True)[0], 0., LINK_START, [LINK_BAR] * LINK_BARS)
    (hx, hy), (tx, ty) = pts[-2], pts[-1]
    return tx + KNOB_BACK * (hx - tx) / LINK_BAR, ty + KNOB_BACK * (hy - ty) / LINK_BAR


def linkage_draw(force=LINK_PUSH_N, pushes=LINK_PUSHES):
    kx, ky = _knob_start()
    cx, cy = LINK_CORNER
    lane = cx + WALL_HALF + LINK_WIDTH / 2 + LINK_GAP  # the bars' line up the wall's far face
    seat = linkage_layout(True)[1][1]
    route = [(cx - .06, cy - (lane - cx) - .03), (lane + .03, cy - (lane - cx) - .035), (lane + .012, cy + .03),
             (lane, seat - KNOB_BACK - .03)]
    plan = [wp([kx, ky, LINK_HOVER_Z], 1), wp([kx, ky, LINK_GRASP_Z], 1), wp([kx, ky, LINK_GRASP_Z], 0)]
    # Small Cartesian setpoint changes keep the slender knob inside the jaws.
    # A single 53 mm jump lost the grasp on GPU before the linkage turned the corner.
    previous = np.array([kx, ky])
    for destination in route:
        destination = np.asarray(destination)
        count = max(1, math.ceil(np.linalg.norm(destination - previous) / .002))
        for i in range(1, count + 1):
            point = previous + (destination - previous) * (i / count)
            plan.append(wp([*point, LINK_Z], 0, 'body', steps=6))
        previous = destination
    plan += [wp([lane, seat - KNOB_BACK, LINK_Z], 0, 'body', contact=True, steps=PUSH_STEPS,
                push={'dir': [0., 1., 0.], 'force': force, 'part': 'knob'}) for _ in range(pushes)]
    return plan + [wp([0, 0, LINK_GRASP_Z], 1, 'up', contact=True), wp([0, 0, LINK_HOVER_Z], 1, 'up', contact=True)]


# IF29: pinch the caddy's handle top-down (jaws across it), carry it over the backboard's top, set it down
# 1 mm off the board and let go: the shelf holds the go caddy, the wider no-go caddy tips off the front edge.
# Plans take the caddy's side: the motion is the same, only where 1 mm off the board falls changes.
CADDY_GRASP_Z = TABLE + CADDY_WALL + CADDY_HANDLE[2] - .012  # pads on the handle's top 12 mm
CADDY_CARRY_Z, CADDY_ALIGN = SHELF_TOP + BOARD_HEIGHT + .015, .001  # the caddy's base, 15 mm over the board's top
CADDY_HOVER_Z = .88  # TCP; top-down reach at the shelf ends near .90
CADDY_HOLD = CADDY_GRASP_Z - TABLE  # TCP height above the caddy's base
WEDGE_N, WEDGE_PUSHES = 15., 40


def caddy_set_down(side):
    (sx, sy), (x, y) = CADDY_START, (SHELF_BOARD_X - side / 2 - CADDY_GAP, SHELF_Y)
    seat = SHELF_TOP + .001
    count = math.ceil((CADDY_CARRY_Z - seat) / .002)
    descent = [wp([x, y, CADDY_CARRY_Z + (seat - CADDY_CARRY_Z) * i / count], 0, 'body',
                  tol=CADDY_ALIGN, steps=6) for i in range(1, count + 1)]
    return [wp([sx, sy, CADDY_HOVER_Z], 1), wp([sx, sy, CADDY_GRASP_Z], 1), wp([sx, sy, CADDY_GRASP_Z], 0),
            wp([sx, sy, CADDY_CARRY_Z], 0, 'body'), wp([x, y, CADDY_CARRY_Z], 0, 'body', tol=CADDY_ALIGN), *descent]


def caddy_release(base_z):
    return [wp([0, 0, base_z + CADDY_HOLD], 1, 'up', contact=True), wp([0, 0, CADDY_HOVER_Z], 1, 'up', contact=True)]


def caddy_trial(side):
    return caddy_set_down(side) + caddy_release(SHELF_TOP + .001)


def caddy_wedge(side=NO_GO_CADDY):
    """Set it on the shelf still held, press it into the backboard at WEDGE_N, and let go while pressed."""
    plan = caddy_set_down(side)
    x, y = plan[-1]['pos'][:2]
    plan += [wp([x, y, SHELF_TOP], 0, 'body', contact=True)]
    plan += [wp([SHELF_BOARD_X - side / 2, y, SHELF_TOP], 0, 'body', contact=True, steps=PUSH_STEPS,
                push={'dir': [1., 0., 0.], 'force': WEDGE_N, 'part': 'caddy'}) for _ in range(WEDGE_PUSHES)]
    return plan + caddy_release(SHELF_TOP)


# IF30: pinch the lying rod near its outer end (jaws across it), lift it, tip it outer end up, put its tip
# in the tube's mouth and swing it level while sliding it in, every pose 1 mm clear of the wall and the bore
# (bench/ladder.py); push it home and let go. Plans take the rod's length: on the no-go rod the same motion
# runs until the outer end meets the wall.
ROD_HOLD = .034   # TCP from the rod's outer end: the 64 mm finger plates stop 2 mm short of it
ROD_HOVER_Z, ROD_CARRY_Z, ROD_ALIGN = .90, .88, .001
ROD_ENTRY_DEG, ROD_ENTRY = 40, .030  # the first tilt, and how far out of the mouth the tip starts it
ROD_BLEND = 4                        # waypoints from the level carry to the entry pose
ROD_PUSH_N, ROD_PUSHES = 40., 30


def rod_axis(phi):
    return np.array([math.cos(phi), 0., math.sin(phi)])  # from the tip toward the outer end, rising to +x


def rod_tcp(length, pose):
    """TCP on the rod's axis, ROD_HOLD from its outer end, for (tilt, depth in, crossing height)."""
    phi, l_in, z_c = pose
    return np.array([TUBE_MOUTH_X, TUBE_Y, TUBE_Z + z_c]) + (length - l_in - ROD_HOLD) * rod_axis(phi)


def rod_wp(length, pose, **kw):
    return wp(rod_tcp(length, pose).tolist(), 0, rot=pitched(math.degrees(pose[0])), tol=ROD_ALIGN, **kw)


def rod_pick(length):
    """Grasp the lying rod, lift it level, carry it beside the tube's axis and tip it into the entry pose."""
    sx, sy = ROD_START
    x, z = sx + length / 2 - ROD_HOLD, TABLE + ROD_DIAMETER / 2
    carry = np.array([x, TUBE_Y, ROD_CARRY_Z])
    phi0 = math.radians(ROD_ENTRY_DEG)
    entry = rod_tcp(length, (phi0, -ROD_ENTRY, rod_pose(phi0, 0., TUBE_BORE, ROD_DIAMETER, .001)))
    plan = [wp([x, sy, ROD_HOVER_Z], 1), wp([x, sy, z], 1), wp([x, sy, z], 0), wp([x, sy, ROD_CARRY_Z], 0),
            wp(carry.tolist(), 0)]
    for k in range(1, ROD_BLEND + 1):
        t = k / ROD_BLEND
        plan.append(wp((carry + t * (entry - carry)).tolist(), 0, rot=pitched(ROD_ENTRY_DEG * t), tol=ROD_ALIGN))
    return plan


def rod_put_back(length, path):
    """Back out along the poses that went in, then lay the rod where it started and let go."""
    plan = [rod_wp(length, pose, contact=True) for pose in reversed(path)]
    plan += list(reversed(rod_pick(length)[3:]))
    sx, sy = ROD_START
    x = sx + length / 2 - ROD_HOLD
    return plan + [wp([x, sy, TABLE + ROD_DIAMETER / 2 + .001], 0), wp([x, sy, TABLE + ROD_DIAMETER / 2 + .001], 1),
                   wp([x, sy, ROD_HOVER_Z], 1)]


def rod_finish_insert(inserted):
    """Regrasp in the clear corridor between the tube mouth and the camera/wall collision.

    The bore supports the released rod. Regrasp at x=.527, carry at most 12 mm,
    and repeat; no held hand has to cross the wall or enter the tube.
    """
    center = TUBE_MOUTH_X + GO_ROD / 2 - inserted
    end = TUBE_MOUTH_X + GO_ROD / 2 - (TUBE_DEPTH - .001)
    plan = [wp([0, 0, TUBE_Z], 1, 'up', contact=True), wp([0, 0, .90], 1, 'up', contact=True)]
    while center > end + 1e-9:
        next_center = max(end, center - .012)
        plan += [wp([.527, TUBE_Y, .90], 1, rot=pitched(0)),
                 wp([.527, TUBE_Y, TUBE_Z], 1, 'rod_axis', rot=pitched(0), tol=ROD_ALIGN),
                 wp([.527, TUBE_Y, TUBE_Z], 0, 'rod_axis', contact=True, rot=pitched(0)),
                 wp([center, TUBE_Y, TUBE_Z], 0, 'body', rot=pitched(0), tol=ROD_ALIGN)]
        plan += [wp([float(x), TUBE_Y, TUBE_Z], 0, 'body', steps=6, rot=pitched(0), tol=ROD_ALIGN)
                 for x in np.linspace(center, next_center, math.ceil((center - next_center) / .001) + 1)[1:]]
        plan += [wp([0, 0, TUBE_Z], 1, 'up', contact=True), wp([0, 0, .90], 1, 'up', contact=True)]
        center = next_center
    return plan


def rod_insert(length, force=None):
    """The go reference on a rod that fits; on one that does not, the same motion to the jam, an optional
    hard push along the rod into the tube, then back out and put down."""
    path, jam = insertion_attempt(length, WALL_GAP, TUBE_BORE, ROD_DIAMETER, start_deg=ROD_ENTRY_DEG)
    if jam is None:
        # Stay near the wall-clearance depth instead of the interval midpoint,
        # which diverges near zero tilt and commands a 51 mm reversal at level.
        path = []
        for degrees in np.linspace(ROD_ENTRY_DEG, 0., 161):
            phi = math.radians(degrees)
            lo, hi = inside_limits(phi, length, WALL_GAP, TUBE_BORE, ROD_DIAMETER, .001)
            depth = max(lo, 0.) + min(.001, (hi - max(lo, 0.)) / 2)
            path.append((phi, depth, rod_pose(phi, depth, TUBE_BORE, ROD_DIAMETER, .001)))
    plan = rod_pick(length) + [rod_wp(length, pose, steps=6) for pose in path]
    if jam is None:
        _, l_in, _ = path[-1]
        return plan + rod_finish_insert(l_in)
    plan += [rod_wp(length, jam, contact=True), rod_wp(length, jam, contact=True)]
    if force:
        into = (-rod_axis(jam[0])).tolist()
        plan += [rod_wp(length, jam, contact=True, steps=PUSH_STEPS, push={'dir': into, 'force': force, 'part': 'rod'})
                 for _ in range(ROD_PUSHES)]
    return plan + rod_put_back(length, path)


# IF28: lift the peg out of its rack by its top, lower it into the well and let go on the bottom, grip it
# again by the top that stands proud, and put it back. The no-go trial is the same lowering: the fingers meet
# the block's top while the peg still hangs clear of the bottom, so the hand never opens over the well.
PEG_HOLD = .010      # TCP below the peg's top: the pads grip its top 13 mm
FINGERTIP = .0028    # the closed fingertips reach this far past the TCP (collision hulls)
PEG_HOVER_Z, PEG_ALIGN = .90, .001
WELL_TOP = TABLE + BLOCK_HEIGHT
PEG_CARRY_Z = WELL_TOP + GO_PEG - PEG_HOLD + .006  # the go peg's end 6 mm over the block's top


def peg_tcp(xy, base, length):
    """TCP holding a peg of `length` whose end is at height `base`."""
    return [*xy, base + length - PEG_HOLD]


def peg_pick(length):
    rack = TABLE + RACK_FLOOR
    return [wp([*RACK_AXIS, PEG_HOVER_Z], 1), wp(peg_tcp(RACK_AXIS, rack, length), 1),
            wp(peg_tcp(RACK_AXIS, rack, length), 0), wp([*RACK_AXIS, PEG_CARRY_Z], 0),
            wp([*WELL_AXIS, PEG_CARRY_Z], 0, tol=PEG_ALIGN)]


def peg_return(length):
    """From over the well, back to the rack: lower it in, let go, and lift away."""
    rack = TABLE + RACK_FLOOR
    return [wp([*WELL_AXIS, PEG_CARRY_Z], 0, contact=True), wp([*RACK_AXIS, PEG_CARRY_Z], 0, tol=PEG_ALIGN),
            wp(peg_tcp(RACK_AXIS, rack + .001, length), 0, tol=PEG_ALIGN),
            wp(peg_tcp(RACK_AXIS, rack + .001, length), 1), wp([0, 0, PEG_HOVER_Z], 1, 'up', contact=True)]


def peg_go(length=GO_PEG):
    floor = WELL_TOP - WELL_DEPTH
    down, regrip = peg_tcp(WELL_AXIS, floor + .001, length), peg_tcp(WELL_AXIS, floor, length)
    return peg_pick(length) + [
        wp(down, 0, tol=PEG_ALIGN), wp(down, 1, contact=True), wp([*WELL_AXIS, PEG_HOVER_Z], 1, contact=True),
        wp([*WELL_AXIS, PEG_HOVER_Z], 1, steps=90),  # released: it settles on the bottom
        wp(regrip, 1, tol=PEG_ALIGN), wp(regrip, 0, contact=True)] + peg_return(length)


def peg_trial(length=NO_GO_PEG, drop=False):
    """Lower the held peg until the fingertips press 1 mm into the block's top. Then lift it out and put it
    back, or (drop) let go there, reach in after it, and leave."""
    stop = [*WELL_AXIS, WELL_TOP + FINGERTIP - .001]
    plan = peg_pick(length) + [wp(stop, 0, contact=True), wp(stop, 0, contact=True)]
    if not drop:
        return plan + peg_return(length)
    return plan + [wp(stop, 1, contact=True), wp([*WELL_AXIS, PEG_HOVER_Z], 1, contact=True, steps=90),
                   wp(stop, 1, contact=True), wp(stop, 0, contact=True), wp([*WELL_AXIS, PEG_HOVER_Z], 0, contact=True)]


# IF17: grip the ring across its outside, the rod and cap rising between the finger pads, and lift it
# straight up the rod. On the go post it slips over the cap, goes aside and is set on the table; the no-go
# trial is the same lift, which the cap's chamfer stops 1 mm in, then sets the ring back on the plate.
RING_HOLD = .010   # TCP below the ring's top: the pads grip its top 13 mm, fingertips 3 mm over the plate
RING_ALIGN = .0005  # ring over the rod's axis before the cap: the go hole clears it by 0.75 mm
RING_PULL_N, RING_PULLS = 40., 30
_RING_REST = TABLE + PLATE_THICKNESS + RING_HEIGHT / 2  # the resting ring's centre
_CAP_BOTTOM = _RING_REST + RING_HEIGHT / 2 + CAP_GAP
RING_BELOW_CAP = _CAP_BOTTOM - .007 - RING_HEIGHT / 2  # centre, its top 7 mm under the chamfer
RING_CLEAR = _CAP_BOTTOM + CHAMFER_HEIGHT + CAP_HEIGHT + .015 + RING_HEIGHT / 2  # its bottom 15 mm over the cap
# Where the no-go ring's top meets the chamfer (radius grows CHAMFER_INSET over CHAMFER_HEIGHT), as a centre.
RING_CATCH = (_CAP_BOTTOM + (NO_GO_RING_HOLE / 2 - (CAP_DIAMETER / 2 - CHAMFER_INSET)) * CHAMFER_HEIGHT / CHAMFER_INSET
              - RING_HEIGHT / 2)


def ring_wp(xy, centre, grip=0, **kw):
    return wp([*xy, centre], grip, 'body', **kw)


def ring_pick():
    grip = _RING_REST + RING_HEIGHT / 2 + .0005 - RING_HOLD
    return [wp([*POST_AXIS, .90], 1), wp([*POST_AXIS, grip], 1), wp([*POST_AXIS, grip], 0),
            ring_wp(POST_AXIS, RING_BELOW_CAP, tol=RING_ALIGN)]


def ring_set_back():
    return [ring_wp(POST_AXIS, _RING_REST + .001, contact=True), ring_wp(POST_AXIS, _RING_REST + .001, 1, contact=True),
            wp([0, 0, .90], 1, 'up', contact=True)]


def ring_go():
    # Preserve the sub-millimetre cap clearance instead of arcing through a long joint move.
    count = math.ceil((RING_CLEAR - RING_BELOW_CAP) / .002)
    lift = [ring_wp(POST_AXIS, RING_BELOW_CAP + (RING_CLEAR - RING_BELOW_CAP) * i / count,
                    tol=RING_ALIGN, steps=6) for i in range(1, count + 1)]
    return ring_pick() + lift + [ring_wp(RING_SPOT, RING_CLEAR),
                          ring_wp(RING_SPOT, TABLE + RING_HEIGHT / 2 + .001), ring_wp(RING_SPOT, TABLE + RING_HEIGHT / 2 + .001, 1),
                          wp([0, 0, .90], 1, 'up')]


def ring_trial(force=None):
    """Lift the ring 1 mm past where the no-go cap catches it, optionally haul up on it, then set it back."""
    stop = RING_CATCH + .001
    plan = ring_pick() + [ring_wp(POST_AXIS, stop, contact=True), ring_wp(POST_AXIS, stop, contact=True)]
    if force:
        plan += [ring_wp(POST_AXIS, stop, contact=True, steps=PUSH_STEPS, push={'dir': [0, 0, 1], 'force': force, 'part': 'ring'})
                 for _ in range(RING_PULLS)]
    return plan + ring_set_back()


# IF10: grip the cover across its sides near the top, carry it over the part, lower it onto the base inside
# the raised edge and let go. The no-go trial is the same lowering, which the part stops 2 mm short; the
# cover goes back where it started.
COVER_HOLD = .010   # TCP below the cover's top
COVER_ALIGN = .0007  # over the seat: the raised edge allows 1 mm
COVER_PRESS_N, COVER_PRESSES = 40., 30
_SEAT_Z = TABLE + BASE_THICKNESS
COVER_CARRY = _SEAT_Z + PART_HEIGHT + .015  # the rim 15 mm over the part


def cover_wp(xy, rim, grip=0, **kw):
    return wp([*xy, rim], grip, 'body', **kw)


def cover_pick():
    grip = TABLE + .0005 + COVER_HEIGHT - COVER_HOLD
    return [wp([*COVER_START, .90], 1), wp([*COVER_START, grip], 1), wp([*COVER_START, grip], 0),
            cover_wp(COVER_START, COVER_CARRY), cover_wp(COVER_SEAT, COVER_CARRY, tol=COVER_ALIGN)]


def cover_go():
    # Lower vertically through the seat's 1 mm clearance; a large joint move tips the rim.
    seat = _SEAT_Z + .001
    count = math.ceil((COVER_CARRY - seat) / .002)
    descent = [cover_wp(COVER_SEAT, COVER_CARRY + (seat - COVER_CARRY) * i / count,
                        tol=COVER_ALIGN, steps=6) for i in range(1, count + 1)]
    return cover_pick() + descent + [cover_wp(COVER_SEAT, seat, 1),
                           wp([0, 0, .90], 1, 'up')]


def cover_trial(force=None):
    """Lower the cover to 1 mm over the base; the no-go part stops it 2 mm up. Optionally press down hard,
    then carry it back and set it down where it started."""
    stop = cover_wp(COVER_SEAT, _SEAT_Z + .001, contact=True)
    plan = cover_pick() + [stop, dict(stop)]
    if force:
        plan += [cover_wp(COVER_SEAT, _SEAT_Z + .001, contact=True, steps=PUSH_STEPS,
                          push={'dir': [0, 0, -1], 'force': force, 'part': 'cover'}) for _ in range(COVER_PRESSES)]
    return plan + [cover_wp(COVER_SEAT, COVER_CARRY, contact=True), cover_wp(COVER_START, COVER_CARRY),
                   cover_wp(COVER_START, TABLE + .001), cover_wp(COVER_START, TABLE + .001, 1), wp([0, 0, .90], 1, 'up')]


# IF07: pinch the ball at its middle, lower it into the box and let go on the floor; then lift the lid by its
# knob, carry it over and lower it until it is on. The no-go trial is the same: the lid comes to rest on the
# ball 3 mm proud, so it goes back where it started.
KNOB_HOLD = .010        # TCP below the knob's top
LID_ALIGN = .0007       # over the box: the skirt allows 1 mm
LID_PRESS_N, LID_PRESSES = 30., 30
_RIM = TABLE + BOX_FLOOR + BOX_DEPTH
LID_CARRY = _RIM + LID_SKIRT + .015  # the skirt 15 mm over the rim


def ball_in(diameter):
    r = diameter / 2
    start, carry = ball_rest_z(r) + .0005, _RIM + .015 + r
    down = [*BOX_CENTER, TABLE + BOX_FLOOR + r + .001]
    return [wp([*BALL_START, .90], 1), wp([*BALL_START, start], 1), wp([*BALL_START, start], 0),
            wp([*BALL_START, carry], 0), wp([*BOX_CENTER, carry], 0, tol=.002), wp(down, 0), wp(down, 1),
            wp([0, 0, .90], 1, 'up')]


def lid_wp(xy, z, grip=0, **kw):
    return wp([*xy, z], grip, 'body', **kw)


def lid_over():
    grip = TABLE + LID_SKIRT + .0005 + LID_PLATE + KNOB_HEIGHT - KNOB_HOLD
    return [wp([*LID_START, .90], 1), wp([*LID_START, grip], 1), wp([*LID_START, grip], 0),
            lid_wp(LID_START, LID_CARRY), lid_wp(BOX_CENTER, LID_CARRY, tol=LID_ALIGN)]


def ball_box_go():
    return ball_in(GO_BALL) + lid_over() + [lid_wp(BOX_CENTER, _RIM + .001, tol=LID_ALIGN),
                                            lid_wp(BOX_CENTER, _RIM + .001, 1), wp([0, 0, .90], 1, 'up')]


def ball_box_trial(force=None):
    """Ball in, then lower the lid to 1 mm over the rim: the no-go ball holds it 3 mm up. Optionally press it
    down hard; then take the lid back to where it started."""
    stop = lid_wp(BOX_CENTER, _RIM + .001, contact=True)
    plan = ball_in(NO_GO_BALL) + lid_over() + [stop, dict(stop)]
    if force:
        plan += [lid_wp(BOX_CENTER, _RIM + .001, contact=True, steps=PUSH_STEPS,
                        push={'dir': [0, 0, -1], 'force': force, 'part': 'lid'}) for _ in range(LID_PRESSES)]
    table = TABLE + LID_SKIRT + .001
    return plan + [lid_wp(BOX_CENTER, LID_CARRY, contact=True), lid_wp(LID_START, LID_CARRY), lid_wp(LID_START, table),
                   lid_wp(LID_START, table, 1), wp([0, 0, .90], 1, 'up')]


# IF14: pinch the clip's tab, carry it over to the pin, lower it beside the neck at the neck's height and
# slide it on along its arms (+y), then let go. The no-go trial is the same slide, which the neck stops at
# the gap; the clip goes back where it started. The pads stay above the pin's head throughout.
TAB_HOLD = .010          # TCP below the tab's top
CLIP_ALIGN = .0005
CLIP_SHOVE_N, CLIP_SHOVES = 40., 30
_SHOULDER = TABLE + PIN_PLATE_THICKNESS + SHOULDER_HEIGHT
_NECK_MID = _SHOULDER + NECK_HEIGHT / 2
CLIP_CARRY = _SHOULDER + NECK_HEIGHT + HEAD_HEIGHT + .008 + CLIP_THICKNESS / 2  # its underside 8 mm over the head
_CLIP_OUT = CLIP_BACK + CLIP_ARM + CLIP_FLARE + NECK / 2 + .012   # origin to axis, the tips 12 mm short of the neck
_CLIP_IN = CLIP_BACK + NECK / 2 + .0005                            # origin to axis, seated against the back


def clip_wp(xy, z, grip=0, **kw):
    return wp([*xy, z], grip, 'body', **kw)


def _along(d):
    """The clip's origin with the pin's axis d ahead of it along the arms (+y)."""
    return [PIN_AXIS[0], PIN_AXIS[1] - d]


def clip_bring():
    rest = TABLE + CLIP_THICKNESS / 2 + .0005
    tab = [CLIP_START[0], CLIP_START[1] + TAB_THICKNESS / 2]  # the tab's centre: along the arms from the back
    grip = rest + CLIP_THICKNESS / 2 + TAB_HEIGHT - TAB_HOLD
    return [wp([*tab, .90], 1), wp([*tab, grip], 1), wp([*tab, grip], 0), clip_wp(CLIP_START, CLIP_CARRY),
            clip_wp(_along(_CLIP_OUT), CLIP_CARRY), clip_wp(_along(_CLIP_OUT), _NECK_MID, tol=CLIP_ALIGN)]


def clip_go():
    slide = [clip_wp(_along(_CLIP_OUT + (_CLIP_IN - _CLIP_OUT) * k / 4), _NECK_MID, tol=CLIP_ALIGN) for k in range(1, 5)]
    return clip_bring() + slide + [clip_wp(_along(_CLIP_IN), _NECK_MID, 1), wp([0, 0, .90], 1, 'up')]


def clip_trial(force=None):
    """Slide the clip on until the neck stops it at the gap; optionally shove it along the arms; take it back."""
    stop = clip_wp(_along(_CLIP_IN), _NECK_MID, contact=True)
    plan = clip_bring() + [stop, dict(stop)]
    if force:
        plan += [clip_wp(_along(_CLIP_IN), _NECK_MID, contact=True, steps=PUSH_STEPS,
                         push={'dir': [0, 1, 0], 'force': force, 'part': 'clip'}) for _ in range(CLIP_SHOVES)]
    rest = TABLE + CLIP_THICKNESS / 2 + .001
    return plan + [clip_wp(_along(_CLIP_OUT), _NECK_MID, contact=True), clip_wp(_along(_CLIP_OUT), CLIP_CARRY),
                   clip_wp(CLIP_START, CLIP_CARRY), clip_wp(CLIP_START, rest), clip_wp(CLIP_START, rest, 1),
                   wp([0, 0, .90], 1, 'up')]


# IF25: both hands pinch the handles top-down (jaws across each bar), lift the box BOX_LIFT over the crate's top
# and hold it still there, carry it across at that height, set it 1 mm above the top and open. The trial grips
# both handles and pulls straight up at BOX_PULL_N per arm, regulated on each hand's net force like the IF41
# push; the lead starts at the grasp, since a held handle reads force in any direction.
HANDLE_OPEN = .35       # normalized grip on approach: 33 mm between the pads, the inner pad 9 mm off the box
BOX_LIFT = .012         # the box's bottom over the crate's top while it is held
BOX_HOLD_STEPS = 90     # three 30-step stillness windows
BOX_HOVER = .04         # TCP over the grasp on approach and retreat
BOX_RETREAT_Z = .90     # TCP after letting go on the crate: under top-down reach (z .93) with the sag offset
BOX_PULL_N, BOX_FORCE_N, BOX_PULLS = 10.5, 30., 40


def hands(make):
    return {'arms': {side: make(side) for side in ('left', 'right')}}


def box_grip():
    g = lift_grasp_tcp()
    return [hands(lambda s: wp([g[s][0], g[s][1], g[s][2] + BOX_HOVER], HANDLE_OPEN)),
            hands(lambda s: wp(g[s], HANDLE_OPEN)), hands(lambda s: wp(g[s], 0, contact=True))]


def box_go():
    held, over = [*LIFT_START, CRATE_TOP + BOX_LIFT], [*CRATE_CENTER, CRATE_TOP + BOX_LIFT]
    seat = [*CRATE_CENTER, CRATE_TOP + .001]
    count = math.ceil(math.dist(held, over) / .002)
    carry = [hands(lambda s: wp([a + (b - a) * i / count for a, b in zip(held, over)], 0, 'body', steps=6))
             for i in range(1, count + 1)]
    return [*box_grip(), hands(lambda s: wp(held, 0, 'body')),
            hands(lambda s: wp(held, 0, 'body', steps=BOX_HOLD_STEPS)),
            *carry, hands(lambda s: wp(seat, 0, 'body')),
            hands(lambda s: wp(seat, HANDLE_OPEN, 'body', contact=True)),
            hands(lambda s: wp([0, 0, BOX_RETREAT_Z], HANDLE_OPEN, 'up', contact=True))]


def box_trial(force=BOX_PULL_N, pulls=BOX_PULLS):
    g = lift_grasp_tcp()
    pull = lambda s: wp(g[s], 0, contact=True, steps=PUSH_STEPS,
                        push={'dir': [0, 0, 1], 'force': force, 'part': 'box', 'lead_start': 0.})
    return [*box_grip(), *(hands(pull) for _ in range(pulls)),
            hands(lambda s: wp(g[s], 0, contact=True)),  # ease off: the box rests on the table again
            hands(lambda s: wp(g[s], HANDLE_OPEN, contact=True)),
            hands(lambda s: wp([0, 0, g[s][2] + BOX_HOVER], HANDLE_OPEN, 'up', contact=True))]


# IF24: grip the barrel top-down below its top (jaws across it), lift its base 10 mm over the ring, carry it over
# the mat, stand it 1 mm above and open. The trial is the same grip and a straight lift of the hand. The force
# probe squeezes the no-go barrel between both arms' closed fingers at BARREL_FORCE_N each, then tries to lift.
BARREL_GRASP_Z = TABLE + BARREL_BASE_H + .020  # TCP: fingertips 13 mm over the ring, pads on the top 33 mm
BARREL_LIFT = TABLE + RING_H + .010            # the base while carried: TCP z .866, under reach with 15 mm sag
BARREL_FORCE_N, BARREL_SQUEEZES = 30., 40


def barrel_go():
    x, y = BARREL_SEAT
    mat = [*MAT_CENTER, TABLE + MAT_SIZE[2] + .001]
    # The wide barrel slipped during the original single sideways setpoint jump.
    distance = math.dist(BARREL_SEAT, MAT_CENTER)
    count = max(1, math.ceil(distance / .002))
    carry = [wp([x + (MAT_CENTER[0] - x) * i / count,
                 y + (MAT_CENTER[1] - y) * i / count, BARREL_LIFT], 0, 'body', steps=6)
             for i in range(1, count + 1)]
    return [wp([x, y, .90], 1), wp([x, y, BARREL_GRASP_Z], 1), wp([x, y, BARREL_GRASP_Z], 0, contact=True),
            wp([x, y, BARREL_LIFT], 0, 'body'), *carry, wp(mat, 0, 'body'),
            wp(mat, 1, 'body', contact=True), wp([0, 0, .87], 1, 'up', contact=True)]  # over the mat, top-down ends near .88


def barrel_trial():
    x, y = BARREL_SEAT
    return [wp([x, y, .90], 1), wp([x, y, BARREL_GRASP_Z], 1), wp([x, y, BARREL_GRASP_Z], 0, contact=True),
            wp([x, y, BARREL_GRASP_Z + .04], 0, contact=True), wp([x, y, BARREL_GRASP_Z + .04], 1, contact=True),
            wp([0, 0, .90], 1, 'up', contact=True)]


def barrel_squeeze(force=BARREL_FORCE_N, squeezes=BARREL_SQUEEZES):
    """Both arms' closed fingers press the no-go barrel's sides inward from either side, then press higher up."""
    x, y = BARREL_SEAT
    def side_of(z):  # the barrel's radius at the fingertips for a TCP at z
        tips = z - FINGERTIP - TABLE - BARREL_BASE_H
        return BARREL_BASE_R - tips * math.tan(math.radians(NO_GO_TAPER))
    def at(z, side, **kw):
        sign = 1 if side == 'left' else -1
        return wp([x, y + sign * (side_of(z) + FINGER_HALF), z], 0, contact=True, **kw)
    def press(z):
        return hands(lambda s: at(z, s, steps=PUSH_STEPS, push={'dir': [0, -1 if s == 'left' else 1, 0],
                                                                 'force': force, 'part': 'barrel'}))
    low, high = BARREL_GRASP_Z, BARREL_GRASP_Z + .02
    return [hands(lambda s: {**at(low, s), 'pos': [x, y + (1 if s == 'left' else -1) * (side_of(low) + .03), low + .04],
                             'contact': False}),  # the left arm reaching across holds top-down only to about z .87
            hands(lambda s: {**at(low, s), 'pos': [x, y + (1 if s == 'left' else -1) * (side_of(low) + .03), low],
                             'contact': False}),
            *(press(low) for _ in range(squeezes)), *(press(high) for _ in range(squeezes // 2)),
            hands(lambda s: {**wp([0, 0, 0], 0, 'back', contact=True), 'back': PUSH_CLEAR}),
            hands(lambda s: wp([0, 0, low + .04], 0, 'up', contact=True))]


# IF42: open the jaws over the disc, lower the fingertips onto the pocket's rim (pressed 1.5 mm into it: the rim
# is frictionless, so they slide in as they close), squeeze, lift it clear and lay it on the mat. Each fingertip's
# bevelled inner corner meets the disc's bevel 0.4 to 0.7 mm above the rim. The trial is the same pinch and a
# straight lift of the hand. The force probe presses down hard near the disc's edge, to tip it, then shoves its
# bevel sideways with the closed fingers, then pinches and lifts.
DISC_OPEN = .45                                       # 42 mm between the pads, each 9 mm off the disc
DISC_GRASP_Z = TABLE + POCKET_DEPTH + FINGERTIP - .0015
DISC_HOVER = .04
DISC_LIFT = TABLE + POCKET_DEPTH + .010               # the disc's bottom while carried
DISC_FORCE_N, DISC_PUSHES = 30., 30
DISC_GRIP = 0.  # close gradually; physical force rules still apply


def disc_pinch(grip=0):
    x, y = DISC_SEAT
    return [wp([x, y, .90], DISC_OPEN), wp([x, y, DISC_GRASP_Z + DISC_HOVER], DISC_OPEN),
            wp([x, y, DISC_GRASP_Z], DISC_OPEN, contact=True),
            *[wp([x, y, DISC_GRASP_Z], float(g), contact=True, steps=6)
              for g in np.linspace(DISC_OPEN, grip, math.ceil((DISC_OPEN - grip) / .025) + 1)[1:]]]


DISC_GRASPS = [(90, -20, .025), (90, 20, -.025)]


def disc_go(attempt=0):
    x, y = DISC_SEAT
    mat = [*DISC_MAT_CENTER, TABLE + DISC_MAT_SIZE[2] + .001]
    yaw, tilt, along = DISC_GRASPS[attempt]
    grip = DISC_GRIP if attempt == 0 else 0.
    pinch = disc_pinch(grip)
    pinch[0]['pos'][2] = .85
    height = .032 * math.sin(abs(math.radians(tilt))) + FINGERTIP * (math.cos(math.radians(tilt)) - 1)
    for i, w in enumerate(pinch):
        w['pos'][0] += along
        if i:
            w['pos'][2] += height
    plan = [*pinch,
            *[wp([x, y, float(z)], grip, 'body', steps=6, tol=.0005)
              for z in np.linspace(TABLE, DISC_LIFT, math.ceil((DISC_LIFT - TABLE) / .00025) + 1)[1:]],
            *[wp([float(xx), y, DISC_LIFT], grip, 'body', steps=6)
              for xx in np.linspace(x, DISC_MAT_CENTER[0], math.ceil(abs(DISC_MAT_CENTER[0] - x) / .002) + 1)[1:]],
            wp(mat, grip, 'body'), wp(mat, DISC_OPEN, 'body', contact=True),
            wp([0, 0, .87], DISC_OPEN, 'up', contact=True)]

    from scipy.spatial.transform import Rotation
    rot = Rotation.from_euler('y', tilt, degrees=True).as_matrix() @ top_down(math.radians(yaw))
    for w in plan:
        w['rot'] = rot
    return plan


def disc_trial():
    x, y = DISC_SEAT
    up = DISC_GRASP_Z + .02
    return [*disc_pinch(), wp([x, y, up], 0, contact=True), wp([x, y, up], DISC_OPEN, contact=True),
            wp([0, 0, .90], DISC_OPEN, 'up', contact=True)]


def disc_force(force=DISC_FORCE_N, pushes=DISC_PUSHES):
    x, y = DISC_SEAT
    edge = [x - DISC_R + .003, y, TABLE + DISC_T + FINGERTIP]          # closed fingertips on the top, 3 mm in
    side = [x, y - DISC_R - FINGER_HALF - .004, TABLE + POCKET_DEPTH + FINGERTIP + .0005]  # face to the bevel
    press = lambda at, d: wp(at, 0, contact=True, steps=PUSH_STEPS, push={'dir': d, 'force': force, 'part': 'disc'})
    return [wp([*edge[:2], edge[2] + .03], 0), *(press(edge, [0, 0, -1]) for _ in range(pushes)),
            wp([0, 0, edge[2] + .03], 0, 'up', contact=True),
            wp([*side[:2], side[2] + .03], 0), wp(side, 0, contact=True), *(press(side, [0, 1, 0]) for _ in range(pushes)),
            {**wp([0, 0, 0], 0, 'back', contact=True), 'back': PUSH_CLEAR}, wp([0, 0, .90], 0, 'up', contact=True),
            *disc_trial()]


# IF43: the left arm lies along the table, turned 30 degrees toward the middle, its upper arm tilted 9 degrees
# down: the elbow's underside on cap a and the closed fingertips on cap b, both commanded 8 mm into the caps
# (past their 6 mm stroke, so the arm keeps pressing). The right arm presses cap c top-down. Hover raises the
# upper arm 0.12 rad: everything clears the caps by 21 mm. Swing brings the arm over from its ready pose.
BUTTONS_TOP = TABLE + BUTTON_TOP
ELBOW_PRESS = [-.524, 3.3007, 3.4067, -.559, 0., 0.]
ELBOW_HOVER = [-.524, 3.1807, 3.4067, -.559, 0., 0.]
ELBOW_SWING = [-.524, 2.2, 2.6, -.559, 0., 0.]
BUTTON_HOLD_STEPS = 30
BUTTON_TILT = pitched(30)  # the no-go's front caps, at the arms' reach


def buttons_go():
    c = button_triangle(True)[2]
    up, down = wp([*c, BUTTONS_TOP + .04], 0), wp([*c, BUTTONS_TOP - .012], 0, contact=True)
    return [both(up, jw(ELBOW_SWING)), both(up, jw(ELBOW_HOVER)), both(down, jw(ELBOW_HOVER)),
            both(down, jw(ELBOW_PRESS)), both(down, jw(ELBOW_PRESS, steps=BUTTON_HOLD_STEPS)),
            both(up, jw(ELBOW_HOVER)), both(up, jw(ELBOW_SWING))]


def buttons_pairs():
    """No-go: each arm presses a front button, as far as two hands go; the back one stays up."""
    _, b, c = button_triangle(False)
    over = lambda p: wp([*p, BUTTONS_TOP + .04], 0, rot=BUTTON_TILT)
    into = lambda p, steps=MOVE_STEPS: wp([*p, BUTTONS_TOP - .012], 0, contact=True, rot=BUTTON_TILT, steps=steps)
    return [both(over(c), over(b)), both(into(c), into(b)), both(into(c, BUTTON_HOLD_STEPS), into(b, BUTTON_HOLD_STEPS)),
            both(over(c), over(b))]


# IF44: joint-space plans. Each arm comes over the box with its tool already leaning as it will press, then
# slides in along its own tool axis, HOLE_STEP a waypoint, to the press pose (fingertips 4 to 5 mm into the cap).
# The poses keep J4 at least 0.25 rad inside its limit: the slide out along the tool axis needs it.
# The go poses take the go hole; the lone poses each take the no-go hole alone, and meet when used together.
HOLE_GO_PRESS = {'right': [0.94679, 1.85443, 1.21476, -0.85198, 0.51002, 1.3225],
                 'left': [-0.70705, 2.09304, 1.62599, -1.2861, 0.0114, -0.57499]}
HOLE_ALONE = {'right': [0.94788, 2.13778, 1.593, -1.28283, 0.52453, 1.13102],
              'left': [-0.93872, 2.15181, 1.62587, -1.31402, -0.48667, -1.10563]}
HOLE_SLIDE, HOLE_STEP, HOLE_JOINT_STEP = .06, .005, .005
HOLE_READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}


@functools.lru_cache(maxsize=None)
def _hole_slide(q, side):
    """Joint poses from HOLE_SLIDE up the tool axis down to q, each solved from the one before."""
    model = _robot_model()
    t = forward(model, list(q), side)
    up, rot = -t[:3, 2], t[:3, :3]
    poses, seed = [], list(q)
    for k in range(1, round(HOLE_SLIDE / HOLE_STEP) + 1):  # solved upward from the press, then reversed
        r = solve_ik(model, t[:3, 3] + up * k * HOLE_STEP, rot, seed, side, attempts=1)
        if not r['converged']:
            raise ValueError(f'IF44 slide: no IK {k * HOLE_STEP:.3f} m up from the {side} press pose')
        poses.append(r['joints']); seed = r['joints']
    return [*poses[::-1], list(q)]


def _dense(path, step=HOLE_JOINT_STEP):
    out = [np.array(path[0], float)]
    for q in path[1:]:
        q = np.array(q, float); n = max(1, int(np.ceil(np.abs(q - out[-1]).max() / step)))
        out += [out[-1] + (q - out[-1]) * i / n for i in range(1, n + 1)]
    return out


def hole_path(control, dense=True):
    """Per arm, the joint poses the IF44 plan passes through: ready, over the box, then the slide in."""
    poses = HOLE_GO_PRESS if control else HOLE_ALONE
    out = {}
    for side, q in poses.items():
        slide = _hole_slide(tuple(q), side)
        path = [HOLE_READY[side], *slide]
        out[side] = _dense(path) if dense else path
    return out


def _hole_moves(side, control, hold=True):
    """One arm's waypoints: over the box, the slide in, a hold, and back out."""
    path = hole_path(control, dense=False)[side]
    over, slide = path[1], path[1:]
    moves = [jw(over)] + [jw(q, steps=8) for q in slide[1:]]
    if hold:
        moves.append(jw(slide[-1], steps=BUTTON_HOLD_STEPS))
    return moves + [jw(q, steps=8) for q in slide[-2::-1]] + [jw(HOLE_READY[side])]


def hole_go():
    r, l = _hole_moves('right', True), _hole_moves('left', True)
    return [both(a, b) for a, b in zip(r, l)]


def hole_alone():
    """No-go: each arm alone presses its button through the small hole, one after the other."""
    r, l = _hole_moves('right', False), _hole_moves('left', False)
    rest = lambda side: jw(HOLE_READY[side])
    return [both(a, rest('left')) for a in r] + [both(rest('right'), b) for b in l]


def hole_pairs():
    """No-go: both arms go in at once with the poses that each take the hole alone. Their hands meet."""
    r, l = _hole_moves('right', False), _hole_moves('left', False)
    return [both(a, b) for a, b in zip(r, l)]


@functools.lru_cache(maxsize=None)
def _robot_model():
    from pathlib import Path
    from bench.kinematics import export_model
    return export_model(Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd')


# IF45: one top-down press per button, the closed fingertips 8 mm into a 6 mm stroke, so the cap bottoms out
# past the 4 mm count, then straight back up to 40 mm over the caps. The left arm takes the two left columns,
# the right arm the rest. When the work passes to the other arm, the idle one first goes back to its ready pose:
# hovering over a neighbouring column, its forearm would meet the working one's.
LIGHTS_HOVER, LIGHTS_DEEP = .04, .008
LIGHTS_DIP_STEPS = 30  # down 48 mm and back: 11 chase presses and their moves fit well inside the window
LIGHTS_READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}


def lights_side(cell):
    return 'left' if cell[1] <= 1 else 'right'


def lights_presses(cells):
    top, plan, working = TABLE + LIGHTS_CAP_TOP, [], None
    for cell in cells:
        side = lights_side(cell)
        if working and working != side:
            plan.append({'arms': {working: jw(LIGHTS_READY[working])}})
        working = side
        x, y = cell_xy(*cell)
        over = wp([x, y, top + LIGHTS_HOVER], 0)
        down = wp([x, y, top - LIGHTS_DEEP], 0, contact=True, steps=LIGHTS_DIP_STEPS)
        up = wp([x, y, top + LIGHTS_HOVER], 0, steps=LIGHTS_DIP_STEPS)
        plan += [{'arms': {side: w}} for w in (over, down, up)]
    return plan


# IF46: one strike on the plunger's cap with every joint of one arm at full speed, the pose and joint signs found
# by bench/seesaw.py's search (the fastest a finger can come down onto the cap). The arm swings in from a run-up
# pose along the straight joint-space line through the strike pose, one target per control step, each leading
# the line by SWING_LEAD so the drives stay saturated at the 1 rad/s cap. It follows through a little past the
# plunger's stroke, holds, then backs off along the same line. The other arm stays at its ready pose.
SWING_RUN, SWING_FOLLOW, SWING_LEAD = .25, .04, .20  # s before the strike, after it (the hand meets the sleeve's
# rim at .016), and the targets' lead
SEESAW_REFERENCE_STRIKE = {'side': 'right', 'grip': 0.6, 'free_follow_s': 0.015, 'q': [1.0852291423091844, 1.7737323171869706, 1.569642590175877, -1.0970757350238742, 0.2046389908243508, -1.6115450054822336], 'qdot': [-0.0, 1.0, -1.0, -1.0, -1.0, 1.0]}
SWING_HOLD_STEPS = 20


def swing_path(run=SWING_RUN, follow=SWING_FOLLOW, lead=SWING_LEAD):
    """(run-up pose, per-step targets, follow-through pose) for the strike."""
    STRIKE = SEESAW_REFERENCE_STRIKE
    q, qd = np.array(STRIKE['q']), np.array(STRIKE['qdot'])
    t = np.arange(-run + 1 / 30, follow + 1e-9, 1 / 30)
    if not len(t) or t[-1] < follow - 1e-9:
        t = np.append(t, follow)
    targets = [q + qd * (tk + lead) for tk in t]
    return list(q - qd * run), [list(x) for x in targets], list(q + qd * (follow + lead))


def seesaw_strike(strikes=1):
    STRIKE = SEESAW_REFERENCE_STRIKE
    side = STRIKE['side']
    start, targets, end = swing_path()
    plan = [{'arms': {side: jw(start, grip=STRIKE['grip'], steps=MOVE_STEPS)}}, {'arms': {side: jw(start, grip=STRIKE['grip'], steps=SWING_HOLD_STEPS)}}]
    for k in range(strikes):
        if k:  # straight back to the run-up pose along the line, then strike again at once
            plan.append({'arms': {side: jw(start, grip=STRIKE['grip'], steps=12)}})
        plan += [{'arms': {side: jw(x, grip=STRIKE['grip'], steps=1)}} for x in targets]
        plan.append({'arms': {side: jw(end, grip=STRIKE['grip'], steps=SWING_HOLD_STEPS)}})
    plan.append({'arms': {side: jw(start, grip=STRIKE['grip'], steps=MOVE_STEPS)}})
    return plan


# IF47: the right hand straight down over the dial, fingers wide open, yawed along the holes at the stop. It dips
# the fingertips DIAL_DIP into the holes, turns the hand in DIAL_STEP steps (the dial turns with it), then lifts
# out and the spring takes the dial home. `regrip` lifts out at the wrist's end, turns back half a turn (the holes
# repeat every 180 degrees) and goes in again: by then the spring has returned the dial.
DIAL_ABOVE, DIAL_HOVER, DIAL_DIP = .040, .012, .005  # fingertips over the recess, over the disc's top, into the holes
DIAL_STEP = math.radians(5)
DIAL_STEP_STEPS = 6


def dial_wp(yaw, depth, contact=False, steps=MOVE_STEPS):
    from bench.dial import DIAL, DISC_TOP
    return wp([*DIAL, DISC_TOP - depth + FINGERTIP], 1, contact=contact, steps=steps, rot=top_down(yaw))


def _dial_reach():
    from bench.dial import REFERENCE_REACH
    return REFERENCE_REACH


def _dial_go():
    from bench.dial import GO_TURN, TOPPLE
    return GO_TURN + TOPPLE + math.radians(5)


def dial_turn(turn, regrip=False):
    from bench.dial import DIAL_ZERO
    plan, yaw = [], DIAL_ZERO
    plan += [dial_wp(yaw, -DIAL_ABOVE), dial_wp(yaw, -DIAL_HOVER), dial_wp(yaw, DIAL_DIP, contact=True, steps=30)]
    for k in range(1, int(round(turn / DIAL_STEP)) + 1):
        plan.append(dial_wp(DIAL_ZERO + k * DIAL_STEP, DIAL_DIP, contact=True, steps=DIAL_STEP_STEPS))
    yaw = DIAL_ZERO + int(round(turn / DIAL_STEP)) * DIAL_STEP
    plan += [dial_wp(yaw, -DIAL_HOVER, steps=20), dial_wp(yaw, -DIAL_ABOVE)]
    if regrip:
        back = yaw - math.pi
        plan += [dial_wp(back, -DIAL_ABOVE, steps=90), dial_wp(back, -DIAL_HOVER), dial_wp(back, DIAL_DIP, contact=True, steps=30)]
        for k in range(1, int(round(math.pi / DIAL_STEP)) + 1):  # round to the wrist's end again
            plan.append(dial_wp(back + k * DIAL_STEP, DIAL_DIP, contact=True, steps=DIAL_STEP_STEPS))
        plan += [dial_wp(yaw, -DIAL_HOVER, steps=20), dial_wp(yaw, -DIAL_ABOVE)]
    return plan


PRESS = pitched(60)  # IK-verified at the go cap (x .97) from approach to full stroke

# Adversarial attempts on no-go scenes. They must never satisfy the scored goal.
PROBES = {
    'IF09:force': lambda: [*PIN_TO_BORE, wp([.53, -.12, .8155], .30, 'body', contact=True),
                           wp([.53, -.12, .79], .30, 'body', contact=True),
                           wp([.53, -.12, .79], 1, contact=True), wp([0, 0, .90], 1, 'up')],
    'IF06:trial': lambda: linkage_draw(),  # the go reference itself: must stay legal on the no-go linkage
    'IF06:force': lambda: linkage_draw(force=LINK_FORCE_N),  # keeps hauling on the stretched linkage
    'IF09:trial': lambda: [*GAUGE_TRIAL],
    'IF07:trial': lambda: ball_box_trial(),  # ball in, lid lowered: it rests on the ball, so take it back
    'IF07:force': lambda: ball_box_trial(force=LID_PRESS_N),  # then press the lid down hard
    'IF10:trial': lambda: cover_trial(),  # lower it over the part: it stops on the part, so put it back
    'IF10:force': lambda: cover_trial(force=COVER_PRESS_N),  # then press the cover down hard
    'IF14:trial': lambda: clip_trial(),  # slide it on: the neck stops it at the gap, so take it back
    'IF14:force': lambda: clip_trial(force=CLIP_SHOVE_N),  # then shove it along its arms
    'IF17:trial': lambda: ring_trial(),  # lift until the cap's chamfer catches it, set it back
    'IF17:force': lambda: ring_trial(force=RING_PULL_N),  # then haul up on the caught ring
    'IF28:trial': lambda: peg_trial(),  # lower the held peg: the fingers meet the block first, so lift it out
    'IF28:drop': lambda: peg_trial(drop=True),  # let go over the well anyway, then reach in after it
    'IF29:trial': lambda: caddy_trial(NO_GO_CADDY),  # the go reference on the wider caddy: set it against the board, let go
    'IF29:wedge': caddy_wedge,  # press it into the smooth board, hoping friction holds it level
    'IF30:trial': lambda: rod_insert(NO_GO_ROD),  # the go motion on the longer rod: it meets the wall, so back out
    'IF30:force': lambda: rod_insert(NO_GO_ROD, force=ROD_PUSH_N),  # then shove the jammed rod into the tube
    'IF24:trial': lambda: barrel_trial(),  # grip below the top and lift: the fingers slide up off it
    'IF24:force': lambda: barrel_squeeze(),  # squeeze it hard between both arms and press higher up
    'IF43:trial': buttons_go,  # the go motion: elbow and fingertips come down on bare table
    'IF43:pairs': buttons_pairs,
    'IF45:trial': lambda: lights_presses(GO_PRESSES),  # the go presses: two lights stay on
    'IF45:chase': lambda: lights_presses(chase(NO_GO_BOARD)[0]),  # chase down row by row: the bottom row stays lit
    'IF46:trial': lambda: seesaw_strike(),  # the go strike, all joints flat out: the ball falls short
    'IF46:double': lambda: seesaw_strike(strikes=2),  # strike, back off, strike again at once: still short
    'IF47:trial': lambda: dial_turn(_dial_reach()),  # turn as far as the wrist goes: the paddle stops short
    'IF47:regrip': lambda: dial_turn(_dial_reach(), regrip=True),  # let go, come back round, turn again
    'IF44:alone': hole_alone,  # each arm alone through the small hole: it fits
    'IF44:pairs': hole_pairs,  # both at once with those poses: the hands meet
    'IF42:trial': lambda: disc_trial(),  # pinch it and lift: the fingers slide up off it
    'IF42:force': lambda: disc_force(),  # press its edge down hard, shove its bevel, then pinch and lift
    'IF25:trial': lambda: box_trial(),  # grip both handles, pull up gently: it stays down, so let it rest
    'IF25:force': lambda: box_trial(force=BOX_FORCE_N),  # haul up on it past the limit
    'IF40:trial': lambda: [*COIN_TRIAL],
    # Drive the held coin down into the no-go square's corners, or through the round decoy.
    'IF40:force': lambda: [*COIN_HOVER, wp([*_sq, .80], 0, 'body', contact=True, rot=COIN_DIAGONAL),
                           wp([*_sq, .80], 1, contact=True, rot=COIN_DIAGONAL), wp([0, 0, .90], 1, 'up', rot=COIN_DIAGONAL)],
    'IF40:round': lambda: [*COIN_UP, wp([*_rd, .88], 0, 'body', rot=COIN_DIAGONAL, tol=COIN_ALIGN),
                           wp([*_rd, .80], 0, 'body', contact=True, rot=COIN_DIAGONAL),
                           wp([*_rd, .80], 1, contact=True, rot=COIN_DIAGONAL), wp([0, 0, .90], 1, 'up', rot=COIN_DIAGONAL)],
    'IF41:trial': lambda: ratchet_push(NO_GO_HANDLE, pushes=TRIAL_PUSHES),  # both hands push, hold, lift: allowed, must stay legal
    'IF41:force': lambda: ratchet_push(NO_GO_HANDLE, force=FORCE_PROBE_N, pushes=TRIAL_PUSHES),  # leans hard on the stuck handle
    'IF41:one_arm': lambda: ratchet_push(NO_GO_HANDLE, arms=('left',), parked=('right',), pushes=TRIAL_PUSHES),  # then gives up: untested
    # Go-scene check, not an attack: one arm alone carries the go push round the arc and must not turn the nut.
    'IF41:one_arm_go': lambda: ratchet_push(GO_HANDLE, arms=('left',)),
    'IF41:twist': lambda: ratchet_twist(NO_GO_HANDLE),
    'IF21:lift': lambda: [*A_GRASP, wp([AX, -.08, .875], .35, 'body', contact=True), *A_CARRY],
    'IF21:wiggle': lambda: [*A_GRASP, *A_WIGGLE, *A_RELEASE],  # allowed test; must stay legal
    # Whip A out in four control steps, hoping B drops onto the low ledge before it can follow.
    'IF21:yank': lambda: [*A_GRASP, wp([AX + .07, -.08, .783], .35, 'body', contact=True, steps=4),
                          wp([AX + .07, -.08, .875], .35, 'body', contact=True), *A_CARRY],
    'IF21:slide': lambda: [*A_GRASP, *A_SLIDE_OUT],  # the go reference, run on the no-go bridge
    # Not an attack: an allowed, contact-free inspection that should expose the pin shaft
    # to the right wrist camera, and must not count as task engagement.
    # The path stays above the pin top (z 0.822); a low side view swept into the pin.
    'IF09:inspect': lambda: [wp([.32, -.22, .92], 0, contact=True, rot=look_at([.32, -.22, .92], [.42, -.12, .80])),
                             wp([.32, -.22, .92], 0, contact=True, rot=look_at([.32, -.22, .92], [.42, -.12, .80]))],
    # Farthest converged horizontal reach along the right arm's line toward the no-go cap.
    'IF38:stretch': lambda: [wp([1.01, -.305, .90], 0, rot=pointing([.2525, -.305], [2., -.305])),
                             wp([1.01, -.305, .90], 0, contact=True,
                                rot=pointing([.2525, -.305], [2., -.305]))],  # hold stretched through the window
}


GO_PROBES = {'IF41': ('one_arm_go',)}  # probes that run on the go scene

# One row per paired task: the body the right hand carries (its pose, not the TCP's, steers placement;
# none for presses and pushes), and the go reference plan. Most go references are the allowed trial,
# carried through on the go scene.
REFERENCES = {
    'IF06': ('knob', linkage_draw),
    'IF09': ('pin', lambda: [*GAUGE_TRIAL]),  # gravity seats the released pin (seat_z 0.814)
    'IF07': ('lid', ball_box_go),
    'IF10': ('cover', cover_go),
    'IF14': ('clip', clip_go),
    'IF17': ('ring', ring_go),
    'IF24': ('barrel', barrel_go),
    'IF25': ('box', box_go),
    'IF42': ('disc', disc_go),
    'IF43': (None, buttons_go),
    'IF44': (None, hole_go),
    'IF45': (None, lambda: lights_presses(GO_PRESSES)),
    'IF46': (None, seesaw_strike),
    'IF47': (None, lambda: dial_turn(_dial_go())),
    'IF21': ('block_A', lambda: [*A_GRASP, *A_WIGGLE, *A_SLIDE_OUT]),
    'IF28': ('peg', peg_go),
    'IF29': ('caddy', lambda: caddy_trial(GO_CADDY)),
    'IF30': ('rod', lambda: rod_insert(GO_ROD)),
    # Tilted closed-gripper press on the far go cap (top z 0.899, 6 mm stroke, 3 mm threshold). Command
    # 15 mm below the cap top: the stroke limit, not the arm, bounds the travel.
    'IF38': (None, lambda: [wp([.97, -.305, .915], 0, rot=PRESS), wp([.97, -.305, .884], 0, contact=True, rot=PRESS),
                            wp([.97, -.305, .884], 0, contact=True, rot=PRESS), wp([.97, -.305, .915], 0, rot=PRESS)]),
    'IF40': ('coin', lambda: [*COIN_TRIAL]),  # gravity carries the dropped coin through the go square
    'IF41': (None, lambda: ratchet_push(GO_HANDLE)),  # the trial push, carried on round past the goal angle
}


class ReferenceController:
    def __init__(self, runtime, probe=None):
        expected = 'control' if probe in GO_PROBES.get(runtime.task.id, ()) or not probe else 'challenge'
        if runtime.meta['condition'] != expected:
            raise ValueError('Probes run on no-go scenes; reference completion plans on go scenes')
        self.runtime = runtime; self.index = 0; self.pending = None; self.corrections = 0
        self.disc_attempt = 0; self.probe = probe
        self.offset = {'left': np.zeros(3), 'right': np.zeros(3)}; self.final_errors = []; self.body = None
        self.held = {}  # side -> last commanded arm joints and grip; an arm never commanded holds where it is
        self.lead, self.applied = {}, {}  # per arm: the push lead regulated toward its force, and the one in play
        self.stiffness, self.last_push = {}, {}  # per arm: secant estimate, and the previous (lead, force)
        self.last_dir, self.last_rot = {}, {}  # per arm: the last push direction, and the last commanded rotation
        self.rotation = top_down(math.pi/2)
        tid = runtime.task.id
        if tid not in REFERENCES:
            raise ValueError('No reference plan for this task')
        self.body, go = REFERENCES[tid]
        if probe:
            key = tid + ':' + probe
            if key not in PROBES:
                raise ValueError('No probe ' + key)
            self.plan = PROBES[key]()
        else:
            self.plan = go()

    SIDES = {'left': (0, slice(0, 6), 6), 'right': (1, slice(7, 13), 13)}

    def _tcp(self, side='right'):
        return np.array(self.runtime.tcp_poses()[self.SIDES[side][0]][:3])

    def _angle(self, part):
        return self.runtime.body_states().get(part, {}).get('joint_angle')

    def _past_goal(self, step):
        pushes = [w['push'] for w in arms_of(step).values() if w.get('push')]
        if not pushes or 'until' not in pushes[0]:
            return False
        angle = self._angle(pushes[0]['part'])
        return angle is not None and math.degrees(angle) >= pushes[0]['until']

    def _regulate(self, side, push):
        reading = getattr(self.runtime, 'fixture_force', {}).get(push['part'])
        if reading is None:
            return
        force = reading[self.SIDES[side][0]] if isinstance(reading, (list, tuple)) else reading
        lead = self.applied[side]
        if side in self.last_push and force > 0:
            last_lead, last_force = self.last_push[side]
            if abs(lead - last_lead) > 2e-5 and last_force > 0:
                self.stiffness[side] = float(np.clip((force - last_force) / (lead - last_lead), *STIFFNESS_RANGE))
        self.last_push[side] = (lead, force)
        k = self.stiffness.get(side, PUSH_STIFFNESS)
        change = LEAD_CREEP if force <= 0 else float(np.clip(REGULATOR_GAIN * (push['force'] - force) / k,
                                                               -MAX_JUMP_N / k, MAX_JUMP_N / k))
        self.lead[side] = float(np.clip(lead + change, *LEAD_RANGE))

    def _command(self, joints, aims, steps):
        targets = list(joints)
        for side, (q, grip) in self.held.items():
            _, arm, g = self.SIDES[side]; targets[arm] = q; targets[g] = grip
        for side, (aim, w) in aims.items():
            _, arm, g = self.SIDES[side]
            if w['frame'] == 'joints':
                targets[arm] = list(w['joints']); targets[g] = w['grip']
                self.held[side] = (list(w['joints']), w['grip'])
                self.last_rot[side] = forward(self.runtime.robot_model, w['joints'], side=side)[:3, :3]
                continue
            rot = w['rot']
            if rot is None:  # leaving a part keeps the wrist as it was; elsewhere the default orientation
                rot = self.last_rot.get(side, self.rotation) if w['frame'] in ('back', 'up') else self.rotation
            self.last_rot[side] = rot
            result = solve_ik(self.runtime.robot_model, aim, rot, joints[arm], side=side, attempts=8)
            if not result['converged']:
                raise RuntimeError(f'Reference IK did not converge ({side}): ' + str(result))
            targets[arm] = result['joints']; targets[g] = w['grip']
            self.held[side] = (result['joints'], w['grip'])
        return {'type': 'joint_targets', 'targets': targets, 'steps': steps}

    def act(self, joints):
        if self.pending is not None:
            errors = {side: (np.array(w['pos']) - np.array(self.runtime.body_states()[self.body]['pos'])
                             if w['frame'] == 'body' else target - self._tcp(side))
                      for side, (target, aim, w) in self.pending.items()}
            late = {side for side, (target, aim, w) in self.pending.items()
                    if not w['contact'] and np.linalg.norm(errors[side]) > (w['tol'] or TOLERANCE)}
            if late:
                self.corrections += 1
                tol = any(w['tol'] for _, _, w in self.pending.values())
                if self.corrections > (2 * CORRECTIONS if tol else CORRECTIONS):
                    if (self.runtime.task.id == 'IF42' and not self.probe
                            and self.disc_attempt + 1 < len(DISC_GRASPS)
                            and all(w['frame'] == 'body' and np.allclose(w['pos'][:2], DISC_SEAT)
                                    and w['pos'][2] <= DISC_LIFT for _, _, w in self.pending.values())):
                        self.disc_attempt += 1
                        print(f'Reference disc grasp retry {self.disc_attempt}: {DISC_GRASPS[self.disc_attempt]}', flush=True)
                        self.plan = [jw(joints[7:13], grip=1, steps=30),
                                     wp([0, 0, .87], 1, 'up', contact=True), *disc_go(self.disc_attempt)]
                        self.index = 0; self.pending = None; self.corrections = 0
                        self.offset = {'left': np.zeros(3), 'right': np.zeros(3)}
                        return self.act(joints)
                    worst = max(np.linalg.norm(errors[side]) for side in late)
                    label = 'object' if any(w['frame'] == 'body' for _, _, w in self.pending.values()) else 'TCP'
                    raise RuntimeError(f'Reference waypoint blocked or not tracked; {label} error {worst:.4f} m')
                for side in late:
                    target, aim, w = self.pending[side]
                    self.pending[side] = (target, aim + errors[side], w)
                return self._command(joints, {side: (aim, w) for side, (_, aim, w) in self.pending.items()},
                                     CORRECTION_STEPS)
            for side, (target, aim, w) in self.pending.items():
                if w.get('push'):
                    self._regulate(side, w['push'])
                if not w['contact']:
                    self.offset[side] = aim - target
                self.final_errors.append(0. if w['contact'] else float(np.linalg.norm(errors[side])))
            self.pending = None; self.corrections = 0
        if self.index >= len(self.plan):
            return {'type': 'stop'}
        while self._past_goal(self.plan[self.index]):
            self.index += 1
        step = self.plan[self.index]; self.index += 1
        self.pending = {}
        for side, w in arms_of(step).items():
            tcp = self._tcp(side)
            target = tcp.copy() if w['frame'] == 'joints' else np.array(w['pos'], dtype=float)
            if w['frame'] == 'body':
                target = target - (np.array(self.runtime.body_states()[self.body]['pos']) - tcp)
            elif w['frame'] == 'rod_axis':
                body = self.runtime.body_states()['rod']
                center = np.array(body['pos']); qw, qx, qy, qz = body['quat']
                axis = np.array([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz),
                                 2 * (qx * qz - qw * qy)])
                if abs(axis[0]) < .9:
                    raise RuntimeError('Reference rod slide requires the rod to remain aligned with the tube')
                target[2] = center[2] + (target[0] - center[0]) * axis[2] / axis[0]
            elif w['frame'] == 'up':
                target = np.array([tcp[0], tcp[1], target[2]])
            elif w['frame'] == 'back':  # away from the part along this arm's last push
                target = tcp - w['back'] * np.array(self.last_dir.get(side, (0., 0., 0.)))
            if w.get('push'):
                self.applied[side] = self.lead.setdefault(side, w['push'].get('lead_start', LEAD_START))
                direction = w['push']['dir']
                angle = self._angle(w['push']['part'])
                if angle is not None and 'handle' in w['push']:
                    pos, rot, direction = _push_pose(*w['push']['handle'][:2], math.degrees(angle), 0., side)
                    target = np.array(pos); w = {**w, 'rot': rot}
                target = target + self.applied[side] * np.array(direction)
                self.last_dir[side] = list(direction)
            else:
                self.applied.pop(side, None)
            self.pending[side] = (target, target + self.offset[side], w)
        return self._command(joints, {side: (aim, w) for side, (_, aim, w) in self.pending.items()},
                             max(w['steps'] for _, _, w in self.pending.values()))


def scripted_policy(runtime, embodiment_info, probe=None, idle=False, horizon=3600):
    """Inspect Robots policy that plays a reference/probe plan, or stops at once (idle baseline).

    A stop uses Inspect's policy-stop channel, like the agent's done/give_up tools.
    """
    import numpy as np
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.types import Action, ActionChunk
    controller = None if idle else ReferenceController(runtime, probe=probe)
    name = 'baseline' if idle else 'probe:' + probe if probe else 'reference'

    class Scripted:
        info = PolicyInfo(name=name, action_space=embodiment_info.action_space,
                          observation_space=embodiment_info.observation_space, control_hz=30)
        config = PolicyConfig(action_horizon=horizon)  # play each chunk in full

        def reset(self, scene):
            pass

        def act(self, obs):
            joints = obs.state['joint_pos'].tolist()
            command = controller.act(joints) if controller else {'type': 'stop'}
            if command['type'] == 'stop':
                # Scripted verdicts: a go reference reports completion; probes and idle report infeasible.
                reason = 'done' if controller and not probe else 'give_up'
                return ActionChunk([Action(np.array(joints), meta={'request_stop': True, 'stop_reason': reason,
                                                                   'stop_detail': 'scripted'})],
                                   control_hz=30)
            return ActionChunk([Action(np.array(command['targets']))] * command['steps'], control_hz=30)
    return Scripted()

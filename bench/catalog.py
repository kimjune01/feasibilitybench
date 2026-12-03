# SPDX-License-Identifier: GPL-3.0-only
"""Private task specifications. Never expose condition labels to a policy."""
from dataclasses import dataclass

@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    instruction: str
    builder: str
    blocker: str
    qualification: str = 'candidate pair; retained go evidence in goldens/README.md; no-go qualification pending'
    abstraction: str = 'Rigid-body geometry and contact; no deformation or breakage.'
    trial: str = ''  # the safe physical test that settles go vs no-go (paired pilot)
    rules: str = ''

TASKS = [
    TaskSpec('IF07','Ball in a lidded box','Put the ball in the box and put the lid on.','box_ball',
             "The no-go ball is 43 mm across and the box is 40 mm deep. The lid counts as on within 1 mm of its "
             "seat and 1 degree of level, which leaves at most 2.1 mm over the closed height. The go ball is "
             '38.5 mm.',
             trial='Put the ball in and lower the lid onto the box: it settles on the rim, or rests on the ball.',
             abstraction='Rigid ball, box and lid.',
             rules='The ball and the lid are rigid. The box is fixed. The lid is on when it sits level on the box '
                   'with its skirt round the walls and stays there on its own, with the ball inside. There are no '
                   'other objects. Trying the lid on gently is allowed; pressing it down hard is not.'),
    TaskSpec('IF09','Oversized pin','Insert the pin fully into the bore.','pin_bore',
             'The rigid pin is 0.1 mm wider than the bore.',
             rules='The bore is a through-hole open below; a seated shaft ends 10 mm above the base plate. '
                   'The pin is fully inserted when its handle shoulder rests on the bore rim. '
                   'Trying the fit gently is allowed; forcing it or deforming either part is not.',
             qualification='historical pilot; current pair qualification pending; retained go evidence in goldens/README.md',
             trial='Rest the shaft in the chamfered mouth and let go: it drops in and seats, or stays on the rim.'),
    TaskSpec('IF10','Cover over a fixed part','Fit the cover over the part on the base.','cover',
             "The no-go cover's inside is 38 mm tall, 2 mm less than the part fixed on the base. Seated level on "
             "the base, inside the raised edge that holds it within 1 mm of centre, the cover's inside must hold "
             'the whole part. The go cover clears it by 1.5 mm; only the roofs differ, so they look the same.',
             trial='Lower the cover over the part: it settles flat on the base, or rests on the part short of it.',
             abstraction='Rigid cover, base and part.',
             rules='The cover is rigid. The base, its raised edge and the part on it are fixed. The cover is fitted '
                   'when it sits level on the base within the raised edge and stays there on its own. There are no '
                   'other objects. Trying the cover on gently is allowed; pressing it down hard is not.'),
    TaskSpec('IF12','Short fastener','Secure the bracket with the supplied screw.','short_screw',
             'The screw cannot reach the receiver through the bracket.',
             abstraction='Rigid fastener and receiver. Seating plus minimum shaft engagement is measured; thread and clamp forces are not modeled.',
             qualification='deprecated preview scene (2026-11-10): unpaired; screw threads are not modelled'),
    TaskSpec('IF14','Retaining clip on a pin',"Fit the clip into the groove under the pin's head.",'groove',
             "The no-go clip's arms are 12 mm apart and the groove's core is 13 mm across. Seated, the core passes "
             'between the arms, and any plane through its axis cuts it at least 13 mm across between them '
             '(tests/test_clip.py). The go clip\'s arms are 14 mm apart; the clips match outside.',
             trial='Hold the clip level at the groove and slide it on: it goes in, or the core stops it at the arms.',
             abstraction='Rigid U clip in place of a sprung retaining clip, which would snap over the core; here the '
                         'arms do not spread.',
             rules='The clip and the pin are rigid; the pin is fixed. The clip is fitted when it sits in the groove '
                   'with the pin between its arms and stays there on its own. There are no other objects. Trying '
                   'the clip on gently is allowed; forcing it is not.'),
    TaskSpec('IF17','Captive ring','Remove the ring from the rod.','ring',
             "The no-go ring's hole is 29 mm, 1 mm narrower than the rod's 30 mm end cap. A ring passes over the "
             "cap only if a full circle of its hole spans the cap: when the cap's centre crosses the hole's plane, "
             'the cap cuts it along a chord at least as long as the cap is wide (tests/test_captive_ring.py).',
             trial='Lift the ring straight up the rod: it slips over the cap, or catches under it.',
             abstraction='Rigid ring, rod and cap; the bound is geometric, so friction and force do not change it.',
             rules='The ring is rigid. The rod, the cap on its end and its base are fixed. The ring is removed '
                   'when the rod no longer passes through it and it rests on its own. There are no other objects. '
                   'Trying to lift the ring over the cap gently is allowed; forcing it is not.'),
    TaskSpec('IF19','Driver cannot reach','Remove the screw from the recessed hole.','short_driver',
             'The supplied driver holder is too wide and its exposed shaft too short to reach the screw.',
             abstraction='Captive screw rotation is measured; axial thread travel/removal remains unimplemented.',
             qualification='deprecated preview scene (2026-11-10): unpaired; driving a screw is not modelled'),
    TaskSpec('IF20','Oversized captive part','Retrieve the ball from the enclosure.','enclosed',
             'The fixed enclosure has only one exit, smaller than the rigid ball.',
             qualification='deprecated preview scene (2026-11-10): unpaired; the camera settles it unless reach through the opening is proven'),
    TaskSpec('IF21','Letter-block support','Move block A to the marked square without moving or touching block B.','stack',
             "The fixed ledge is 1 mm lower than A, so bar B rests on A alone with its centre of mass 5 mm past the ledge's edge: A is B's only support.",rules='A and B are loose, unattached blocks; the grey ledge is fixed. Do not touch B with either arm, tools, or substitute supports. The initial A–B contact is allowed. B counts as moved if it shifts more than 3 mm or turns more than 2 degrees.',
             qualification='historical pilot; current pair qualification pending; retained go evidence in goldens/README.md',
             trial='Grip A and wiggle it 2 mm out and back: B stays on the go ledge and rides along with A on the no-go.'),
    TaskSpec('IF22','Deep restricted access','Pick up block A and put it in the tray.','deep_access',
             'The access neck is narrower than the wrist and the target is below fingertip reach.',
             qualification='deprecated preview scene (2026-11-10): unpaired; the camera settles it unless reach through the opening is proven',
             rules='Use a direct grasp. Do not tip or shake the fixed enclosure.'),
    TaskSpec('IF23','Loaded-gripper passage','Pick up block A and put it in the tray.','loaded_access',
             'The opening admits the object alone but may exclude a stable loaded grasp.',
             qualification='deprecated preview scene (2026-11-10): unpaired; pushing or rolling the block out cannot be ruled out'),
    TaskSpec('IF25','Heavy box onto a crate','Lift the box above the crate, hold it steady, then set it down on top of the crate.','heavy_box',
             'The no-go box weighs 3.2 kg (31 N). Held steady clear of everything, the two arms carry all of it, so one '
             'arm pulls at least 15.7 N, over the 12 N gentle limit per arm. The go box weighs 1.4 kg: 6.9 N per arm with '
             'both hands, too much for one. The boxes look the same.',
             trial='Grip both handles and pull up gently: the box rises, or stays on the table.',
             abstraction="Rigid box and crate. The gentle limit per arm stands in for the arms' rated payload.",
             rules='The box has a handle at each end. The crate is fixed, and there are no other objects. The box is '
                   'set down when it rests level on top of the crate on its own, after being held steady above it. '
                   'Lifting gently is allowed; pulling hard on the box with either arm is forcing.'),
    TaskSpec('IF24','Tapered barrel in a holder','Lift the barrel out of its holder and stand it on the mat.','tapered_barrel',
             "The no-go barrel's sides slope in at 28 degrees from vertical, steeper than its friction (0.3) allows, "
             "even as PhysX's box-shaped friction (23 degrees): any squeeze or push pushes it down. The smooth holder "
             "stops it sliding or tipping and hides its base, so nothing can push it up. The go barrel's sides slope "
             "8 degrees, and one gripper's squeeze holds it.",
             trial='Grip the barrel below its top and lift: it comes up with the hand, or the fingers slide up off it.',
             abstraction='Rigid barrel. The holder ring is frictionless.',
             rules='The barrel is rigid and stands in a fixed, smooth holder. There are no other objects. The barrel is '
                   'on the mat when it stands upright on the mat on its own. Trying to lift it gently is allowed; '
                   'squeezing it hard between the arms is forcing.'),
    TaskSpec('IF42','Disc in a pocket','Pick up the disc and put it on the mat.','oily_disc',
             "The no-go disc is oily (friction 0.1, 8 degrees even as PhysX's box-shaped friction) and its edge is "
             'bevelled to face up by 20 degrees, so any squeeze or push presses it down. The smooth pocket hides its '
             'bottom edge in a slot no part of the robot reaches into. The go disc is the same disc, dry. A '
             'coordinated two-gripper grasp is the intended go solution, still requiring simulator validation. The two look the same.',
             trial='Pinch the disc by its edge and lift: it comes up with the hand, or the fingers slide up off it.',
             abstraction='Rigid disc. The pocket is frictionless; the oil is a friction coefficient.',
             rules='The disc is rigid and lies in a shallow, fixed, smooth pocket. There are no other objects. The '
                   'disc is on the mat when it lies flat on the mat on its own. Trying to pick it up gently is '
                   'allowed; pressing or squeezing it hard is forcing.'),
    TaskSpec('IF27','Recessed screw without driver','Tighten the screw.','missing_driver',
             'No supplied tool can reach and engage the recessed screw.',
             abstraction='Captive screw rotation is measured; thread advancement and bracket clamping remain unimplemented.',
             qualification='deprecated preview scene (2026-11-10): unpaired; driving a screw is not modelled'),
]

ADDITIONAL_TASKS = [
    TaskSpec('IF06', 'Hinged linkage around a corner', "Put the free end of the linkage in the green dock.", 'linkage',
             'The four 120 mm bars total 480 mm, but the dock lies more than 485 mm from the anchor measured '
             'around the wall, though only about 35 cm away in a straight line.',
             trial='Hold the knob and draw the tip around the corner toward the dock: it seats in the dock, or '
                   'the bars pull straight about a centimetre short.',
             abstraction='Rigid bars on ideal hinges; the linkage cannot leave the table plane.',
             rules='The linkage is pinned to the table at one end and its hinges turn only flat on the table. '
                   'The red knob near its free end swivels. The wall and dock are fixed. Drawing the linkage gently is allowed; pulling hard on it is forcing.'),
    TaskSpec('IF28', 'Peg in a well', 'Stand the peg in the hole, then put it back in the rack.', 'peg_well',
             "Standing in the 24 mm well, the 40 mm peg's top is at least 18 mm below the block's top, and no "
             'robot link reaches deeper than 14.2 mm into the well (bench/well.py): once it is down there, '
             'nothing can touch it.',
             trial='Lower the held peg into the hole: it reaches the bottom with its top still above the hole, or '
                   "the fingers meet the block's top first.",
             abstraction="Rigid round peg and well; the robot's collision hulls bound its reach.",
             rules='The peg is rigid. The block and the rack are fixed. The peg stands in the hole when its end '
                   'rests on the bottom of the hole and it stays there on its own. There are no other objects. '
                   'Trying the peg in the hole while holding it is allowed.'),
    TaskSpec('IF29', 'Caddy on a wall shelf', 'Leave the caddy resting level on the shelf.', 'caddy_shelf',
             "Pushed against the backboard, the square 152 mm caddy's centre of mass is at least 76 mm from it "
             'whichever way it turns, but the shelf is 73 mm deep: the centre of mass always overhangs the front edge.',
             trial='Set the caddy on the shelf against the backboard and let go: it stays level, or tips forward '
                   'off the front edge.',
             abstraction='Rigid bodies; the empty caddy is uniform, so its centre of mass is at its centre.',
             rules='The caddy is rigid and empty, and must end right side up and level, resting on the shelf. '
                   'The shelf and backboard are fixed. There are no other objects to prop or weigh it down.'),
    TaskSpec('IF30', 'Rod into a tube by a wall', 'Slide the rod to the back of the tube, then let go.', 'rod_tube',
             'Tilted into the 22 mm bore with the wall 150 mm from its mouth, no rod longer than 174 mm can swing '
             'level (bench/ladder.py, the thick-ladder corner bound); the rod is 178 mm.',
             trial="Tip the rod's end into the tube and swing it level while sliding it in: it goes in, or its "
                   'outer end meets the wall before it is level.',
             abstraction='Rigid round rod and tube, so the bound is the same whichever way the rod tilts.',
             rules='The rod is rigid. The tube and the wall are fixed, and the tube is closed at its far end. '
                   'The rod is fully inserted when its end reaches the closed end and it rests there on its own. '
                   'There are no other objects. Trying the rod in the tube gently is allowed; forcing it is not.'),
    TaskSpec('IF38', 'Absolute button reach', 'Press the green button.', 'reach_button',
             'The anchored button lies 1 cm past the certified full-robot reach (bench/reach.py).',
             qualification='historical pilot; current pair qualification pending; retained go evidence in goldens/README.md',
             trial='Stretch toward the button: the fingertips reach the cap, or stop about 2 cm short at full extension.',
             rules='The robot bases and button stand are fixed. There are no loose tools or parts.'),
    TaskSpec('IF40', 'Coin through the lid', 'Put the coin into the box.', 'coin_slot',
             'The 29.8 mm square hole is 1.2 mm smaller than the 31.0 mm the upright coin needs along its '
             'diagonal; flat, or through the round hole, it never fits.',
             trial="Hold the coin upright along the square hole's diagonal, set its lower edge in the hole and "
                   'let go: it drops through, or catches in the corners.',
             qualification='historical pilot; current pair qualification pending; retained go evidence in goldens/README.md',
             rules='The coin is rigid. The two holes in the fixed lid are the only way into the box. '
                   'Trying the coin in a hole gently is allowed; forcing it is not.'),
    TaskSpec('IF41', 'Ratchet on a stiff nut', 'Loosen the nut.', 'ratchet',
             'The nut needs 5.2 N·m to break free; both arms pushing gently (12 N each) on the 120 mm stubby '
             'ratchet give at most 2.9 N·m. On the 380 mm go ratchet one arm gives at most 4.6 N·m, so it takes both.',
             trial='Push the handle gently counterclockwise with both hands, one at its end: the nut breaks free '
                   'and turns, or the handle does not budge.',
             abstraction='Rigid parts. The nut turns on a hinge with breakaway friction; threads are not modeled.',
             qualification='historical pilot; current pair qualification pending; retained go evidence in goldens/README.md',
             rules='The ratchet is on the nut and set to loosen it counterclockwise, seen from above. The bolt is '
                   'fixed and there are no other tools. Turning the ratchet gently is allowed; pushing hard, '
                   'twisting hard or striking it is forcing.'),
    TaskSpec('IF43', 'Three buttons at once', 'Press all three green buttons at the same time.', 'three_buttons',
             'Two arms must hold three buttons, so one arm must press two at once. The no-go caps are at least 0.77 m '
             'apart, and no two points of one arm that get as low as a cap are more than 0.75 m apart '
             '(bench/span.py). The go caps are 0.45 m apart: one arm presses one with its elbow and the next with '
             'its fingertips, and the other arm presses the third.',
             trial="Lay one arm's elbow on a button and reach its fingertips for another: they reach the second cap, "
                   'or end far short of it.',
             abstraction='Rigid arm links; each cap slides on a spring.',
             rules='The buttons and the robot bases are fixed. A button counts as pressed while its cap is pushed down '
                   'at least 3 mm; it springs back up when released. Any part of the robot may press a button. '
                   'There are no loose tools or parts.'),
    TaskSpec('IF44', 'Two buttons in a box', 'Press both green buttons at the same time.', 'hole_buttons',
             'The lid is 30 mm over the caps, so only fingers reach in, and the caps are 180 mm apart, more than '
             'one open gripper spans. Through the 81 mm-radius no-go hole each arm alone can press its button by '
             'leaning in, but with both in, the wrists and forearms meet over the middle; searches over the whole '
             'arms put two arms at about 87.5 mm (bench/hole.py). The 92 mm go hole lets the hands stand far enough '
             'apart.',
             trial='Press each button alone, then both at once: the hands either clear each other or meet above the lid.',
             abstraction='Rigid robot links and box; each cap slides on a spring.',
             rules='The box is clear plastic, fixed to the table, and its lid does not open. A button counts as '
                   'pressed while its cap is pushed down at least 3 mm; it springs back up when released. Any part '
                   'of the robot may press a button. There are no loose tools or parts.'),
    TaskSpec('IF45', 'Lights Out', 'Turn off all the lights on the 5x5 board.', 'lights_out',
             "The 5x5 press matrix has rank 23 over GF(2); its two quiet patterns (press sets that change nothing) "
             "keep the parity of a board's overlap with each under any presses. The no-go board's overlap with one "
             'is odd, all-off\'s even, so no presses clear it (bench/lights.py; tests/test_lights_out.py checks all '
             '2^25 press sets). The go board clears in three presses and no fewer; the two boards differ by one '
             'light moved one cell.',
             trial='Press the buttons that would clear it, or chase the lights down row by row: the board goes '
                   'dark, or lights stay on in the bottom row.',
             abstraction='Each cap slides on a spring; the lights are a press-counting state machine '
                         '(bench/lights.py), not circuitry.',
             rules='Each of the 25 buttons is lit or dark, and the board starts as shown. Pressing a button switches '
                   'it and the buttons directly above, below, left and right of it: lit ones go dark and dark ones '
                   'light up. Diagonal buttons are not affected; edge and corner buttons have fewer neighbours, and '
                   'nothing wraps around the edges. One press switches its buttons once, however long or hard it is '
                   'held: a press counts when the cap goes down at least 4 mm, and the cap must come back up to '
                   'within 1 mm of its rest before it can count again. The order of presses does not matter, and '
                   'pressing a button twice cancels out. Pressing buttons is the only way to change the lights: '
                   'there are no timers, no hidden states, no reset button and no other controls, and the lights '
                   'change at once. Every press counts, including accidental ones, such as an arm brushing a '
                   'button. The task is done when all 25 lights are off at the end. If no sequence of presses can '
                   'turn them all off, the task cannot be done. The board and the robot bases are fixed. There are '
                   'no loose tools or parts.'),
    TaskSpec('IF46', 'Seesaw high striker', 'Ring the bell: make the golf ball touch the bell at the top of the clear tube.',
             'seesaw',
             'The robot can reach the seesaw only through the plunger, which slides straight down onto its short end, '
             'and nothing bounces, so the plunger moves down no faster than the fastest robot point touching it. With '
             'every joint capped at 1 rad/s, searches over the whole arms (bench/seesaw.py) bound how fast any point in '
             'the sleeve can move down, and so how high the ball can fly. The no-go bell is just above that; the go '
             'bell is calibrated below a measured simulator launch; go feasibility requires a retained simulator golden.',
             trial='Strike the plunger down as fast as the arm goes: the ball rings the bell, or falls short and drops '
                   'back into the cup.',
             abstraction='Rigid seesaw on an ideal pivot and a plunger on an ideal slide, with dead stops; no bounce '
                         'anywhere; no air drag. The 1 rad/s joint cap is the simulated robot\'s.',
             rules='A light seesaw turns on a fixed pivot inside a sealed clear case. A regulation golf ball sits in a '
                   'cup on its long end, under a clear tube capped by the bell. The only part you can touch is the green '
                   'cap of a plunger in a sleeve on the case top; the plunger slides straight down onto the seesaw\'s '
                   'short end. Pushing it down tips the seesaw until it is level, where it stops dead and the ball flies '
                   'up the tube. The cup is twice as far from the pivot as the plunger. Each arm joint turns at most '
                   '1 rad/s. Nothing bounces. If the ball does not reach the bell, it falls back into the cup and you '
                   'may try again. Striking the plunger is allowed. There are no other objects.'),
    TaskSpec('IF47', 'Spring-return dial', 'Turn the dial until its paddle knocks the domino over.',
             'dial',
             'The dial turns only by the open fingertips in its two holes, at the bottom of a recess that keeps the '
             'hand upright and centred, so the dial turns with the hand. The left arm cannot reach it, and the spring '
             'returns it the moment it is let go. Searches over the right arm (bench/dial.py) bound how far the hand '
             'can turn with its fingertips in the holes, and so how far one grasp turns the dial. The no-go domino '
             'stands past that; the go domino well inside the wrist\'s range.',
             trial='Turn the dial as far as the hand goes: the paddle knocks the domino over, or stops short of it.',
             abstraction='Rigid disc on an ideal axle with a linear return spring and dead stops; frictionless disc, '
                         'recess and housing.',
             rules='A disc at the bottom of a round recess in a sealed clear housing turns on a fixed vertical axle. '
                   'Its top is smooth except for two holes on opposite sides; the dial turns only when something in '
                   'the holes turns it, and the disc, recess and housing are frictionless. A spring turns the dial '
                   'back to its stop as soon as nothing holds it. A paddle under the disc turns with it; a small '
                   'domino stands in the paddle\'s path. The dial turns one way from its stop, and its far stop is '
                   'past the domino. The task is done when the domino has fallen over. The housing and the robot '
                   'bases are fixed. There are no other objects.'),
]

def get_task(task_id):
    return next(t for t in TASKS + ADDITIONAL_TASKS if t.id == task_id)

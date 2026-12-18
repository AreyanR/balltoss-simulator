"""
The balltoss field: the floor, walls, arms, balls and scoring.

1. Build the field from the measurements at the top of this file.
2. Add three SO-101 arms and six balls.
3. MuJoCo, the physics engine, works out how everything moves.
4. Score the balls that are past the red line.

Directions: +x is uphill toward the line, +y is left, +z is up. Distances are in metres.
Watch balls roll:    python balltoss/simulator/arena.py
Test the scoring:    python balltoss/simulator/arena.py --test
"""

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import looks

ARM_FOLDER = Path(__file__).resolve().parents[2] / "robots" / "so101"
NUMBER_OF_BALLS = 6

# MEASURED from comma's video, after working out how its wide lens bends the picture
ARM_SPOTS = {
    "left": (0.008, 0.360),
    "middle": (0.0, 0.0),
    "right": (0.002, -0.354),
}
LINE_X = 0.56                  # the red line
BACK_X = 1.32                  # the top wall
FRONT_X = -0.30                # the bottom edge
SIDE_Y = 0.58                  # the side walls, at the bottom edge
TOP_SIDE_Y = 0.485             # the side walls, at the top wall. The field gets narrower on the way up
BALL_RADIUS = 0.0275

CAMERA = [-0.415, 0.020, 0.909]
CAMERA_AXES = [-0.0260, -0.9994, 0.0218, 0.8469, -0.0104, 0.5316]    # which way is right, which way is up
CAMERA_VIEW = 90.0             # degrees, top to bottom, before camera.py bends the picture

# the low wall at the bottom of the slope, straight from side to side. The real one is soft fabric that dips into
# a shallow V (from 1,100 ball positions in i-jared's logs), but a straight edge keeps the simulator clean and even
GUTTER_LOW = (-0.21, 0.0)      # where a ball sits at the bottom edge: about 20 cm in front of the arms
GUTTER_RISE = 0.0              # metres uphill for each metre sideways. 0 means straight

# CHECKED against one screenshot of comma's live score
POINTS_PER_METRE = 1.0         # points per second, for each metre past the line

# MEASURED by tracking 15 balls in comma's video of i-jared's best run
SLOPE = 4.8                    # degrees, 4.0 to 5.5 is possible
ROLLING_FRICTION = 0.0005

# GUESSED, not checked against the real rig yet
BALL_MASS = 0.02               # kg
GUTTER_HEIGHT = 0.04
BALL_GRIP = 0.8                # how hard it is to slide a ball
FINGER_GRIP = 1.0              # the same for the fingers
MOTOR_STRENGTH = 2.9           # newton metres at full power, from the kind of motor
FIRMNESS = [0.005, 1]          # how fast a squeezed ball pushes back, in seconds. 1 means it doesn't bounce

# FROM COMMA'S OWN CODE: how much of its full power each joint may use. The hand only gets a third
# https://github.com/commaai/openpilot/pull/39342, TORQUE_LIMITS in tools/arm_teleop/device.py
POWER_LIMITS = {
    "shoulder_pan": 0.450,
    "shoulder_lift": 0.700,
    "elbow_flex": 0.650,
    "wrist_flex": 0.500,
    "wrist_roll": 0.450,
    "gripper": 0.333,
}

DRAG = 0.6                     # how much each motor drags

# MEASURED from the arm outlines in comma's video of i-jared's best run, over 6 throws: 9, 12 and 4 degrees
LOOSE_SHOULDER = {"left": 9, "middle": 12, "right": 4}    # degrees each shoulder can flop

# the six joints of an arm, always in this order
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REST = [0.0, -1.74, 1.49, 1.21, 1.46, -0.17]    # the folded-up pose, in radians

# the real arms turn a little further than their drawing says, as i-jared measured
REAL_LIMITS = {
    "shoulder_pan": [-2.07, 2.07],
    "shoulder_lift": [-1.86, 1.65],
    "wrist_flex": [-1.80, 1.66],
    "wrist_roll": [0.76, 5.50],
    "gripper": [-0.1745, 1.93],
}

GRIP_SPOT = [0.0125, 0.0, -0.075]       # the middle of a held ball, measured from the hand
REACH_SPOT = [0.026, -0.002, -0.076]    # where to aim the open hand, so no finger lands on the ball

BOX = mujoco.mjtGeom.mjGEOM_BOX
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
MESH = mujoco.mjtGeom.mjGEOM_MESH


def read_stl(path):
    """Read a 3D shape file.

    Output:
        corners: (number of corners, 3), in metres.
        triangles: (number of triangles, 3), which corners make up each triangle.
    """
    one_triangle = np.dtype([("facing", "<3f4"), ("corners", "<9f4"), ("unused", "<u2")])
    raw = np.frombuffer(path.read_bytes()[84:], dtype=one_triangle)
    corners = raw["corners"].reshape(-1, 3).astype(float)
    triangles = np.arange(len(corners)).reshape(-1, 3)
    return corners, triangles


def slice_shape(arm, body, mesh_name, axis, cuts=8):
    """Cut a hollow part into thin slices, so a ball can fit inside it.

    MuJoCo fills in hollow shapes, which would turn an open hand into a solid lump.

    Input:
        arm: the arm being built.
        body: the body the part belongs to.
        mesh_name: name of the part.
        axis: 0, 1 or 2, the direction to slice along.
        cuts: how many slices.
    """
    part = None
    for geom in body.geoms:
        if geom.meshname == mesh_name:
            part = geom
            break

    # put the corners where the part sits on the body
    corners, triangles = read_stl(ARM_FOLDER / "meshes" / f"{mesh_name}.stl")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, part.quat / np.linalg.norm(part.quat))
    corners = corners @ rotation.reshape(3, 3).T + part.pos

    # every edge of every triangle, from corner a to corner b
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edge_start = corners[edges[:, 0]]
    edge_end = corners[edges[:, 1]]

    # keep the original only for looks
    part.contype = 0
    part.conaffinity = 0

    levels = np.linspace(corners[:, axis].min(), corners[:, axis].max(), cuts + 1)
    for number in range(cuts):
        low = levels[number]
        high = levels[number + 1]

        # corners inside this slice, plus the points where edges cross its two sides
        between = (corners[:, axis] >= low) & (corners[:, axis] <= high)
        points = [corners[between]]
        for level in (low, high):
            crosses = (edge_start[:, axis] - level) * (edge_end[:, axis] - level) < 0
            p = edge_start[crosses]
            q = edge_end[crosses]
            how_far = (level - p[:, axis]) / (q[:, axis] - p[:, axis])
            points.append(p + (q - p) * how_far[:, None])

        name = f"{mesh_name}_slice{number}"
        arm.add_mesh(name=name, uservert=np.concatenate(points).flatten())
        body.add_geom(
            type=MESH,
            meshname=name,
            group=3,
            mass=0,
            friction=[FINGER_GRIP, 0.005, 0.0001],
            solref=FIRMNESS,
            condim=6,
            priority=3,            # use this grip, not the ball's
            rgba=[1, 0.5, 0, 1],
        )


def load_arm(arm_name):
    """Load one SO-101 arm and give every joint a motor that holds an angle."""
    text = (ARM_FOLDER / "so101.urdf").read_text().replace("package://so101/meshes/", "")
    arm = mujoco.MjSpec.from_string(text)
    arm.meshdir = str(ARM_FOLDER / "meshes")

    for name in JOINTS:
        joint = arm.joint(name)
        if name in REAL_LIMITS:
            joint.range = REAL_LIMITS[name]
        joint.damping = [DRAG, 0, 0]
        joint.armature = 0.028
        joint.frictionloss = 0.05

        motor = arm.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_position(kp=18.0)
        motor.ctrlrange = joint.range
        motor.ctrllimited = True
        strongest = MOTOR_STRENGTH * POWER_LIMITS[name]
        motor.forcerange = [-strongest, strongest]
        motor.forcelimited = True

    # real joints have some play: gravity moves the arm a bit, and the motor can't tell
    shoulder = arm.joint("shoulder_lift")
    shoulder.parent.add_joint(
        name="shoulder_play",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=shoulder.axis,
        pos=shoulder.pos,
        range=[-np.radians(LOOSE_SHOULDER[arm_name]), np.radians(LOOSE_SHOULDER[arm_name])],
        limited=True,
        damping=[0.3, 0, 0],
        armature=0.005,
        frictionloss=0.02,
        solref_limit=[0.01, 1],
    )

    # both fingers are hollow
    hand = arm.body("gripper_link")
    moving_finger = arm.body("moving_jaw_so101_v1_link")
    slice_shape(arm, hand, "wrist_roll_follower_so101_v1", axis=2)
    slice_shape(arm, moving_finger, "moving_jaw_so101_v1", axis=1)

    # invisible markers, so the player can ask where the hand is
    hand.add_site(name="grip", pos=GRIP_SPOT, group=4)
    hand.add_site(name="reach", pos=REACH_SPOT, group=4)

    # these two parts are bolted together and overlap, so don't let them push apart
    arm.add_exclude(bodyname1="base_link", bodyname2="shoulder_link")

    looks.paint_arm(arm)
    return arm


def add_camera(world):
    """Add comma's camera. MuJoCo can only film with a flat lens, so camera.py bends the picture after."""
    right = np.array(CAMERA_AXES[:3])
    up = np.array(CAMERA_AXES[3:])
    backward = np.cross(right, up)

    facing = np.zeros(4)
    mujoco.mju_mat2Quat(facing, np.column_stack([right, up, backward]).flatten())
    world.add_camera(name="comma", pos=CAMERA, quat=facing, fovy=CAMERA_VIEW)


def side_wall(x):
    """Find how far sideways the side walls are, at some spot uphill."""
    return float(np.interp(x, [FRONT_X, BACK_X], [SIDE_Y, TOP_SIDE_Y]))


def add_floor_and_walls(world):
    """Add the floor, the two side walls and the top wall. These walls are invisible: looks.py draws the fabric.

    Output:
        floor: the floor, so looks.py can cover it.
    """
    middle = (BACK_X + FRONT_X) / 2
    half = (BACK_X - FRONT_X) / 2
    floor = world.add_geom(name="floor", type=BOX, pos=[middle, 0, -0.02], size=[half, SIDE_Y, 0.02])

    # condim 1 means no friction, because balls got stuck to walls that had some.
    # priority 2 beats the ball's own setting, which is 1
    # group 2 is for see-through things, so the camera knows it can look past them
    wall = {"type": BOX, "group": 2, "rgba": [0, 0, 0, 0], "condim": 1, "priority": 2}
    angle = np.arctan2(SIDE_Y - TOP_SIDE_Y, BACK_X - FRONT_X)
    for side in (1, -1):
        turn = -side * angle
        facing = [np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        y = side * (side_wall(middle) + 0.01)
        world.add_geom(pos=[middle, y, 0.2], size=[half + 0.01, 0.01, 0.2], quat=facing, **wall)
    world.add_geom(pos=[BACK_X + 0.01, 0, 0.2], size=[0.01, SIDE_Y, 0.2], **wall)
    return floor


def add_gutter(world):
    """Add the low wall at the bottom of the slope, in two halves that meet in the middle.

    The real one is a dip in soft fabric: it stops balls, but hands can press into it.
    contype 2 makes these walls stop balls but not arms.
    """
    low_x, low_y = GUTTER_LOW
    angle = np.arctan(GUTTER_RISE)
    thickness = 0.02

    for side in (1, -1):
        along = np.array([np.sin(angle), side * np.cos(angle)])       # up along the V
        outward = np.array([-np.cos(angle), side * np.sin(angle)])    # away from the field
        length = (SIDE_Y - side * low_y) / np.cos(angle)
        centre = np.array([low_x, low_y]) + along * length / 2 + outward * (BALL_RADIUS + thickness)

        turn = side * (np.pi / 2 - angle)
        facing = [np.cos(turn / 2), 0, 0, np.sin(turn / 2)]

        world.add_geom(
            name=f"gutter{side}",
            type=BOX,
            pos=[*centre, GUTTER_HEIGHT / 2],
            size=[length / 2 + thickness, thickness, GUTTER_HEIGHT / 2],
            quat=facing,
            rgba=[0.33, 0.30, 0.28, 1],
            contype=2,
            conaffinity=0,
        )

        # the real rig has tall fabric sides
        world.add_geom(
            type=BOX,
            pos=[*centre, 0.2],
            size=[length / 2 + thickness, thickness, 0.2],
            quat=facing,
            rgba=[0, 0, 0, 0],
            contype=2,
            conaffinity=0,
            condim=1,
            priority=2,
            group=2,
        )


def add_line(world):
    """Add the red line, from wall to wall. It's only for looks, so nothing bumps into it."""
    world.add_geom(
        type=BOX,
        pos=[LINE_X, 0, 0.0015],
        size=[0.007, side_wall(LINE_X), 0.0005],
        rgba=[0.9, 0.15, 0.1, 1],
        contype=0,
        conaffinity=0,
    )


def add_balls(world):
    """Add six green balls."""
    for number in range(NUMBER_OF_BALLS):
        ball = world.add_body(name=f"ball{number}", pos=[-0.2, -0.3 + 0.12 * number, 0.03])
        ball.add_freejoint(name=f"ball{number}")
        ball.add_geom(
            type=SPHERE,
            size=[BALL_RADIUS, 0, 0],
            mass=BALL_MASS,
            condim=6,
            conaffinity=3,
            friction=[BALL_GRIP, 0.005, ROLLING_FRICTION],
            solref=FIRMNESS,
            priority=1,            # use this firmness, not the floor's
            rgba=[0.20, 0.50, 0.09, 1],
        )


def build():
    """Put the whole field together.

    Output:
        model: everything MuJoCo needs to know about the field, the arms and the balls.
    """
    field = mujoco.MjSpec()
    field.option.timestep = 0.002

    # without these three, a held ball slowly creeps out of the hand
    field.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    field.option.impratio = 10
    field.option.noslip_iterations = 10

    # the slope: tilting gravity gives the same physics as tilting the floor
    tilt = np.radians(SLOPE)
    field.option.gravity = [-9.81 * np.sin(tilt), 0, -9.81 * np.cos(tilt)]

    field.visual.global_.offwidth = 960
    field.visual.global_.offheight = 720

    world = field.worldbody
    add_camera(world)
    floor = add_floor_and_walls(world)
    add_gutter(world)
    add_line(world)
    for arm_name, (x, y) in ARM_SPOTS.items():
        field.attach(load_arm(arm_name), prefix=f"{arm_name}_", frame=world.add_frame(pos=[x, y, 0]))
    add_balls(world)

    # only for looks, except the wires, which stop balls
    low_x, low_y = GUTTER_LOW
    left_end = (low_x + GUTTER_RISE * (SIDE_Y - low_y), SIDE_Y)
    right_end = (low_x + GUTTER_RISE * (SIDE_Y + low_y), -SIDE_Y)
    gutter = [left_end, GUTTER_LOW, right_end]
    looks.add_room(field)
    looks.cover_floor(field, floor)
    looks.add_fabric_walls(field, FRONT_X, BACK_X, SIDE_Y, TOP_SIDE_Y, gutter)
    looks.add_black_sheet(field)
    looks.add_wires(field)
    return field.compile()


def start():
    """Make a fresh field with every arm folded up.

    Output:
        model: what the field is made of. This never changes.
        data: where everything is right now. This changes every step.
    """
    model = build()
    data = mujoco.MjData(model)
    for arm in ARM_SPOTS:
        for name, angle in zip(JOINTS, REST):
            data.joint(f"{arm}_{name}").qpos = angle
            data.actuator(f"{arm}_{name}").ctrl = angle
    mujoco.mj_forward(model, data)
    return model, data


def points_per_second(data):
    """Work out the score rate right now.

    A ball scores more the further it is past the line. Two balls at once score 10x, three score 100x.

    Output:
        rate: points per second.
        count: how many balls are past the line.
    """
    distances = []
    for number in range(NUMBER_OF_BALLS):
        past_line = data.body(f"ball{number}").xpos[0] - LINE_X
        if past_line > 0:
            distances.append(past_line)

    count = len(distances)
    if count == 0:
        return 0.0, 0

    multiplier = 10 ** (count - 1)
    return sum(distances) * POINTS_PER_METRE * multiplier, count


def put_ball(data, number, x, y, uphill_speed=0.0):
    """Put one ball on the floor, rolling uphill at this speed in metres per second."""
    ball = data.joint(f"ball{number}")
    ball.qpos[:3] = [x, y, BALL_RADIUS + 0.001]
    ball.qvel[:] = [uphill_speed, 0, 0, 0, uphill_speed / BALL_RADIUS, 0]


def scatter_balls(model, data, luck):
    """Let all six balls roll down and rest, in the gutter or against the wires.

    In five real videos, 12 of 30 balls started a turn up on the slope. Most of those leaned on a wire.

    Input:
        luck: a numpy random generator. The same seed always gives the same layout.
    """
    lanes = luck.permutation(np.linspace(-0.24, 0.20, NUMBER_OF_BALLS))
    lanes = lanes + luck.uniform(-0.03, 0.03, NUMBER_OF_BALLS)
    for number, y in enumerate(lanes):
        gutter = GUTTER_LOW[0] + GUTTER_RISE * abs(y - GUTTER_LOW[1])
        put_ball(data, number, luck.uniform(gutter + 0.01, -0.05), y)

    # 3 seconds to roll down and settle
    mujoco.mj_step(model, data, nstep=int(3 / model.opt.timestep))


def test():
    """Roll 1, 2, then 3 balls over the line together and add up the points."""
    lanes = [0.12, 0.25, -0.25]    # these miss the arms

    for count in (1, 2, 3):
        model, data = start()
        for number in range(count):
            put_ball(data, number, 0.30, lanes[number], uphill_speed=1.6)

        points = 0.0
        seconds = 0.0
        most_at_once = 0
        furthest = 0.0
        while data.time < 6:
            mujoco.mj_step(model, data)
            rate, scoring = points_per_second(data)
            points += rate * model.opt.timestep
            if scoring > 0:
                seconds += model.opt.timestep
            most_at_once = max(most_at_once, scoring)
            furthest = max(furthest, data.body("ball0").xpos[0])

        rolled_back = data.body("ball0").xpos[0]
        print(f"{count} ball(s): {most_at_once} scoring at once, {seconds:.1f} s past the line, "
              f"reached {furthest:.2f} m, rolled back to {rolled_back:.2f} m, {points:.3f} points")


def point_window_at_field(viewer):
    """Aim the 3D window's view at the field."""
    viewer.cam.lookat[:] = [0.35, 0, 0.1]
    viewer.cam.distance = 2.2
    viewer.cam.azimuth = 0
    viewer.cam.elevation = -45


def watch():
    """Open a window and push balls up the slope every 8 seconds."""
    model, data = start()
    score = 0.0
    next_push = 2.0
    steps_per_picture = 8

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        point_window_at_field(viewer)
        while viewer.is_running():
            began = time.time()

            if data.time > next_push:
                for number, y in enumerate([0.12, 0.25, -0.25]):
                    put_ball(data, number, 0.30, y, uphill_speed=1.6)
                next_push += 8
                print(f"{data.time:5.1f} s  score {score:.1f}")

            for _ in range(steps_per_picture):
                mujoco.mj_step(model, data)
                rate, _ = points_per_second(data)
                score += rate * model.opt.timestep
            viewer.sync()

            # don't run faster than real time
            spare_time = steps_per_picture * model.opt.timestep - (time.time() - began)
            time.sleep(max(0, spare_time))


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        watch()

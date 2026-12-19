"""
How comma's rig looks: the fabric, the wires and the light. Only the wires are solid: they stop balls, but not arms.

1. Make the floor look like wrinkled fabric.
2. Add the fabric walls with their posts, and the soft rail around the top.
3. Pin the black sheet down past the red line.
4. Add the wires on the floor, held together with white zip ties.
5. Paint the arms white.

arena.py has the parts that balls and arms bump into.
"""

import mujoco
import numpy as np

BOX = mujoco.mjtGeom.mjGEOM_BOX
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
MESH = mujoco.mjtGeom.mjGEOM_MESH

# nothing bumps into these. group 2 tells the camera it can look past them when it looks for balls
ONLY_LOOKS = {"contype": 0, "conaffinity": 0, "mass": 0, "group": 2}
STOPS_BALLS = {"contype": 2, "conaffinity": 0, "mass": 0, "group": 2}

FLOOR_COLOR = [0.47, 0.42, 0.37]
WALL_COLOR = [0.62, 0.62, 0.60, 1]
FRONT_COLOR = [0.42, 0.39, 0.36, 1]
RAIL_COLOR = [0.36, 0.34, 0.32, 1]
WIRE_COLOR = [0.07, 0.05, 0.045, 1]
TIE_COLOR = [0.75, 0.75, 0.72, 1]
ARM_WHITE = [0.85, 0.85, 0.83, 1]
ROOM_COLOR = [0.085, 0.08, 0.07]

WALL_HEIGHT = 0.55             # metres, from where the top rail is in comma's photo
POSTS = [0.32, 0.88]           # how far uphill the posts in the side walls are

# TRACED from comma's photo: (uphill, sideways) of points along each wire, in metres
WIRES = [
    # from the left arm to where the wires meet
    [(-0.018, 0.408), (-0.051, 0.403), (-0.067, 0.369), (-0.062, 0.333), (-0.041, 0.303), (-0.032, 0.260),
     (-0.035, 0.214), (-0.063, 0.159), (-0.092, 0.103), (-0.098, 0.055)],
    # from the middle arm
    [(-0.024, -0.030), (-0.060, -0.025), (-0.077, 0.008), (-0.087, 0.037), (-0.098, 0.052)],
    # from the right arm
    [(-0.029, -0.385), (-0.063, -0.381), (-0.086, -0.345), (-0.086, -0.310), (-0.120, -0.283), (-0.126, -0.217),
     (-0.151, -0.151), (-0.184, -0.097), (-0.210, -0.048), (-0.275, -0.013)],
    [(-0.034, -0.320), (-0.086, -0.310)],
]
# the short second wire from the left and middle arms. Balls roll over these, because as walls
# they would close a pocket under the arm that a ball can never leave
SHORT_WIRES = [
    [(-0.022, 0.340), (-0.032, 0.321), (-0.041, 0.303)],
    [(-0.024, 0.041), (-0.043, 0.043), (-0.061, 0.045), (-0.078, 0.046), (-0.087, 0.040)],
]
THICK_WIRE = [(-0.098, 0.055), (-0.140, 0.045), (-0.192, 0.031), (-0.239, 0.011), (-0.281, -0.005), (-0.320, -0.022)]
# a thinner wire hangs loose next to the thick one
LOOSE_WIRE = [(-0.105, 0.055), (-0.140, 0.064), (-0.175, 0.060), (-0.210, 0.040), (-0.232, 0.016)]
# black tape wrapped around the left and the right wire
TAPES = [
    [(-0.033, 0.270), (-0.032, 0.260), (-0.035, 0.222)],
    [(-0.126, -0.217), (-0.146, -0.163)],
]
TIE_GAP = 0.045                # metres between two zip ties

# the black sheet past the red line. It reaches just under both side walls: (uphill, left edge, right edge) in metres
BLACK_SHEET = [(0.530, 0.536, -0.536), (1.300, 0.491, -0.491)]
SHEET_COLOR = [0.05, 0.05, 0.045, 1]

# the front is lower than the back, so the camera can see the balls at the bottom
FRONT_HEIGHT = 0.38            # metres
FRONT_RAIL_X = -0.40           # how far downhill the front rail is
FRONT_RAIL = [(FRONT_RAIL_X, sideways, FRONT_HEIGHT) for sideways in (0.61, 0.32, 0.0, -0.32, -0.61)]


def make_fabric():
    """Make a picture of wrinkled fabric.

    Output:
        picture: (256, 256, rgb: 0-255).
    """
    luck = np.random.default_rng(3)
    down, across = np.indices((256, 256)) * 2 * np.pi / 256
    wrinkles = np.zeros((256, 256))
    for _ in range(40):
        # waves that fit a whole number of times, so the picture has no seams
        ways, long_ways = luck.integers(3, 22), luck.integers(-3, 4)
        wrinkles += np.sin(ways * down + long_ways * across + luck.uniform(0, 6.3)) / np.sqrt(ways)
    wrinkles = 1 + 0.03 * wrinkles / wrinkles.std()
    picture = np.array(FLOOR_COLOR) * wrinkles[:, :, None] * 255
    return np.clip(picture, 0, 255).astype(np.uint8)


def add_line(world, points, thickness, color, touch=ONLY_LOOKS):
    """Draw a round line through some points. Each piece starts where the last one ended.

    Input:
        touch: ONLY_LOOKS, or STOPS_BALLS to make it solid for balls.
    """
    for start, end in zip(points[:-1], points[1:]):
        world.add_geom(type=CAPSULE, fromto=[*start, *end], size=[thickness, 0, 0], rgba=color, **touch)


def add_wire(world, points, thickness, touch=STOPS_BALLS):
    """Lay a wire on the floor, with a white zip tie every few centimetres."""
    points = [(x, y, thickness) for x, y in points]
    add_line(world, points, thickness, WIRE_COLOR, touch)

    since_tie = 0.0
    for start, end in zip(points[:-1], points[1:]):
        start, end = np.array(start), np.array(end)
        length = np.linalg.norm(end - start)
        forward = (end - start) / length
        where = TIE_GAP - since_tie
        while where < length:
            tie = start + forward * where
            add_line(world, [tie - forward * 0.0015, tie + forward * 0.0015], thickness + 0.0015, TIE_COLOR)
            where += TIE_GAP
        since_tie = length - (where - TIE_GAP)


def add_flat_piece(field, name, corners, color):
    """Add a thin flat piece with four corners, for fabric that isn't a plain rectangle."""
    corners = np.array(corners)
    below = corners + [-0.004, 0, -0.004]
    field.add_mesh(name=name, uservert=np.concatenate([corners, below]).flatten())
    field.worldbody.add_geom(type=MESH, meshname=name, rgba=color, **ONLY_LOOKS)


def add_black_sheet(field):
    """Lay the black sheet past the red line."""
    for number, (low, high) in enumerate(zip(BLACK_SHEET[:-1], BLACK_SHEET[1:])):
        low_x, low_left, low_right = low
        high_x, high_left, high_right = high
        corners = [
            (low_x, low_left, 0.001),
            (low_x, low_right, 0.001),
            (high_x, high_left, 0.001),
            (high_x, high_right, 0.001),
        ]
        add_flat_piece(field, f"sheet{number}", corners, SHEET_COLOR)


def add_fabric_walls(field, front_x, back_x, side_y, top_side_y, gutter):
    """Add the side walls, the back wall and the soft front.

    Input:
        front_x, back_x: where the bottom edge and the top wall are, in metres.
        side_y, top_side_y: how far sideways the side walls are, at the bottom edge and at the top wall.
        gutter: (uphill, sideways) of the left end, the lowest point and the right end of the gutter.
    """
    world = field.worldbody
    tall = WALL_HEIGHT / 2
    world.add_geom(
        type=BOX,
        pos=[back_x + 0.005, 0, tall],
        size=[0.005, side_y + 0.03, tall],
        rgba=WALL_COLOR,
        **ONLY_LOOKS,
    )

    for side in (1, -1):
        # the rail is straight and slopes down to the front. The fabric comes in further at the floor
        top = side * (side_y + 0.03)
        places = [FRONT_RAIL_X, *POSTS, back_x]
        floor = side * np.interp(places, [front_x, back_x], [side_y, top_side_y])
        height = np.interp(places, [FRONT_RAIL_X, back_x], [FRONT_HEIGHT, WALL_HEIGHT])
        add_line(world, [(FRONT_RAIL_X, top, FRONT_HEIGHT), (back_x, top, WALL_HEIGHT)], 0.025, RAIL_COLOR)
        for number in range(len(places) - 1):
            here, there = places[number], places[number + 1]
            corners = [
                (here, floor[number], 0),
                (there, floor[number + 1], 0),
                (here, top, height[number]),
                (there, top, height[number + 1]),
            ]
            add_flat_piece(field, f"side{side}_{number}", corners, WALL_COLOR)
            add_line(world, [(there, floor[number + 1], 0), (there, top, height[number + 1])], 0.018, RAIL_COLOR)

    # the fabric between the gutter and the front rail, as one flat piece for each part of the rail
    sideways = [spot[1] for spot in FRONT_RAIL]
    uphill = np.interp(sideways, [gutter[2][1], gutter[1][1], gutter[0][1]], [gutter[2][0], gutter[1][0], gutter[0][0]])
    low = [(x - 0.05, y, 0.03) for x, y in zip(uphill, sideways)]    # behind the balls
    for number in range(len(FRONT_RAIL) - 1):
        corners = np.array([low[number], low[number + 1], FRONT_RAIL[number], FRONT_RAIL[number + 1]])
        name = f"front{number}"
        field.add_mesh(name=name, uservert=np.concatenate([corners, corners + [-0.01, 0, -0.01]]).flatten())
        world.add_geom(type=MESH, meshname=name, rgba=FRONT_COLOR, **ONLY_LOOKS)
    add_line(world, FRONT_RAIL, 0.035, RAIL_COLOR)


def add_room(field):
    """Set the light, and the color of the room behind the rig."""
    field.add_texture(
        name="room",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=ROOM_COLOR,
        rgb2=ROOM_COLOR,
        width=64,
        height=64,
    )
    field.visual.headlight.ambient = [0.34] * 3
    field.visual.headlight.diffuse = [0.28] * 3
    field.visual.headlight.specular = [0.05] * 3
    field.worldbody.add_light(pos=[0.4, 0, 2.5], dir=[0, 0, -1], diffuse=[0.40, 0.39, 0.36], specular=[0.1] * 3)


def cover_floor(field, floor):
    """Put the fabric picture on the floor."""
    picture = make_fabric()
    field.add_texture(
        name="fabric",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=256,
        height=256,
        nchannel=3,
        data=picture.flatten().tolist(),
    )
    material = field.add_material(name="fabric", texrepeat=[1.2, 1.2], texuniform=True, specular=0, shininess=0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "fabric"
    floor.material = "fabric"
    floor.rgba = [1, 1, 1, 1]


def add_wires(field):
    """Lay all the wires on the floor."""
    for wire in WIRES:
        add_wire(field.worldbody, wire, 0.0045)
    for wire in SHORT_WIRES:
        add_wire(field.worldbody, wire, 0.0045, ONLY_LOOKS)
    add_wire(field.worldbody, THICK_WIRE, 0.008)
    add_wire(field.worldbody, LOOSE_WIRE, 0.003)
    for tape in TAPES:
        add_line(field.worldbody, [(x, y, 0.007) for x, y in tape], 0.007, WIRE_COLOR, STOPS_BALLS)


def paint_arm(arm):
    """Paint the yellow parts of an arm white."""
    for body in arm.bodies:
        for geom in body.geoms:
            if geom.rgba[0] > 0.5 and geom.group != 3:
                geom.rgba = ARM_WHITE

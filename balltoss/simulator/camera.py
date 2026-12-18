"""
The rig's camera: what players get to see.

1. Film the field from the same spot as comma's camera.
   Their lens is wide, so straight lines come out bent. We bend our picture the same way.
2. Work out where each ball is in the picture, for the live ball feed.
3. Work out a rough outline of each arm, for the same feed.

This file belongs to the game, so it may ask the simulator where things are. The player may not.
"""

import mujoco
import numpy as np

import arena

WIDTH, HEIGHT = 960, 720       # comma's picture size, in dots
CENTRE = (491.2, 372.3)        # the real lens is mounted slightly off-centre

# MEASURED from edges that are straight in real life but bent in the picture
ZOOM = 526.9                   # dots for each radian away from the middle of the lens
FLAT_ZOOM = HEIGHT / 2 / np.tan(np.radians(arena.CAMERA_VIEW / 2))    # the same, for MuJoCo's flat lens

# the three directions of the camera
RIGHT = np.array(arena.CAMERA_AXES[:3])
UP = np.array(arena.CAMERA_AXES[3:])
AHEAD = np.cross(UP, RIGHT)

OUTLINE_SIZE = 1.2             # the real feed draws balls a bit bigger than they are


def to_picture(spot, centre=CENTRE):
    """Find where a spot in the world shows up in the picture.

    Input:
        spot: (x, y, z) in metres. Can also be many spots, (number of spots, 3).
        centre: (column, row) of the middle of the lens.

    Output:
        column, row: the dot in the picture, counted from the top left.
        size: how many dots wide half a ball looks there.
    """
    from_camera = np.array(spot) - arena.CAMERA
    right = from_camera @ RIGHT
    down = -(from_camera @ UP)
    sideways = np.maximum(np.hypot(right, down), 1e-9)

    # a wide lens: the dot moves with the angle, not with how far sideways something is
    angle = np.arctan2(sideways, from_camera @ AHEAD)
    column = centre[0] + ZOOM * angle * right / sideways
    row = centre[1] + ZOOM * angle * down / sideways
    size = ZOOM * arena.BALL_RADIUS / np.linalg.norm(from_camera, axis=-1)
    return column, row, size


def bend():
    """For every dot of the wide picture, find which dot of MuJoCo's flat picture to copy."""
    rows, columns = np.indices((HEIGHT, WIDTH))
    right = columns - CENTRE[0]
    down = rows - CENTRE[1]
    sideways = np.maximum(np.hypot(right, down), 1e-9)

    flat = FLAT_ZOOM * np.tan(np.minimum(sideways / ZOOM, 1.3)) / sideways
    from_row = np.clip(np.round(HEIGHT / 2 + down * flat), 0, HEIGHT - 1).astype(int)
    from_column = np.clip(np.round(WIDTH / 2 + right * flat), 0, WIDTH - 1).astype(int)
    return from_row, from_column


FROM_ROW, FROM_COLUMN = bend()


def take_picture(lens, data):
    """Film the field.

    Input:
        lens: a mujoco.Renderer of size HEIGHT x WIDTH.
        data: where everything is right now.

    Output:
        picture: (720, 960, rgb: 0-255).
    """
    lens.update_scene(data, "comma")
    picture = lens.render()

    return picture[FROM_ROW, FROM_COLUMN]


def can_see(model, data, ball_name):
    """Check that nothing is in the way between the camera and a ball."""
    direction = data.body(ball_name).xpos - arena.CAMERA
    solid_groups = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)    # look through see-through walls
    first_hit = np.zeros(1, dtype=np.int32)
    mujoco.mj_ray(model, data, np.array(arena.CAMERA), direction, solid_groups, 1, -1, first_hit)

    if first_hit[0] < 0:
        return False
    return model.geom_bodyid[first_hit[0]] == model.body(ball_name).id


def describe_balls(model, data):
    """Describe every ball the camera can see, in the same format as the real feed.

    Output:
        balls: {"ball-1": its spot in the picture, its outline and whether it's scoring, ...}
    """
    balls = {}
    for number in range(arena.NUMBER_OF_BALLS):
        name = f"ball{number}"
        if not can_see(model, data, name):
            continue

        spot = data.body(name).xpos
        column, row, size = to_picture(spot)
        past_line = spot[0] - arena.LINE_X

        # a circle of dots around the ball
        outline = []
        for angle in np.arange(0, 6.28, 0.52):
            outline.append([
                column + OUTLINE_SIZE * size * np.cos(angle),
                row + OUTLINE_SIZE * size * np.sin(angle),
            ])

        balls[f"ball-{number + 1}"] = {
            "center": [column, row],
            "area": np.pi * (OUTLINE_SIZE * size) ** 2,
            "contours": [outline],
            "presence": 0.92,
            "scoring": bool(past_line > 0),
            "rate_per_second": max(0.0, past_line) * arena.POINTS_PER_METRE,
        }
    return balls


def wrap(dots):
    """Draw the outline you'd get by stretching a rubber band around some dots."""
    dots = sorted(map(tuple, np.round(dots, 1).tolist()))
    outline = []

    # go along the dots one way for the bottom edge, then back for the top edge
    for one_way in (dots, dots[::-1]):
        edge = []
        for dot in one_way:
            # drop the last dot while it makes the edge bend inward
            while len(edge) > 1:
                a, b = edge[-2], edge[-1]
                bend = (b[0] - a[0]) * (dot[1] - a[1]) - (b[1] - a[1]) * (dot[0] - a[0])
                if bend > 0:
                    break
                edge.pop()
            edge.append(dot)
        outline += edge[:-1]
    return outline


def describe_arms(model, data):
    """Draw a rough outline around each arm, in the same format as the real feed."""
    outlines = []
    for arm in arena.ARM_SPOTS:
        base = model.body(f"{arm}_base_link").id
        corners = []

        for geom in range(model.ngeom):
            shape = model.geom_dataid[geom]
            is_visible_shape = shape >= 0 and model.geom_group[geom] == 0
            belongs_to_arm = model.body_rootid[model.geom_bodyid[geom]] == base
            if not is_visible_shape or not belongs_to_arm:
                continue

            # every 150th corner is enough for an outline
            first = model.mesh_vertadr[shape]
            last = first + model.mesh_vertnum[shape]
            points = model.mesh_vert[first:last][::150]
            rotation = data.geom_xmat[geom].reshape(3, 3)
            corners.append(data.geom_xpos[geom] + points @ rotation.T)

        columns, rows, _ = to_picture(np.concatenate(corners))
        outlines.append(wrap(np.column_stack([columns, rows])))

    all_dots = []
    for outline in outlines:
        all_dots += outline
    middle = np.mean(all_dots, axis=0).tolist()
    return {"contours": outlines, "center": middle, "area": 22000, "presence": 1.0}

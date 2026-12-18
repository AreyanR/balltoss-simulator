"""
The controller's eyes: find the balls in the camera picture.

1. Find every dot in the picture that is ball green.
2. Lay a ball-sized circle where it covers the most green. That's a ball.
3. Rub that ball out and look for the next one, up to six.
4. Work out where on the floor each ball is.
"""

import sys
from pathlib import Path

import numpy as np

# our controller script borrows the field's measurements and the camera's lens from the simulator folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))

import arena
import camera

LEAST_GREEN = 0.45             # a ball-sized circle must be at least this full of green
ARM_SIZE = 0.07                # metres, nothing this close to an arm's base can be a ball


def to_floor(column, row, centre=camera.CENTRE):
    """Find where on the floor a ball is, from its dot in the picture.

    Input:
        column, row: the dot in the picture, counted from the top left.
        centre: (column, row) of the middle of the lens.

    Output:
        spot: (x, y, z) in metres, the middle of the ball.
    """
    # how far the dot is from the middle of the picture
    right = column - centre[0]
    down = row - centre[1]

    # the direction from the camera through that dot
    sideways = max(np.hypot(right, down), 1e-9)
    angle = sideways / camera.ZOOM
    direction = (camera.RIGHT * right - camera.UP * down) * np.sin(angle) / sideways + camera.AHEAD * np.cos(angle)

    # follow that line until it reaches the height of a ball's middle
    how_far = (arena.BALL_RADIUS - arena.CAMERA[2]) / direction[2]
    return np.array(arena.CAMERA) + how_far * direction


def find_green(picture):
    """Find the dots that are ball green.

    Real balls are a dull yellow-green in a dark picture, so this compares the colours with each other
    instead of looking for "bright green". The numbers come from comma's photo.

    Input:
        picture: (720, 960, rgb: 0-255).

    Output:
        dots: (number of green dots, 2), the column and row of each.
    """
    red, green, blue = np.moveaxis(picture.astype(int), 2, 0)
    is_ball_green = (green > 25) & (green > 1.2 * red) & (green > 1.8 * blue)
    rows, columns = np.nonzero(is_ball_green)
    return np.column_stack([columns, rows]).astype(float)


def rub_out(dots, column, row, size):
    """Remove the dots within this distance of a spot in the picture."""
    distance = np.hypot(dots[:, 0] - column, dots[:, 1] - row)
    return dots[distance > size]


def find_best_circle(dots, centre):
    """Find the ball-sized circle that covers the most green.

    Output:
        middle: (column, row) of the circle, or None.
        size: half its width, in dots.
        fullness: how much of the circle is green, from 0 to 1.
    """
    best_middle = None
    best_size = 0.0
    best_fullness = 0.0

    # trying every 7th dot is enough, and 7 times faster
    for dot in dots[::7]:
        # balls look bigger when they're closer
        spot = to_floor(*dot, centre)
        size = camera.to_picture(spot, centre)[2]

        inside = np.hypot(*(dots - dot).T) < size
        fullness = inside.sum() / (np.pi * size ** 2)
        if fullness > best_fullness:
            best_middle = dots[inside].mean(axis=0)
            best_size = size
            best_fullness = fullness
    return best_middle, best_size, best_fullness


def could_be_a_ball(spot):
    """Check that a ball could really be here, and not on an arm's base or outside the walls."""
    for base in arena.ARM_SPOTS.values():
        # the base is tall, so it looks 3 cm further uphill than it is
        from_base = spot[:2] - base - [0.03, 0]
        if np.hypot(*from_base) < ARM_SIZE:
            return False
    return abs(spot[1]) < arena.side_wall(spot[0]) and spot[0] < arena.BACK_X


def find_balls(picture, held_balls=(), centre=camera.CENTRE):
    """Find every ball on the floor.

    Input:
        picture: (720, 960, rgb: 0-255).
        held_balls: spots of balls that are in a hand. They're up in the air, so they'd look like
            they're somewhere else on the floor. They get rubbed out first.
        centre: (column, row) of the middle of the lens.

    Output:
        balls: list of (x, y, z) spots in metres.
    """
    dots = find_green(picture)
    for spot in held_balls:
        column, row, size = camera.to_picture(spot, centre)
        dots = rub_out(dots, column, row, 2 * size)

    balls = []
    while len(balls) < arena.NUMBER_OF_BALLS and len(dots) > 0:
        middle, size, fullness = find_best_circle(dots, centre)
        if fullness < LEAST_GREEN:
            break

        spot = to_floor(*middle, centre)
        if could_be_a_ball(spot):
            balls.append(spot)
        dots = rub_out(dots, *middle, 1.15 * size)
    return balls

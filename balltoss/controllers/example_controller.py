"""
A simple controller script: the middle arm picks up balls and drops them over the line until time runs out.

1. See where the balls are, and choose the one with the most room around it, but not the same one twice.
2. Work out the arm numbers for that ball, from a few examples (GRABS).
3. Grab it, and drop it over the line. Then start again.

A pose is six joint positions, from 0 to 4095:
    [turn, shoulder, elbow, wrist, wrist twist, hand]
"""

import time

import numpy as np

from connection import Refused, command, score, see_balls, time_left

OPEN = 3300                    # the hand
CLOSED = 2300
STAND = [1951, 1200, 1700, 1800, 3073, OPEN]

# good grabs, one every 10 dots across the picture. The simulator's arm model found them.
# Each row: the ball's column, then the grab pose (turn, shoulder, elbow, wrist, wrist twist),
# then shoulder, elbow and wrist for hovering just above it
GRABS = np.array([
    [380, 2328, 563, 1128, 1354, 3073, 734, 1101, 1287],
    [390, 2296, 498, 1273, 1227, 3073, 725, 1155, 1193],
    [400, 2268, 632, 1055, 1293, 3314, 771, 1104, 1195],
    [410, 2231, 653, 1034, 1250, 3314, 791, 1090, 1148],
    [420, 2192, 676, 1010, 1214, 3314, 812, 1071, 1111],
    [430, 2169, 649, 1072, 1183, 3574, 796, 1120, 1087],
    [440, 2127, 660, 1061, 1154, 3574, 807, 1112, 1058],
    [450, 2058, 597, 1177, 995, 3073, 751, 1217, 908],
    [460, 2012, 524, 1313, 930, 3073, 749, 1225, 889],
    [470, 1993, 504, 1362, 980, 3574, 689, 1352, 910],
    [480, 1945, 504, 1361, 975, 3574, 689, 1353, 903],
    [490, 1899, 732, 936, 1153, 3574, 878, 1001, 1043],
    [500, 1838, 666, 1056, 930, 2597, 872, 1005, 889],
    [510, 1793, 782, 837, 1065, 2597, 934, 886, 962],
    [520, 1737, 755, 880, 1142, 3073, 895, 948, 1031],
    [530, 1696, 582, 1200, 967, 2857, 737, 1233, 889],
    [540, 1667, 580, 1197, 959, 2597, 750, 1200, 889],
    [550, 1618, 738, 889, 1195, 2857, 878, 949, 1083],
    [560, 1583, 725, 901, 1230, 2857, 856, 969, 1119],
    [570, 1559, 534, 1239, 1084, 2597, 690, 1257, 1000],
    [580, 1528, 711, 882, 1318, 2597, 831, 964, 1190],
    [590, 1489, 603, 1053, 1383, 3073, 739, 1099, 1279],
])


def move(pose, seconds):
    """Send the arm to a pose, and keep sending it. The arm stops if it hears nothing for 0.4 seconds."""
    global count
    stop = time.time() + seconds
    while time.time() < stop:
        command({
            "op": "target",
            "arm": "middle",
            "session": arm["session"],
            "sequence": count,         # 0, 1, 2, and so on
            "positions": pose,
        })
        count += 1
        time.sleep(0.1)


def choose_ball(last):
    """Find the ball with the most room around it, so the hand doesn't bump into another one.

    Input:
        last: the column of the last ball we tried. If it's still there we missed it, so try another.

    Output:
        column: how far across the picture it is, or None if no ball is in reach.
    """
    balls = list(see_balls().values())
    best = None
    most_room = 0
    for ball in balls:
        column, row = ball
        if row < 525 or column < 375 or column > 595:
            continue                   # too far away for the middle arm
        if abs(column - last) < 15 and len(balls) > 1:
            continue
        room = 999
        for other in balls:
            if other is not ball:
                room = min(room, abs(other[0] - column))
        if room > most_room:
            best = column
            most_room = room
    return best


def grab_numbers(column):
    """Find the closest good grab for a ball at this column.

    Output:
        grab: turn, shoulder, elbow, wrist and wrist twist.
        hover: the same, but just above the ball.
    """
    row = GRABS[np.argmin(abs(GRABS[:, 0] - column))]
    turn, shoulder, elbow, wrist, twist, high_shoulder, high_elbow, high_wrist = [int(x) for x in row[1:]]
    return [turn, shoulder, elbow, wrist, twist], [turn, high_shoulder, high_elbow, high_wrist, twist]


def play_ball(column):
    """Pick up the ball at this column, and drop it over the line."""
    global arm, count

    # wake it up, and stand up
    arm = command({"op": "start", "arm": "middle"})
    count = 0
    move(STAND, 1.2)

    grab, hover = grab_numbers(column)
    print("Ball at", column, "so turn to", grab[0])

    # the real motors are slow, so every move needs time to finish
    # pick up the ball
    move(hover + [OPEN], 2.0)            # above the ball
    move(grab + [OPEN], 1.5)             # down around it
    move(grab + [CLOSED], 1.5)           # close the hand
    move(hover + [CLOSED], 1.0)          # lift it straight up first. Swinging back at once scrapes it out
    move([grab[0], 1195, hover[2], 1400, hover[4], CLOSED], 1.5)

    # drop it over the line
    move([1951, 1195, 992, 2857, 3053, CLOSED], 3.5)     # point the hand up
    move([1951, 1195, 992, 3086, 3053, OPEN], 3.0)       # open and tip. The ball rolls down the arm
    print("Score:", round(score(), 1))


column = 0

# one ball takes about 15 seconds
while time_left() > 16:
    # let the arm rest while we look. It falls asleep anyway if it hears nothing for 0.4 seconds
    command({"op": "stop", "arm": "middle"})
    column = choose_ball(column)
    if column is None:
        column = 0
        time.sleep(0.5)
        continue

    try:
        play_ball(column)
    except Refused as problem:
        # one late message is enough to stop the arm. The next ball wakes it up again
        print(problem)

command({"op": "stop", "arm": "all"})
print("Done! Score:", round(score(), 1))

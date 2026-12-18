"""
Change between radians and the numbers the real motors use.

1. The motors count in ticks: 4096 ticks is one full turn.
2. Every real arm was put together a little differently, so "straight ahead" is a different tick on each.
3. The player i-jared measured the straight-ahead ticks on comma's rig. The first joint and the hand are
   corrected here: 9 ticks from comma's video, and 114 from where the real hand stops when it's shut.
"""

import numpy as np

import arena

TICKS_PER_TURN = 4096
ONE_TICK = 2 * np.pi / TICKS_PER_TURN    # in radians

# the tick where each joint is at 0 radians, in the order of arena.JOINTS
ZERO = {
    "left": [2056, 2021.5, 2031.1, 2039.6, 4096, 2162],
    "middle": [1951, 1573.0, 1924.6, 2062.1, 4096, 2162],    # a replacement arm, so it's different
    "right": [2031, 2021.5, 2031.1, 2039.6, 4096, 2162],
}
DIRECTION = np.array([1, 1, 1, 1, -1, 1])    # the wrist twist counts backwards


def to_radians(arm, ticks):
    """Change six joint positions from ticks to radians."""
    from_zero = np.array(ticks, dtype=float) - ZERO[arm]
    return DIRECTION * from_zero * ONE_TICK


def to_ticks(arm, radians):
    """Change six joint positions from radians to whole ticks."""
    from_zero = DIRECTION * np.array(radians) / ONE_TICK
    return np.round(from_zero + ZERO[arm]).astype(int)


def limits(model, arm):
    """Find how far each joint can turn.

    Output:
        limits: six [lowest tick, highest tick] pairs.
    """
    lowest = []
    highest = []
    for name in arena.JOINTS:
        low, high = model.joint(f"{arm}_{name}").range
        lowest.append(low)
        highest.append(high)

    # the wrist twist counts backwards, so its lowest angle is its highest tick
    ends = np.sort([to_ticks(arm, lowest), to_ticks(arm, highest)], axis=0)
    return np.clip(ends, 0, TICKS_PER_TURN - 1).T.tolist()

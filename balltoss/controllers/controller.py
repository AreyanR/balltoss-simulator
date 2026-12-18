"""
The controller: three arms pick up balls and let go of them over the line, all together.

1. Take a picture and find the balls.
2. Each arm with an empty hand picks up a ball it can reach: hover, reach, close, lift.
3. If a side arm can't reach one, the middle arm passes it a ball.
4. When every arm has a ball, all three let go at the same moment.

The controller only uses what a real player gets: the picture, the joint positions and the score.
It never asks the simulator where a ball is.

Watch it:              python balltoss/controllers/controller.py
Play 3 fast games:     python balltoss/controllers/controller.py --test
"""

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# our controller script borrows the field's measurements and the camera's lens from the simulator folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))

import arena
import camera
import eyes

PLAY_SECONDS = 270             # one turn is 4.5 minutes
ARMS = list(arena.ARM_SPOTS)

# how far open the hand is, in radians
OPEN = 1.2
READY = 0.95                   # open enough to fit around a ball
CLOSED = 0.35
BALL_IN_HAND = 0.005           # with a ball in it, the hand stops at least this much early

# the fastest each joint may turn, in radians per second. Real players used about 180 degrees
TOP_SPEED = np.array([3.1, 3.1, 3.1, 3.1, 3.1, 1.6])

# how far each arm may turn, in radians, so the arms don't tangle
FURTHEST_TURN = {"left": 0.9, "middle": 1.3, "right": 0.9}

# ways to twist the wrist, in radians. 1.57 puts one finger on each side of the ball
TWISTS = [1.57, 1.2, 1.9, 0.8, 2.3, 3.1, 2.7]

# how steeply the hand points down, in radians, steepest first
SLANTS = np.radians([85, 75, 65, 55, 45, 35, 25])

# where to wait before reaching for the ball, measured from the ball, best first
HOVER_SPOTS = [[0, 0, 0.07], [0.02, 0, 0.07], [0, 0, 0.05], [0, 0, 0.04]]

TOO_CLOSE = 0.14               # metres, see find_ball

# where the middle arm puts a ball down for a side arm. i-jared used (-0.200, 0.270) and
# (-0.205, -0.255), but our middle arm can't stretch quite that far
PASS_SPOTS = {"left": (-0.200, 0.240), "right": (-0.200, -0.240)}

# The trick from comma's video: the ball isn't thrown. The hand points up and opens, and only the
# wrist tips. The ball falls back through the fingers, lands on the lower arm and rolls off it like a ramp.
# This is i-jared's pose, with the shoulder 5 degrees further back. His exact pose works too, but this
# one still scores when the ball sits a bit too close to the fingertips.
WIND_UP = [0.0, -0.58, -1.43, 1.22, 1.60, CLOSED]
LET_GO = [0.0, -0.58, -1.43, 1.57, 1.60, 1.74]

# how far each arm turns before letting go, in radians. These are i-jared's, about 4 degrees inward
AIM = {"left": 0.057, "middle": 0.015, "right": -0.083}


def joint_places(model, arm):
    """Find where an arm's six joints are in MuJoCo's list of positions."""
    return [model.joint(f"{arm}_{name}").qposadr[0] for name in arena.JOINTS]


def joint_limits(model, arm):
    """Find how far the first four joints may turn.

    Output:
        limits: (4, 2), the lowest and highest angle of each joint, in radians.
    """
    limits = np.array([model.joint(f"{arm}_{name}").range for name in arena.JOINTS[:4]])
    limits[0] = [-FURTHEST_TURN[arm], FURTHEST_TURN[arm]]
    return limits


def let_arm_flop(model, scratch, arm):
    """Tip the arm the way its loose shoulder would fall. The joint sensors can't feel this.

    Input:
        scratch: a private copy of the world, with the arm's joints already in place.
    """
    play = scratch.joint(f"{arm}_shoulder_play")
    play.qpos = 0
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)

    # which way does the weight of the arm pull?
    weight_at = scratch.body(f"{arm}_upper_arm_link").subtree_com
    pull = np.cross(weight_at - play.xanchor, [0, 0, -1]) @ play.xaxis
    play.qpos = np.sign(pull) * np.radians(arena.LOOSE_SHOULDER[arm])
    mujoco.mj_kinematics(model, scratch)


def solve_joint_angles(model, arm, target, slant, guess, twist=1.57, marker="reach"):
    """Work out the joint angles that put the hand at a spot. This is called inverse kinematics.

    1. Start from a guess and see how far the hand is from the target.
    2. Wiggle each joint a tiny bit, to learn which way it moves the hand.
    3. Turn the joints in the direction that brings the hand closer.
    4. Repeat until the hand is within 1 mm.

    Input:
        target: (x, y, z) in metres.
        slant: how steeply the hand should point down, in radians. Nice to have, not a must.
        guess: four joint angles to start from.
        twist: how the wrist is turned, in radians.
        marker: the spot on the hand that should land on the target, "reach" or "grip".

    Output:
        angles: six joint angles in radians, or None if the arm can't get there.
    """
    scratch = mujoco.MjData(model)         # a private copy, so the real arm doesn't move
    places = joint_places(model, arm)
    limits = joint_limits(model, arm)
    hand = model.site(f"{arm}_{marker}").id

    def find_error(angles):
        """How far off is the hand: x, y, z, and a little bit for the slant."""
        scratch.qpos[places] = [*angles, twist, READY]
        let_arm_flop(model, scratch, arm)
        pointing_down = scratch.site_xmat[hand][8]
        slant_error = 0.01 * (np.sin(slant) - pointing_down)
        return np.append(target - scratch.site_xpos[hand], slant_error)

    wiggle = 1e-4
    angles = np.array(guess, dtype=float)
    for _ in range(25):
        error = find_error(angles)
        if np.linalg.norm(error[:3]) < 0.001:
            return [*angles, twist, READY]

        # one column per joint: how much the hand moves when that joint turns
        columns = []
        for one_joint in np.eye(4):
            columns.append((error - find_error(angles + wiggle * one_joint)) / wiggle)
        effect = np.column_stack(columns)

        # the turn that fixes the error. The tiny number keeps it calm when the arm is fully stretched
        turn = effect.T @ np.linalg.solve(effect @ effect.T + 1e-5 * np.eye(4), error)
        turn = np.clip(turn, -0.2, 0.2)
        angles = np.clip(angles + turn, limits[:, 0], limits[:, 1])
    return None


def practice_reaching(model, tries=60000):
    """Try random poses and remember where the hand ended up, like a baby waving its arm.

    solve_joint_angles gets stuck if it starts from a bad guess. This gives it good ones.

    Output:
        poses: (tries, 4), the joint angles that were tried.
        results: (tries, 4), the x, y, z of the hand and how much it pointed down.
    """
    scratch = mujoco.MjData(model)
    luck = np.random.default_rng(0)
    places = joint_places(model, "middle")
    limits = joint_limits(model, "middle")
    hand = model.site("middle_reach").id

    poses = luck.uniform(limits[:, 0], limits[:, 1], (tries, 4))
    results = np.zeros((tries, 4))
    for number in range(tries):
        scratch.qpos[places] = [*poses[number], TWISTS[0], READY]
        let_arm_flop(model, scratch, "middle")
        results[number, :3] = scratch.site_xpos[hand]
        results[number, 3] = scratch.site_xmat[hand][8]
    return poses, results


def good_guesses(memory, arm, target, slant):
    """Look up the 4 practice poses that ended closest to a spot.

    Output:
        guesses: list of poses. An empty list means the spot is out of reach.
    """
    poses, results = memory

    # practice was done with the middle arm, so measure from this arm's base
    from_base = target - [*arena.ARM_SPOTS[arm], 0]
    wanted = np.append(from_base, np.sin(slant))
    distance = np.linalg.norm((results - wanted) * [1, 1, 1, 0.1], axis=1)
    distance[abs(poses[:, 0]) > FURTHEST_TURN[arm]] = 9    # this arm may not turn that far

    guesses = []
    for number in np.argsort(distance)[:4]:
        if distance[number] < 0.05:
            guesses.append(poses[number])
    return guesses


def would_bump(model, data, arm, pose, nudge):
    """Check if an arm would hit anything in a pose, on a copy of the world.

    Input:
        nudge: how many metres it may push into a ball. Pushing a neighbouring ball a little is fine.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    for name, angle in zip(arena.JOINTS, pose):
        scratch.joint(f"{arm}_{name}").qpos = angle
    let_arm_flop(model, scratch, arm)
    mujoco.mj_forward(model, scratch)

    for touch in scratch.contact:
        first, second = [model.body(model.geom_bodyid[geom]).name for geom in touch.geom]

        # only look at this arm touching something that isn't this arm
        if first.startswith(arm) == second.startswith(arm):
            continue
        if f"{arm}_base_link" in (first, second):
            continue

        if first.startswith("ball") or second.startswith("ball"):
            allowed = nudge
        elif model.geom("floor").id in touch.geom:
            allowed = 0.008    # the loose shoulder lets the hand rest on the floor
        else:
            allowed = 0.001
        if touch.dist < -allowed:
            return True
    return False


def plan_hover(model, arm, ball, slant, grab, twist):
    """Find a pose just above the ball, as close as possible to the grab pose."""
    closest_slants_first = sorted(SLANTS, key=lambda other: abs(other - slant))
    for offset in HOVER_SPOTS:
        for hover_slant in closest_slants_first:
            hover = solve_joint_angles(model, arm, ball + offset, hover_slant, grab[:4], twist)
            if hover:
                return hover
    return None


def plan_grab(model, data, memory, arm, ball, nudge=0.005, twists=TWISTS):
    """Plan how an arm picks up a ball.

    Input:
        data: the world as the controller imagines it.
        memory: what practice_reaching found.
        ball: (x, y, z) in metres.

    Output:
        plan: (hover pose, grab pose), or None if the ball is out of reach.
    """
    for slant in SLANTS:
        for guess in good_guesses(memory, arm, ball, slant):
            for twist in twists:
                grab = solve_joint_angles(model, arm, ball, slant, guess, twist)
                if not grab or would_bump(model, data, arm, grab, nudge):
                    continue
                hover = plan_hover(model, arm, ball, slant, grab, twist)
                if hover:
                    return hover, grab
    return None


def plan_pass(model, memory, side):
    """Plan how the middle arm puts a ball down for a side arm.

    Output:
        plan: (hover pose, put-down pose), or None.
    """
    down = np.array([*PASS_SPOTS[side], arena.BALL_RADIUS + 0.004])

    # keep the finger that doesn't move on the outside, or it knocks the ball back to the middle
    if side == "left":
        twist = 1.57
    else:
        twist = 4.71

    for slant in SLANTS:
        for guess in good_guesses(memory, "middle", down, slant):
            place = solve_joint_angles(model, "middle", down, slant, guess, twist, "grip")
            if not place:
                continue
            for height in (0.10, 0.07, 0.05):
                above = down + [0, 0, height]
                hover = solve_joint_angles(model, "middle", above, slant, place[:4], twist, "grip")
                if hover:
                    return hover, place
    return None


def with_hand(pose, hand):
    """Copy a pose, but with the hand this far open."""
    return [*pose[:5], hand]


class Controller:
    """Plays one turn by moving the simulated arms directly. controller_online.py does it with real commands."""

    def __init__(self, model, data, viewer=None, seed=0):
        self.model = model
        self.data = data
        self.viewer = viewer
        self.lens = mujoco.Renderer(model, camera.HEIGHT, camera.WIDTH)
        self.imagined = mujoco.MjData(model)    # where the controller thinks everything is

        self.memory = practice_reaching(model)
        self.passes = {side: plan_pass(model, self.memory, side) for side in PASS_SPOTS}
        arena.scatter_balls(model, data, np.random.default_rng(seed))

        self.score = 0.0
        self.most_at_once = 0                   # balls past the line at the same time, this round
        self.number_passed = 0                  # this round
        self.rounds = []
        self.misses = {arm: 0 for arm in ARMS}  # in a row, for each arm
        self.turn_ends = data.time + PLAY_SECONDS

    # moving

    def run(self, seconds):
        """Let time pass and add up the points."""
        steps_per_picture = 8
        for step in range(int(seconds / self.model.opt.timestep)):
            began = time.time()
            mujoco.mj_step(self.model, self.data)
            rate, scoring = arena.points_per_second(self.data)
            if self.data.time < self.turn_ends:
                self.score += rate * self.model.opt.timestep
            self.most_at_once = max(self.most_at_once, scoring)

            if self.viewer and step % steps_per_picture == 0:
                if not self.viewer.is_running():
                    sys.exit()
                self.viewer.sync()
                spare_time = steps_per_picture * self.model.opt.timestep - (time.time() - began)
                time.sleep(max(0, spare_time))

    def move(self, poses, seconds):
        """Glide arms to new poses, starting and stopping gently.

        Input:
            poses: {arm: six joint angles in radians}.
            seconds: how long to take. 0 means as fast as the motors can go.
        """
        step_seconds = 0.02
        biggest_step = step_seconds * TOP_SPEED
        motors = {}
        start = {}
        for arm in poses:
            motors[arm] = [self.model.actuator(f"{arm}_{name}").id for name in arena.JOINTS]
            start[arm] = self.data.ctrl[motors[arm]].copy()

        number_of_steps = int(seconds / step_seconds)
        step = 0
        arrived = False
        while step < number_of_steps or not arrived:
            step += 1
            part = min(1.0, step / max(1, number_of_steps))
            smooth_part = part * part * (3 - 2 * part)

            arrived = True
            for arm, pose in poses.items():
                now = self.data.ctrl[motors[arm]]
                wanted = start[arm] + smooth_part * (np.array(pose) - start[arm])
                self.data.ctrl[motors[arm]] = now + np.clip(wanted - now, -biggest_step, biggest_step)
                if not np.allclose(self.data.ctrl[motors[arm]], pose):
                    arrived = False
            self.run(step_seconds)

    def fix_sag(self, poses):
        """Correct arms that hang a little low.

        A stretched-out arm sags under its own weight, so the hand misses by a centimetre or two.
        Read how far off each joint is, then aim that much past it.

        Output:
            fixed: {arm: the corrected pose}.
        """
        fixed = {arm: np.array(pose, dtype=float) for arm, pose in poses.items()}
        for _ in range(2):
            self.run(0.15)
            for arm, pose in poses.items():
                error = np.array(pose) - self.joint_angles(arm)
                fixed[arm][:5] += error[:5]
            self.move(fixed, 0.1)
        self.run(0.1)
        return fixed

    # sensing

    def joint_angles(self, arm):
        """Read the arm's joint sensors, in radians. The real rig sends these too."""
        return np.array([self.data.joint(f"{arm}_{name}").qpos[0] for name in arena.JOINTS])

    def take_picture(self):
        """Film the field, the same way the rig does."""
        return camera.take_picture(self.lens, self.data)

    def holding(self, arm):
        """Feel if there's a ball in the hand. If there is, the fingers can't close all the way."""
        told_to = self.data.actuator(f"{arm}_gripper").ctrl[0]
        really_at = self.joint_angles(arm)[5]
        return told_to < OPEN / 2 and really_at - told_to > BALL_IN_HAND

    def look(self):
        """Take a picture and find every ball that isn't in a hand.

        Output:
            balls: list of (x, y, z) spots in metres.
        """
        # put the imagined arms where the real ones are, to know where the hands are
        for arm in ARMS:
            for name, angle in zip(arena.JOINTS, self.joint_angles(arm)):
                self.imagined.joint(f"{arm}_{name}").qpos = angle
            let_arm_flop(self.model, self.imagined, arm)

        held_balls = []
        for arm in ARMS:
            if self.holding(arm):
                held_balls.append(self.imagined.site(f"{arm}_grip").xpos)
        balls = eyes.find_balls(self.take_picture(), held_balls)

        # imagine the balls we saw, and put the ones we didn't see far away
        for number in range(arena.NUMBER_OF_BALLS):
            if number < len(balls):
                spot = balls[number]
            else:
                spot = [9, number, 0]
            self.imagined.joint(f"ball{number}").qpos[:3] = spot
        return balls

    # picking up and passing

    def find_ball(self, arm, balls):
        """Find the closest ball an arm can pick up.

        Output:
            plan: (ball spot, hover pose, grab pose), or None.
        """
        # after a miss, start with a different twist instead of making the same mistake
        twists = np.roll(TWISTS, -self.misses[arm])

        base = arena.ARM_SPOTS[arm]

        # leave balls that lean on the front of the arm's own base. The hand gets stuck on the base
        free = [ball for ball in balls if ball[0] < base[0] or np.linalg.norm(ball[:2] - base) > TOO_CLOSE]
        closest_first = sorted(free, key=lambda ball: np.linalg.norm(ball[:2] - base))

        # if the balls are packed together, allow more pushing the second time
        for nudge in (0.005, 0.02):
            for ball in closest_first:
                plan = plan_grab(self.model, self.imagined, self.memory, arm, ball, nudge, twists)
                if plan:
                    hover, grab = plan
                    return ball, hover, grab
        return None

    def pick_up(self, plans):
        """Pick up a ball with one or more arms at once.

        Input:
            plans: {arm: (ball spot, hover pose, grab pose)}, from find_ball.
        """
        hover = {}
        grab = {}
        for arm, (_, hover_pose, grab_pose) in plans.items():
            hover[arm] = hover_pose
            grab[arm] = grab_pose

        # 1. hover above the ball with the hand open
        self.move({arm: with_hand(pose, OPEN) for arm, pose in hover.items()}, 1.0)

        # 2. reach down around it
        self.move(grab, 0.8)
        grab = self.fix_sag(grab)

        # 3. close the hand
        self.move({arm: with_hand(pose, CLOSED) for arm, pose in grab.items()}, 0.5)

        # 4. lift it up
        self.move({arm: with_hand(pose, CLOSED) for arm, pose in hover.items()}, 0.6)

        # 5. swing it back, shoulder first. Moving everything at once scraped the ball along the wall
        self.move({arm: [pose[0], WIND_UP[1], *pose[2:5], CLOSED] for arm, pose in hover.items()}, 0.6)
        self.move({arm: WIND_UP for arm in plans}, 0.8)

    def pass_ball(self, side):
        """The middle arm puts its ball down where a side arm can reach it."""
        hover, place = self.passes[side]

        # turn while the hand is still high, then come down. Doing both at once knocked the ball out
        self.move({"middle": [hover[0], WIND_UP[1], *hover[2:5], CLOSED]}, 1.2)
        self.move({"middle": with_hand(hover, CLOSED)}, 0.6)

        # put it down and let go
        self.move({"middle": with_hand(place, CLOSED)}, 1.0)
        self.run(0.3)
        self.move({"middle": with_hand(place, OPEN)}, 0.5)

        # get out of the way
        self.move({"middle": with_hand(hover, OPEN)}, 0.8)
        self.move({"middle": WIND_UP}, 1.0)

    def plan_pickups(self, empty_arms, missed_balls):
        """Choose a different ball for every empty arm.

        Input:
            empty_arms: arms without a ball.
            missed_balls: spots of balls we just failed to pick up, to leave alone for now.

        Output:
            plans: {arm: plan}, only for arms that can reach a ball.
        """
        balls = self.look()
        taken = list(missed_balls)
        plans = {}

        # the side arms choose first, because the middle arm can reach the most
        for arm in ("left", "right", "middle"):
            if arm not in empty_arms:
                continue

            free_balls = []
            for ball in balls:
                if all(np.linalg.norm(ball - spot) > 0.04 for spot in taken):
                    free_balls.append(ball)

            plan = self.find_ball(arm, free_balls)
            if plan:
                plans[arm] = plan
                taken.append(plan[0])
        return plans

    def get_balls(self):
        """Pick up and pass until every arm has a ball, or give up after 8 tries."""
        missed_balls = []
        for _ in range(8):
            empty_arms = [arm for arm in ARMS if not self.holding(arm)]
            if not empty_arms:
                return

            plans = self.plan_pickups(empty_arms, missed_balls)
            stuck_sides = [arm for arm in empty_arms if arm not in plans and arm != "middle"]

            if stuck_sides and self.holding("middle"):
                self.pass_ball(stuck_sides[0])
                self.number_passed += 1
            elif plans:
                self.pick_up(plans)
                missed_balls = []
                for arm, plan in plans.items():
                    if self.holding(arm):
                        self.misses[arm] = 0
                    else:
                        self.misses[arm] += 1
                        missed_balls.append(plan[0])
            else:
                self.run(1.0)    # the balls may still be rolling

    # playing

    def play_round(self):
        """Get a ball in every hand, let go together, and wait for the balls to roll back."""
        score_before = self.score
        began = self.data.time
        self.most_at_once = 0
        self.number_passed = 0

        self.move({arm: WIND_UP for arm in ARMS}, 1.0)
        self.run(0.4)            # let the hands finish closing, or they seem full
        self.get_balls()

        ready = [arm for arm in ARMS if self.holding(arm)]
        self.move({arm: [AIM[arm], *WIND_UP[1:]] for arm in ready}, 0.5)
        self.run(0.3)
        self.move({arm: [AIM[arm], *LET_GO[1:]] for arm in ready}, 0.0)
        self.run(5.0)            # the balls roll up, then back down

        points = self.score - score_before
        seconds = self.data.time - began
        self.rounds.append((len(ready), self.number_passed, self.most_at_once, points, seconds))
        print(f"Round {len(self.rounds)}: {len(ready)} arms had a ball, {self.number_passed} passed across, "
              f"{self.most_at_once} scoring at once, {points:.1f} points, {seconds:.0f} seconds")

    def play_turn(self):
        """Play rounds until the time is up."""
        while self.data.time < self.turn_ends:
            self.play_round()
        print(f"Time's up! Final score: {self.score:.0f}")


def test(number_of_games=3):
    """Play full games from different starting layouts, as fast as the computer can go."""
    scores = []
    rounds = []
    for seed in range(number_of_games):
        model, data = arena.start()
        player = Controller(model, data, seed=seed)
        player.play_turn()
        scores.append(round(player.score))
        rounds += player.rounds

    triples = sum(1 for one_round in rounds if one_round[2] == 3)
    seconds = np.mean([one_round[4] for one_round in rounds])
    print(f"\nScores: {scores}. {len(rounds)} rounds, all three balls scored together in {triples} of them, "
          f"{seconds:.0f} seconds per round on average")


def watch():
    """Play one game in a 3D window."""
    model, data = arena.start()
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        arena.point_window_at_field(viewer)
        player = Controller(model, data, viewer)
        player.play_turn()
        while viewer.is_running():
            time.sleep(0.1)


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        watch()

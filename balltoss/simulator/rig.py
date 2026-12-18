"""
The simulated robots and the rules: this file takes the commands and moves the arms.

1. start: wake up an arm. It answers with a session ID and where the joints are.
2. target: move the six joints to these positions. Keep sending these, or the arm stops.
3. stop: stop the arm where it is.
4. release: switch the motors off, so the arm goes limp.

These are the same commands as comma's rig. There is no "pick up" command: that's the player's job.
The rig also writes down every throw that scored, so the replay can jump to it.
"""

import secrets
import threading
import time

import mujoco
import numpy as np

import arena
import ticks

ARMS = list(arena.ARM_SPOTS)
PLAY_SECONDS = 270             # one turn is 4.5 minutes
SILENCE = 0.4                  # an arm stops if it hears nothing for this many seconds
TICK = 0.02                    # move the world along in steps of this many seconds

# degrees per second
USUAL_SPEED = 180
TOP_SPEED = 300                # a guess

# FROM COMMA'S OWN CODE: why the real arms move so gently, whatever speed the player asks for
# https://github.com/commaai/openpilot/pull/39342, tools/arm_teleop/device.py
ACCELERATION = 2000            # how quickly a motor speeds up, in ticks per second, every second
FURTHEST_AHEAD = 100           # a motor is never told to go further than this many ticks from where it is

THROW_OVER = 1.0               # seconds with no ball past the line before a throw counts as finished


class Problem(Exception):
    """Something the player did wrong, with the web error number to send back."""

    def __init__(self, number, text):
        super().__init__(text)
        self.number = number


class Rig:
    """Three simulated arms, six balls, the score and the clock."""

    def __init__(self):
        # several threads use the rig, so each one has to hold this lock while it does
        self.lock = threading.RLock()
        self.model = arena.build()

        # where each arm's motors and joints are in MuJoCo's lists
        self.motors = {}
        self.joints = {}
        self.limits = {}
        for arm in ARMS:
            self.motors[arm] = [self.model.actuator(f"{arm}_{name}").id for name in arena.JOINTS]
            self.joints[arm] = [self.model.joint(f"{arm}_{name}").qposadr[0] for name in arena.JOINTS]
            self.limits[arm] = ticks.limits(self.model, arm)
        self.full_strength = self.model.actuator_forcerange.copy()

        # make a field to look at, but nobody is playing yet
        self.new_turn("nobody")
        self.ends = 0

    def new_turn(self, player_name):
        """Start again: fresh balls, folded arms, zero points and 4.5 minutes on the clock."""
        with self.lock:
            self.data = mujoco.MjData(self.model)
            for arm in ARMS:
                self.data.qpos[self.joints[arm]] = arena.REST
                self.data.ctrl[self.motors[arm]] = arena.REST
            self.model.actuator_forcerange[:] = self.full_strength
            arena.scatter_balls(self.model, self.data, np.random.default_rng())

            self.id = "practice-" + secrets.token_hex(3)
            self.token = secrets.token_hex(8)
            self.player_name = player_name
            self.begins = time.time()
            self.ends = self.begins + PLAY_SECONDS
            self.cancelled = False

            self.score = 0.0
            self.rate = 0.0            # points per second right now
            self.scoring = 0           # balls past the line right now

            self.sessions = {arm: None for arm in ARMS}
            self.targets = {arm: np.array(arena.REST) for arm in ARMS}
            self.asked = {arm: np.array(arena.REST) for arm in ARMS}     # what the motors are told right now
            self.motor_speeds = {arm: np.zeros(6) for arm in ARMS}       # radians per second
            self.throws = []                                             # see notice_throws
            self.throw = None                                            # the throw going on right now

    def is_playing(self):
        """Check that there's still time on the clock."""
        return time.time() < self.ends

    def cancel(self):
        """End the turn early, without saving the score."""
        with self.lock:
            self.cancelled = True
            self.ends = time.time()

    def positions(self, arm):
        """Read where the six joints of an arm are, in ticks."""
        return ticks.to_ticks(arm, self.data.qpos[self.joints[arm]]).tolist()

    def keep_going(self):
        """Keep the physics running in real time, forever."""
        steps = round(TICK / self.model.opt.timestep)
        next_tick = time.time()
        while True:
            if self.is_playing():
                with self.lock:
                    for arm in ARMS:
                        self.move_towards_target(arm)
                    mujoco.mj_step(self.model, self.data, nstep=steps)
                    self.rate, self.scoring = arena.points_per_second(self.data)
                    self.score += self.rate * TICK
                    self.notice_throws()

            # if the computer fell behind, don't rush to catch up
            next_tick = max(next_tick + TICK, time.time() - 0.2)
            time.sleep(max(0, next_tick - time.time()))

    def notice_throws(self):
        """Write down every throw that scored.

        1. A throw starts when a ball crosses the line.
        2. It ends when no ball has been past the line for a second.
        3. Write down when it started, how many balls crossed together, and the points it made.
        """
        now = time.time() - self.begins
        if self.scoring and self.throw is None:
            self.throw = {"time": round(now, 1), "balls": 0, "score_before": self.score}
        if self.throw is None:
            return

        self.throw["balls"] = max(self.throw["balls"], self.scoring)
        if self.scoring:
            self.throw["last_scoring"] = now
        elif now - self.throw["last_scoring"] > THROW_OVER:
            self.finish_throw()

    def finish_throw(self):
        """Write down the throw that's going on, with the points it made."""
        if self.throw is None:
            return
        self.throws.append({
            "time": self.throw["time"],
            "balls": self.throw["balls"],
            "points": round(self.score - self.throw["score_before"], 1),
        })
        self.throw = None

    def move_towards_target(self, arm):
        """Move an arm's motors a little closer to its target, the way comma's code does."""
        session = self.sessions[arm]
        if session is None:
            return

        # the player went quiet, so stop here
        if time.time() - session["last_heard"] > SILENCE:
            self.sessions[arm] = None
            return

        top_speed = np.radians(session["speed"])
        self.asked[arm] = self.next_request(arm, top_speed)
        self.turn_motors(arm, top_speed)

    def next_request(self, arm, top_speed):
        """Work out where to tell the motors to go next.

        1. Step towards the target, no faster than the player's speed.
        2. Stay close to where the joints really are.

        Output:
            request: six joint positions, in radians.
        """
        biggest_step = top_speed * TICK
        to_go = self.targets[arm] - self.asked[arm]
        request = self.asked[arm] + np.clip(to_go, -biggest_step, biggest_step)

        really_at = self.data.qpos[self.joints[arm]]
        furthest_ahead = FURTHEST_AHEAD * ticks.ONE_TICK
        return np.clip(request, really_at - furthest_ahead, really_at + furthest_ahead)

    def turn_motors(self, arm, top_speed):
        """Turn the motors towards the request. Like real motors, they speed up and slow down gently."""
        motors_at = self.data.ctrl[self.motors[arm]]
        to_go = self.asked[arm] - motors_at
        distance = np.abs(to_go)
        acceleration = ACCELERATION * ticks.ONE_TICK

        # like braking a car: the closer it is, the slower it has to go to stop in time
        fastest = np.minimum(top_speed, np.sqrt(2 * acceleration * distance))
        wanted_speed = np.sign(to_go) * fastest

        # don't go past the request in one step
        wanted_speed = np.clip(wanted_speed, -distance / TICK, distance / TICK)

        # the speed can only change a little each step
        biggest_change = acceleration * TICK
        change = wanted_speed - self.motor_speeds[arm]
        self.motor_speeds[arm] = self.motor_speeds[arm] + np.clip(change, -biggest_change, biggest_change)
        self.data.ctrl[self.motors[arm]] = motors_at + self.motor_speeds[arm] * TICK

    def command(self, order):
        """Carry out one command from the player.

        Input:
            order: the player's message, like {"op": "start", "arm": "left"}.

        Output:
            answer: the message to send back.
        """
        if not self.is_playing():
            raise Problem(403, "Device access is available only during your reserved play window")

        op = order.get("op")
        arm = order.get("arm")
        with self.lock:
            if op in ("stop", "release") and arm == "all":
                for each_arm in ARMS:
                    self.stop(each_arm, op)
                return {"ok": True}

            if arm not in ARMS:
                raise Problem(400, "arm must be left, middle or right")
            if op == "start":
                return self.start(arm, order.get("speed"))
            if op == "target":
                return self.target(arm, order)
            if op in ("stop", "release"):
                self.stop(arm, op)
                return {"ok": True}

        raise Problem(400, "op must be start, target, stop or release")

    def start(self, arm, speed):
        """Wake up an arm, so it listens to targets.

        Input:
            arm: "left", "middle" or "right".
            speed: degrees per second, or None for the usual speed.

        Output:
            answer: the session ID, the joint positions and how far each joint can turn.
        """
        if speed is None:
            speed = USUAL_SPEED
        if not isinstance(speed, (int, float)) or not 0 < speed <= TOP_SPEED:
            raise Problem(400, f"speed must be above 0 and at most {TOP_SPEED}")
        if self.sessions[arm]:
            raise Problem(409, f"{arm} is already active")

        # motors on, holding the arm where it is now
        motors = self.motors[arm]
        self.model.actuator_forcerange[motors] = self.full_strength[motors]
        self.targets[arm] = self.data.qpos[self.joints[arm]].copy()
        self.data.ctrl[motors] = self.targets[arm]
        self.asked[arm] = self.targets[arm].copy()
        self.motor_speeds[arm] = np.zeros(6)

        session_id = secrets.token_hex(8)
        self.sessions[arm] = {
            "id": session_id,
            "next_sequence": 0,
            "last_heard": time.time(),
            "speed": speed,
        }
        return {"session": session_id, "positions": self.positions(arm), "limits": self.limits[arm]}

    def target(self, arm, order):
        """Set where an arm should move to.

        Input:
            arm: "left", "middle" or "right".
            order: holds the session ID, the sequence number (0, 1, 2, ...) and six positions in ticks.
        """
        session = self.sessions[arm]
        if session is None or order.get("session") != session["id"]:
            raise Problem(409, "Session stopped or not started")
        if order.get("sequence") != session["next_sequence"]:
            raise Problem(409, f"Expected sequence {session['next_sequence']}")

        positions = order.get("positions")
        if not isinstance(positions, list) or len(positions) != 6:
            raise Problem(400, "positions must be 6 numbers from 0 to 4095")
        for position in positions:
            if not isinstance(position, (int, float)) or not 0 <= position <= 4095:
                raise Problem(400, "positions must be 6 numbers from 0 to 4095")

        # never turn a joint further than it can go
        lowest, highest = np.array(self.limits[arm]).T
        self.targets[arm] = ticks.to_radians(arm, np.clip(positions, lowest, highest))

        session["next_sequence"] += 1
        session["last_heard"] = time.time()
        return {"ok": True}

    def stop(self, arm, op):
        """Stop an arm where it is. With "release", also switch its motors off."""
        self.sessions[arm] = None
        if op == "release":
            self.model.actuator_forcerange[self.motors[arm]] = 0

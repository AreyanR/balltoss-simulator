"""
The same controller as controller.py, but it plays through the server with the real commands.

1. Start a turn and wake up all three arms.
2. In the background: watch the video, read the joints and the score, and send each arm's target 20 times a second.
3. Let controller.py do all the thinking.
4. After every move, wait for the arms to get there. The real motors speed up and slow down gently.

Start the simulator first:   python balltoss/simulator/server.py
Then, in another terminal:   python balltoss/controllers/controller_online.py
"""

import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

import av
import numpy as np
from websockets.sync.client import connect

# our controller script borrows the field's measurements and the camera's lens from the simulator folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))

import arena
import controller
import ticks

SITE = os.environ.get("BALLTOSS_SITE", "127.0.0.1:8000")
PLAYER_NAME = os.environ.get("BALLTOSS_NAME", "Demo")
SPEED = 300                    # degrees per second, the fastest the rig allows. The contest winner used it too
# an arm has arrived when every joint is this close, in radians. holding() needs the hand all the way there
CLOSE_ENOUGH = np.radians([3, 3, 3, 3, 3, 0.2])
STILL = np.radians(0.5)        # a joint moving less than this in 0.1 seconds isn't moving
STILL_FOR = 0.4                # seconds. A motor can take a moment to start, so one still moment isn't enough
LONGEST_WAIT = 3.0             # seconds. An arm that bumped into something may never get there


class Connection:
    """Keeps talking to the rig in the background."""

    def __init__(self, site, player_name):
        self.site = site
        self.token = ""
        self.playing = True

        # start a turn
        line = http.client.HTTPConnection(site, timeout=5)
        turn = self.ask(line, "POST", "/api/reservations", {"github_username": player_name})
        self.page = f"/api/reservations/{turn['id']}"
        self.token = turn["token"]
        self.seconds_left = turn["end"] - turn["server_time"]

        # what we know, kept up to date by the background jobs
        self.goals = {}                # {arm: the six ticks we want it at}
        self.positions = {}            # {arm: the six ticks it says it's at}
        self.picture = None
        self.picture_number = 0
        self.score = 0.0
        self.scoring = 0

        for job in (self.watch_video, self.watch_score, self.read_joints):
            threading.Thread(target=job, daemon=True).start()
        for arm in controller.ARMS:
            threading.Thread(target=self.drive, args=(arm,), daemon=True).start()

        # wait for the first picture and the first joint positions
        while self.picture is None or len(self.positions) < 3:
            time.sleep(0.05)

    def ask(self, line, method, page, message=None):
        """Send one request.

        Output:
            result: the rig's answer, or None if it said no.
        """
        body = None
        if message is not None:
            body = json.dumps(message)
        line.request(method, page, body, {"Authorization": f"Bearer {self.token}"})
        answer = line.getresponse()
        result = json.loads(answer.read())

        # time's up, or someone else started a turn
        if answer.status in (401, 403, 404):
            self.playing = False
        if answer.status != 200:
            return None
        return result

    def drive(self, arm):
        """Send an arm's goal 20 times a second. If the arm stopped listening, wake it up again."""
        line = http.client.HTTPConnection(self.site, timeout=5)
        page = f"{self.page}/command"
        session = None
        sequence = 0

        while self.playing:
            if session is None:
                answer = self.ask(line, "POST", page, {"op": "start", "arm": arm, "speed": SPEED})
                if answer:
                    session = answer["session"]
                    sequence = 0
            else:
                # with no goal yet, hold still
                goal = self.goals.get(arm, self.positions.get(arm))
                if goal:
                    answer = self.ask(line, "POST", page, {
                        "op": "target",
                        "arm": arm,
                        "session": session,
                        "sequence": sequence,
                        "positions": goal,
                    })
                    if answer:
                        sequence += 1
                    else:
                        session = None
            time.sleep(0.05)

    def read_joints(self):
        """Ask where every joint is, about 20 times a second."""
        line = http.client.HTTPConnection(self.site, timeout=5)
        while self.playing:
            answer = self.ask(line, "GET", f"{self.page}/status")
            if answer:
                for arm, news in answer["arms"].items():
                    self.positions[arm] = news["positions"]
            time.sleep(0.04)

    def watch_score(self):
        """Keep the score up to date. The same feed has ball positions, but this controller uses the video."""
        with connect(f"ws://{self.site}/api/live/overlay") as feed:
            for message in feed:
                news = json.loads(message)
                self.score = news["score"]
                self.scoring = len(news["scoring_area_balls"])

    def watch_video(self):
        """Turn the live video into pictures."""
        decoder = av.CodecContext.create("h264", "r")
        decoder.thread_count = 1       # more threads would make the picture arrive later
        with connect(f"ws://{self.site}/api/live/video", max_size=None) as feed:
            for packet in feed:
                for frame in decoder.decode(av.Packet(packet)):
                    self.picture = frame.to_ndarray(format="rgb24")
                    self.picture_number += 1


class OnlineController(controller.Controller):
    """Thinks like controller.Controller, but moves and looks through the connection.

    self.data is only a notebook here: it holds where we want the arms, not where anything really is.
    """

    def __init__(self, site, player_name):
        model, notebook = arena.start()
        super().__init__(model, notebook)    # practise reaching before the clock starts
        for arm in controller.ARMS:
            for joint, angle in zip(arena.JOINTS, arena.REST):
                notebook.actuator(f"{arm}_{joint}").ctrl = angle

        self.rig = Connection(site, player_name)
        self.began = time.time() - notebook.time
        self.turn_ends = notebook.time + self.rig.seconds_left

    def run(self, seconds):
        """Send the goals from the notebook and wait, instead of running the physics ourselves."""
        for arm in controller.ARMS:
            goal = [self.data.actuator(f"{arm}_{name}").ctrl[0] for name in arena.JOINTS]
            self.rig.goals[arm] = ticks.to_ticks(arm, goal).tolist()

        stop = time.time() + seconds
        while True:
            self.score = self.rig.score
            self.most_at_once = max(self.most_at_once, self.rig.scoring)
            if not self.rig.playing:
                self.data.time = self.turn_ends
                return

            self.data.time = time.time() - self.began
            time_left = stop - time.time()
            if time_left <= 0:
                return
            time.sleep(min(time_left, 0.05))

    def move(self, poses, seconds):
        """Move like controller.Controller, then wait for the arms to get there.

        "As fast as possible" (0 seconds) is different: it sends the final pose in one message and lets
        the rig limit the speed. Sending lots of small steps made letting go too slow, and balls stopped
        short of the line.
        """
        if seconds > 0:
            super().move(poses, seconds)
            self.wait_to_arrive(poses)
            return

        longest = 0.0
        for arm, pose in poses.items():
            for name, angle, speed in zip(arena.JOINTS, pose, controller.TOP_SPEED):
                motor = self.data.actuator(f"{arm}_{name}")
                longest = max(longest, abs(angle - motor.ctrl[0]) / speed)
                motor.ctrl = angle
        self.run(longest)

    def wait_to_arrive(self, poses):
        """Wait until every arm is at its pose, or has stopped for a moment.

        A hand closing on a ball stops early, so stopping counts as arriving too.
        """
        give_up = time.time() + LONGEST_WAIT
        before = {arm: self.joint_angles(arm) for arm in poses}
        still_since = time.time()
        while time.time() < give_up and self.rig.playing:
            self.run(0.1)
            arrived = True
            moving = False
            for arm, pose in poses.items():
                now = self.joint_angles(arm)
                if np.any(np.abs(np.array(pose) - now) > CLOSE_ENOUGH):
                    arrived = False
                if np.any(np.abs(now - before[arm]) > STILL):
                    moving = True
                before[arm] = now

            if moving:
                still_since = time.time()
            if arrived or time.time() - still_since > STILL_FOR:
                return

    def joint_angles(self, arm):
        """The joint positions the rig sent us, in radians."""
        return ticks.to_radians(arm, self.rig.positions[arm])

    def take_picture(self):
        """Wait for a picture that was taken after we stopped moving."""
        first_number = self.rig.picture_number
        while self.rig.picture_number < first_number + 4 and self.rig.playing:
            time.sleep(0.01)
        return self.rig.picture


if __name__ == "__main__":
    player = OnlineController(SITE, PLAYER_NAME)
    player.play_turn()

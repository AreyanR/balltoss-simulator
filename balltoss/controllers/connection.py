"""
The setup for example_controller.py: start a turn and send messages to the simulator.

1. Importing this file starts a 4.5-minute turn.
2. command() sends exactly the message you give it. It adds no shortcuts.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

from websockets.sync.client import connect

SITE = os.environ.get("BALLTOSS_SITE", "127.0.0.1:8000")


class Refused(SystemExit):
    """The simulator said no. This ends the script with a message, unless the script catches it."""


def ask(page, message=None, token=""):
    """Send a message to the simulator.

    Input:
        page: the end of the web address.
        message: what to send. None means "just looking".
        token: the secret that proves it's your turn.

    Output:
        answer: what the simulator said back.
    """
    body = None
    if message is not None:
        body = json.dumps(message).encode()
    request = urllib.request.Request(f"http://{SITE}{page}", body, {"Authorization": f"Bearer {token}"})

    try:
        with urllib.request.urlopen(request, timeout=5) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as problem:
        raise Refused("The simulator said no: " + json.load(problem)["error"])
    except urllib.error.URLError:
        sys.exit("The simulator isn't open. Double-click START.bat first, then run this again.")


# the website starts the turn itself, and passes on the ticket. Otherwise ask for a new one
if "BALLTOSS_ID" in os.environ:
    turn = {"id": os.environ["BALLTOSS_ID"], "token": os.environ["BALLTOSS_TOKEN"]}
    turn["end"] = ask(f"/api/reservations/{turn['id']}", token=turn["token"])["end"]
else:
    turn = ask("/api/reservations", {"github_username": "Simple controller"})
print("Got a turn. ID:", turn["id"])


def command(message):
    """Send one command to the arms: start, target, stop or release."""
    return ask(f"/api/reservations/{turn['id']}/command", message, turn["token"])


def score():
    """Ask for the score so far."""
    return ask(f"/api/reservations/{turn['id']}", token=turn["token"])["score"]


def time_left():
    """How many seconds are left in this turn."""
    return turn["end"] - time.time()


def see_balls():
    """Ask where the balls are in the camera picture.

    Output:
        balls: {name: (column, row)}, counted from the top left.
    """
    with connect(f"ws://{SITE}/api/live/overlay") as feed:
        things = json.loads(feed.recv())["objects"]

    balls = {}
    for name, thing in things.items():
        if name.startswith("ball"):
            column, row = thing["center"]
            balls[name] = (round(column), round(row))
    return balls

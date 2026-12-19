"""
The server: start this file to open the simulator.

1. Run the simulated robots (rig.py).
2. Send live video and ball positions to everyone who is watching (class Broadcast).
3. Run the controller script you choose on the website (class ControllerRunner).
4. Answer the same web addresses as comma's rig, and show the website (class Messages).
5. Open the 3D window when the website asks for it (class Window).

Start it:                  python balltoss/simulator/server.py
Without any windows:       python balltoss/simulator/server.py --hidden
Without the delay:         python balltoss/simulator/server.py --lag 0
"""

import argparse
import ast
import atexit
import base64
import hashlib
import json
import os
import queue
import re
import shutil
import struct
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av
import mujoco
import mujoco.viewer

import arena
import camera
import rig as robots
import saves
from rig import ARMS, Problem

CODE_FOLDER = Path(__file__).resolve().parent
PICTURES_PER_SECOND = 20
JOINT_NAMES = ["Shoulder pan", "Shoulder lift", "Elbow", "Wrist flex", "Wrist roll", "Gripper"]
BIGGEST_MESSAGE = 100_000      # bytes

# any controller script can connect with these. It's no secret, because only this computer can connect
PRACTICE_ID = "practice"
PRACTICE_TOKEN = "practice"
QUIET = 15                     # seconds without a message before the next one starts a new turn

# comma's robots were played over the internet, so everything arrived a little late
USUAL_LAG = 95                 # milliseconds, for commands
CAMERA_LAG = 30                # milliseconds more for the video and ball positions. 126 in total, the middle of i-jared's 202 real samples

# the kinds of WebSocket messages, with the numbers every browser uses
TEXT, BINARY, GOODBYE, STILL_THERE, YES = 1, 2, 8, 9, 10


def websocket_message(kind, content):
    """Wrap bytes the way browsers expect a WebSocket message to look."""
    size = len(content)
    if size < 126:
        size_bytes = bytes([size])
    elif size < 65536:
        size_bytes = struct.pack(">BH", 126, size)
    else:
        size_bytes = struct.pack(">BQ", 127, size)
    return bytes([0x80 | kind]) + size_bytes + content


class Broadcast:
    """Sends the live video and the live ball positions to everyone who is watching."""

    def __init__(self, rig, lag):
        self.rig = rig
        self.lag = lag                     # seconds
        self.on_the_way = queue.Queue()    # messages that are waiting to be late enough
        self.watchers = {"video": set(), "overlay": set()}
        self.sending = threading.Lock()    # so two messages never get mixed together
        self.recorder = None
        self.reports_sent = 0

    def send(self, channel, kind, content):
        """Send one message to everyone watching "video" or "overlay"."""
        message = websocket_message(kind, content)
        with self.sending:
            for watcher in list(self.watchers[channel]):
                try:
                    watcher.sendall(message)
                except OSError:
                    self.watchers[channel].discard(watcher)

    def send_with_lag(self, channel, kind, content):
        """Send a message late, like the real internet. deliver() sends it when it's time."""
        self.on_the_way.put((time.time() + self.lag, channel, kind, content))

    def deliver(self):
        """Send the waiting messages in order, each at its own time, forever."""
        while True:
            when, channel, kind, content = self.on_the_way.get()
            time.sleep(max(0, when - time.time()))
            self.send(channel, kind, content)

    def take_picture(self, lens, copy):
        """Film the field as it is right now.

        Input:
            lens: a mujoco.Renderer.
            copy: a private copy of the world, so the physics doesn't have to wait for the camera.

        Output:
            picture: (720, 960, rgb: 0-255).
        """
        with self.rig.lock:
            copy.qpos[:] = self.rig.data.qpos
        mujoco.mj_forward(self.rig.model, copy)
        return camera.take_picture(lens, copy)

    def make_encoder(self):
        """Make the thing that squeezes pictures into H.264 video, like the real rig sends."""
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width = camera.WIDTH
        encoder.height = camera.HEIGHT
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, PICTURES_PER_SECOND)
        encoder.framerate = Fraction(PICTURES_PER_SECOND)
        encoder.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "20", "g": "20"}
        return encoder

    def send_video(self):
        """Film and send 20 pictures a second, forever."""
        lens = mujoco.Renderer(self.rig.model, camera.HEIGHT, camera.WIDTH)
        copy = mujoco.MjData(self.rig.model)
        encoder = None
        count = 0
        old_watchers = set()

        while True:
            began = time.time()
            playing = self.record_replay(lens, copy)

            watchers = set(self.watchers["video"])
            if watchers:
                # someone new can't join halfway through a video, so start a new one
                if encoder is None or watchers - old_watchers:
                    encoder = self.make_encoder()
                    count = 0

                picture = av.VideoFrame.from_ndarray(self.take_picture(lens, copy), format="rgb24")
                picture.pts = count
                count += 1
                for packet in encoder.encode(picture.reformat(format="yuv420p")):
                    self.send_with_lag("video", BINARY, bytes(packet))
            else:
                encoder = None
            old_watchers = watchers

            # check less often when there's nothing to film
            if watchers or playing:
                wait = 1 / PICTURES_PER_SECOND
            else:
                wait = 0.1
            time.sleep(max(0, wait - (time.time() - began)))

    def record_replay(self, lens, copy):
        """Add one picture to the replay of the current turn.

        Output:
            playing: True while someone is playing.
        """
        rig = self.rig
        with rig.lock:
            turn_id = rig.id
            player_name = rig.player_name
            score = rig.score
            begins = rig.begins
            cancelled = rig.cancelled
            playing = rig.is_playing()

        # the turn was cancelled, or replaced by a new one before it was over
        if self.recorder and (self.recorder.turn_id != turn_id or cancelled):
            self.recorder.throw_away()
            self.recorder = None

        # time is up
        if self.recorder and not playing:
            self.recorder.finish()
            self.recorder = None
            with rig.lock:
                rig.finish_throw()
                throws = list(rig.throws)
            saves.add_score(player_name, score, turn_id, throws)
            print(f"{player_name} finished with {score:.1f} points")

        if playing:
            if self.recorder is None:
                self.recorder = saves.Recorder(turn_id, camera.WIDTH, camera.HEIGHT)
            self.recorder.add(self.take_picture(lens, copy), time.time() - begins)
        return playing

    def send_overlay(self):
        """Send the score and where everything is in the picture, 10 times a second, forever."""
        rig = self.rig
        copy = mujoco.MjData(rig.model)

        while True:
            time.sleep(0.1)
            if not self.watchers["overlay"]:
                continue

            now = time.time()
            with rig.lock:
                copy.qpos[:] = rig.data.qpos
                report = {
                    "round": rig.id,
                    "captured_at": now,
                    "t": now - rig.begins,
                    "score": rig.score,
                    "rate_per_second": rig.rate,
                    "multiplier": 10 ** max(0, rig.scoring - 1),
                    "ends": rig.ends,
                    "player": rig.player_name,
                }
            mujoco.mj_forward(rig.model, copy)

            things = camera.describe_balls(rig.model, copy)
            scoring_balls = []
            for name, ball in things.items():
                if ball["scoring"]:
                    scoring_balls.append(name)
            things["arms"] = camera.describe_arms(rig.model, copy)

            self.reports_sent += 1
            report["frame"] = self.reports_sent
            report["line"] = [[271, 236], [689, 228]]    # the red line in the picture
            report["scoring_area_balls"] = scoring_balls
            report["objects"] = things
            self.send_with_lag("overlay", TEXT, json.dumps(report).encode())


class ControllerRunner:
    """
    Runs the controller script whose folder you choose on the website. It connects like any other player.

    1. Ask for a folder, with the normal Windows window for it.
    2. List the code files in it, and guess which one starts the controller.
    3. Run that file, and tell it where the simulator is.
    """

    LANGUAGES = {".py": "python", ".mjs": "node", ".js": "node"}
    USUAL_STARTS = ["run_slot", "main", "run", "start", "bot", "example_controller", "controller", "index", "play"]
    SKIP = {"node_modules", "__pycache__", "venv", "env", "site-packages"}
    DEEPEST = 3                            # how many folders deep to look for code
    MOST_FILES = 100
    OUTPUT_FILE = saves.FOLDER / "controller_output.txt"

    # stops a Node.js controller script from connecting to anything that isn't on this computer
    GUARD = CODE_FOLDER / "only_local.mjs"

    # its own small program, because a window has to run in a program's main thread
    ASK_FOR_FOLDER = """
import tkinter, tkinter.filedialog
window = tkinter.Tk()
window.withdraw()
window.attributes("-topmost", True)
print(ascii(tkinter.filedialog.askdirectory(parent=window, title="Choose your controller script's folder")))
"""

    def __init__(self, rig):
        self.rig = rig
        self.process = None
        self.folder = None
        self.files = []
        self.first_file = None
        self.lock = threading.RLock()
        self.asking = threading.Lock()
        atexit.register(self.stop)

    def choose(self):
        """Let the person at this computer pick a folder. Nothing changes if they cancel."""
        if not self.asking.acquire(blocking=False):
            raise Problem(409, "The window to choose a folder is already open")
        try:
            answer = subprocess.run([sys.executable, "-c", self.ASK_FOR_FOLDER], capture_output=True, text=True)
        finally:
            self.asking.release()

        picked = ast.literal_eval(answer.stdout.strip() or "''")
        if picked:
            self.open_folder(Path(picked))

    def open_folder(self, folder):
        """Use the controller script in this folder."""
        files = self.find_code(folder)
        if not files:
            raise Problem(400, f"There's no Python or JavaScript code in {folder.name}")
        with self.lock:
            self.stop()
            self.process = None
            self.folder = folder
            self.files = files
            self.first_file = self.guess_first_file(folder, files)

    def find_code(self, folder):
        """List the code files in a folder, like "src/main.py"."""
        files = []
        for place, folders, names in os.walk(folder):
            depth = len(Path(place).relative_to(folder).parts)
            if depth >= self.DEEPEST:
                folders.clear()
            folders[:] = [name for name in folders if name not in self.SKIP and not name.startswith(".")]
            for name in names:
                if Path(name).suffix in self.LANGUAGES:
                    files.append((Path(place) / name).relative_to(folder).as_posix())
            if len(files) >= self.MOST_FILES:
                break
        return sorted(files)[:self.MOST_FILES]

    def guess_first_file(self, folder, files):
        """Guess which file starts the controller. You can pick another one on the website."""
        # JavaScript projects often say it themselves
        try:
            project = json.loads((folder / "package.json").read_text(encoding="utf8"))
            for word in project["scripts"]["start"].split():
                if word.removeprefix("./") in files:
                    return word.removeprefix("./")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

        for usual in self.USUAL_STARTS:
            for file in files:
                if Path(file).stem == usual:
                    return file
        return files[0]

    def find_program(self, file, site):
        """The program to run for a file, as a list: the program and its options."""
        path = self.folder / file
        if self.LANGUAGES[path.suffix] == "python":
            return [sys.executable, str(path)]

        if shutil.which("node") is None:
            raise Problem(400, "This controller script needs Node.js. Install it, then try again")
        program = ["node", "--import", self.GUARD.as_uri(), str(path)]
        # controller scripts like i-jared's take the address as an option, and use comma's own without it
        if "args.origin" in path.read_text(encoding="utf8", errors="replace"):
            program += ["--origin", f"http://{site}"]
        return program

    def start(self, file, site):
        """Start a new turn, and let the controller script play it.

        Input:
            file: which of the folder's files to run.
            site: the address of this simulator, like "127.0.0.1:8000".
        """
        with self.lock:
            if file not in self.files:
                raise Problem(404, "Choose your controller script's folder first")
            program = self.find_program(file, site)
            self.stop()
            self.rig.new_turn(self.folder.name[:40])
            self.first_file = file

            # the ticket for this turn
            settings = dict(os.environ)
            settings["BALLTOSS_SITE"] = site
            settings["BALLTOSS_ID"] = self.rig.id
            settings["BALLTOSS_TOKEN"] = self.rig.token
            self.OUTPUT_FILE.parent.mkdir(exist_ok=True)
            with open(self.OUTPUT_FILE, "w", encoding="utf8") as output:
                self.process = subprocess.Popen(
                    program,
                    cwd=self.folder,
                    env=settings,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=output,
                )

    def running(self):
        """Check that the controller script is still going."""
        return self.process is not None and self.process.poll() is None

    def stop(self):
        """Stop the controller script, and end its turn."""
        with self.lock:
            if self.running():
                self.process.kill()
                self.process.wait()
                self.process = None
                self.rig.cancel()

    def describe(self):
        """Everything the website shows about the controller."""
        with self.lock:
            crashed = self.process is not None and self.process.poll() not in (None, 0)
            return {
                "folder": self.folder.name if self.folder else None,
                "files": self.files,
                "first_file": self.first_file,
                "running": self.running(),
                "crash": self.last_words() if crashed else None,
            }

    def last_words(self):
        """The last thing the controller script printed, which is usually what went wrong."""
        lines = self.OUTPUT_FILE.read_text(encoding="utf8", errors="replace").split("\n")
        lines = [line.strip() for line in lines if line.strip()]
        return lines[-1][:300] if lines else "It didn't say why"


class Messages(BaseHTTPRequestHandler):
    """Answers web requests. Python makes one of these for every connection."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True         # send small messages right away

    # filled in by serve()
    rig = None
    broadcast = None
    controller = None
    window = None
    lag = 0.0
    practice_turn = None                   # the turn that was started with the practice ID
    last_heard = 0.0                       # when a controller script last used the practice ID
    connecting = threading.Lock()

    def log_message(self, *_):
        """Python calls this for every request. Don't print anything."""

    def answer(self, number, message):
        """Send a message back. Number 200 means it went well."""
        body = json.dumps(message).encode()
        self.send_response(number)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def answer_or_explain(self, work, *details):
        """Do the work and send the result, or say what the controller script did wrong."""
        if self.path.startswith("/api/"):
            time.sleep(self.lag)
        try:
            number, message = 200, work(*details)
        except Problem as problem:
            number, message = problem.number, {"error": str(problem)}
        except (ValueError, KeyError, AttributeError, TypeError) as mistake:
            number, message = 400, {"error": f"Bad request: {mistake}"}
        self.answer(number, message)

    def is_for_this_computer(self):
        """Check the address that was asked for.

        A website that points its own name at this computer is refused.
        """
        host = self.headers.get("Host") or ""
        return re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host) is not None

    def is_from_another_website(self):
        """Browsers say which website a message comes from. Only our own page may send any."""
        sender = self.headers.get("Origin")
        return sender is not None and sender != f"http://{self.headers.get('Host')}"

    def do_GET(self):
        """Someone wants to look at something."""
        if not self.is_for_this_computer():
            self.answer(403, {"error": "Only for this computer"})
        elif self.path == "/":
            self.send_file(CODE_FOLDER / "website.html", "text/html; charset=utf-8")
        elif self.path == "/api/live/video":
            self.start_watching("video")
        elif self.path == "/api/live/overlay":
            self.start_watching("overlay")
        elif self.path.startswith("/replays/") and self.path.endswith(".json"):
            turn_id = self.path.removeprefix("/replays/").removesuffix(".json")
            self.send_file(saves.find_replay(turn_id, ".json"), "application/json")
        elif self.path.startswith("/replays/"):
            turn_id = self.path.removeprefix("/replays/").removesuffix(".mp4")
            self.send_file(saves.find_replay(turn_id), "video/mp4")
        elif self.path.endswith("/recording"):
            self.send_recording()
        else:
            self.answer_or_explain(self.look_up)

    def do_POST(self):
        """Someone wants to change something, like starting a turn or moving an arm."""
        size = int(self.headers.get("Content-Length") or 0)
        if size > BIGGEST_MESSAGE:
            self.close_connection = True
            self.answer(413, {"error": "Too big"})
            return

        body = self.rfile.read(size)
        if not self.is_for_this_computer() or self.is_from_another_website():
            self.answer(403, {"error": "Not allowed from another website"})
            return
        self.answer_or_explain(self.read_and_act, body)

    def look_up(self):
        """Find the answer to a question about the rig, the website or a turn."""
        rig = self.rig

        # for the website
        if self.path == "/box/news":
            return {
                "playing": rig.is_playing(),
                "player": rig.player_name,
                "turn": rig.id,
                "controller": self.controller.describe(),
                "window": self.window.open,
            }

        # anyone may ask these
        if self.path == "/api/leaderboard":
            return {"entries": saves.best_scores()}
        if self.path == "/api/live/arms":
            arms = {}
            for arm in ARMS:
                arms[arm] = {"positions": rig.positions(arm)}
            return {"arms": arms, "joints": JOINT_NAMES}
        if self.path == "/api/slots":
            now = time.time()
            return {
                "server_time": now,
                "slot_seconds": 300,
                "play_seconds": robots.PLAY_SECONDS,
                "down": None,
                "slots": [{"start": now, "available": True}],
                "bookings": [],
            }

        # only the controller script that booked the turn may ask these
        page = self.page_of_my_turn()
        if page == "":
            answer = self.describe_turn()
            answer["id"] = self.path.rpartition("/")[2]    # the same ID the controller script asked with
            return answer
        if page == "/result":
            return {"score": rig.score, "phase": self.describe_turn()["phase"]}
        if page == "/status":
            if not rig.is_playing():
                raise Problem(403, "Device access is available only during your reserved play window")
            arms = {}
            with rig.lock:
                for arm in ARMS:
                    arms[arm] = {"connected": True, "positions": rig.positions(arm), "faults": {}}
            return {"arms": arms}
        raise Problem(404, "Not found")

    def read_and_act(self, body):
        """Read a message and do what it says.

        Input:
            body: the message, as bytes of JSON.

        Output:
            answer: the message to send back.
        """
        message = json.loads(body or b"{}")
        site = f"127.0.0.1:{self.server.server_address[1]}"

        # start a turn right away. The real rig makes you book a time first
        if self.path == "/api/reservations":
            self.controller.stop()
            player_name = str(message.get("github_username") or "someone")[:40]
            self.rig.new_turn(player_name)
            print(f"New turn {self.rig.id} started for {player_name}")
            answer = self.describe_turn()
            answer["token"] = self.rig.token
            return answer

        # for the website
        if self.path == "/box/choose":
            self.controller.choose()
            return {"ok": True}
        if self.path == "/box/play":
            self.controller.start(message["file"], site)
            return {"ok": True}
        if self.path == "/box/stop":
            self.controller.stop()
            return {"ok": True}
        if self.path == "/box/window":
            self.window.wanted.set()
            return {"ok": True}

        # only the controller script that booked the turn may do these
        page = self.page_of_my_turn()
        if page == "/command":
            return self.rig.command(message)
        if page == "/cancel":
            self.rig.cancel()
            return {"ok": True}
        raise Problem(404, "Not found")

    def start_practice(self):
        """Start a turn for whichever controller script uses the practice ID."""
        self.controller.stop()
        self.rig.new_turn("Your controller")
        Messages.practice_turn = self.rig.id
        Messages.last_heard = time.time()
        print(f"New turn {self.rig.id} started for your controller")

    def hear_practice_controller(self):
        """A controller script used the practice ID. If it just connected, start its turn."""
        with self.connecting:
            just_connected = time.time() - self.last_heard > QUIET
            Messages.last_heard = time.time()
            if just_connected:
                self.start_practice()
            elif self.rig.id != self.practice_turn:
                raise Problem(403, f"Another script took over. Wait {QUIET} seconds, then connect again")

    def page_of_my_turn(self):
        """Check the controller script's ID and secret token.

        Output:
            page: what comes after the ID in the address, like "/command".
        """
        _, _, after = self.path.partition("/api/reservations/")
        turn_id, slash, page = after.partition("/")
        token = self.headers.get("Authorization")

        if turn_id == PRACTICE_ID:
            if token != f"Bearer {PRACTICE_TOKEN}":
                raise Problem(401, "Wrong token")
            self.hear_practice_controller()
        elif turn_id != self.rig.id:
            raise Problem(404, "No such reservation")
        elif token != f"Bearer {self.rig.token}":
            raise Problem(401, "Wrong token")
        return slash + page

    def describe_turn(self):
        """The ID, the clock and the score of the current turn."""
        if self.rig.is_playing():
            phase = "active"
        else:
            phase = "completed"
        return {
            "id": self.rig.id,
            "start": self.rig.begins,
            "end": self.rig.ends,
            "phase": phase,
            "score": self.rig.score,
            "server_time": time.time(),
        }

    def send_recording(self):
        """Send the controller script the video of their own turn."""
        try:
            self.page_of_my_turn()
        except Problem as problem:
            self.answer(problem.number, {"error": str(problem)})
            return
        self.send_file(saves.find_replay(self.rig.id), "video/mp4")

    def send_file(self, file, kind):
        """Send the website or a video."""
        if file is None or not file.exists():
            self.answer(404, {"error": "Not found"})
            return

        content = file.read_bytes()
        first = 0
        last = len(content) - 1

        # when you skip around in a video, the browser asks for just a piece of it
        piece = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if piece and int(piece[1]) <= last:
            first = int(piece[1])
            if piece[2]:
                last = min(int(piece[2]), last)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(content)}")
        else:
            self.send_response(200)

        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        self.wfile.write(content[first:last + 1])

    def start_watching(self, channel):
        """Turn this connection into a live feed, called a WebSocket."""
        key = self.headers.get("Sec-WebSocket-Key")
        if not key:
            self.answer(400, {"error": "This address is a WebSocket"})
            return

        # every WebSocket server proves itself by mixing this fixed text into the key
        mixed = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        proof = base64.b64encode(hashlib.sha1(mixed.encode()).digest()).decode()
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", proof)
        self.end_headers()

        watchers = self.broadcast.watchers[channel]
        watchers.add(self.connection)
        try:
            self.wait_for_goodbye(watchers)
        except (OSError, EOFError):
            pass                           # they left without saying goodbye
        watchers.discard(self.connection)
        self.close_connection = True

    def wait_for_goodbye(self, watchers):
        """Answer the watcher's small messages until they leave."""
        while True:
            kind, content = self.read_small_message()
            if kind == STILL_THERE:
                with self.broadcast.sending:
                    self.connection.sendall(websocket_message(YES, content))
            elif kind == GOODBYE:
                with self.broadcast.sending:
                    watchers.discard(self.connection)    # nothing may be sent after a goodbye
                    self.connection.sendall(websocket_message(GOODBYE, content))
                return

    def read_small_message(self):
        """Read one WebSocket message from a watcher.

        Output:
            kind: the number for what kind of message it is.
            content: what it says, as bytes.
        """
        kind, size = self.read_bytes(2)
        size = size & 127
        if size > 125:
            raise EOFError                 # watchers never need to send anything big

        # browsers scramble what they send, so unscramble it
        mask = self.read_bytes(4)
        scrambled = self.read_bytes(size)
        content = bytes(byte ^ mask[number % 4] for number, byte in enumerate(scrambled))
        return kind & 15, content

    def read_bytes(self, size):
        """Read exactly this many bytes, or give up if the watcher left."""
        data = self.rfile.read(size)
        if len(data) < size:
            raise EOFError
        return data


class WebServer(ThreadingHTTPServer):
    """Python's own web server, except that someone hanging up isn't treated as an error."""

    daemon_threads = True
    # on Windows, the usual setting lets two programs share one port without any error, so this one says no to that
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        """Claim the port, and make sure nothing else is already using it."""
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, address):
        """Stay quiet when someone hangs up. Show every other error."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, address)


def serve(port=8000, lag=USUAL_LAG):
    """Start everything in the background.

    Input:
        port: the number at the end of the web address.
        lag: milliseconds of delay to add. 0 means no delay at all.

    Output:
        rig: the simulated robots.
        port: the port it ended up on. If the one asked for is taken, a free one is used instead.
    """
    saves.tidy_up()
    rig = robots.Rig()
    camera_lag = 0
    if lag > 0:
        camera_lag = lag + CAMERA_LAG
    broadcast = Broadcast(rig, camera_lag / 1000)
    Messages.rig = rig
    Messages.broadcast = broadcast
    Messages.controller = ControllerRunner(rig)
    Messages.window = Window(rig)
    Messages.lag = lag / 1000

    # 127.0.0.1 means only this computer can connect
    try:
        web = WebServer(("127.0.0.1", port), Messages)
    except OSError:
        web = WebServer(("127.0.0.1", 0), Messages)     # 0 means any free port
    for job in (rig.keep_going, broadcast.send_video, broadcast.send_overlay, broadcast.deliver, web.serve_forever):
        threading.Thread(target=job, daemon=True).start()
    return rig, web.server_address[1]


class Window:
    """MuJoCo's own 3D window, where you can turn the view around. The website has a button for it."""

    def __init__(self, rig):
        self.rig = rig
        self.wanted = threading.Event()    # the website sets this
        self.open = False

    def keep_showing(self):
        """Open the window whenever the website asks for it. Windows only allows this on the main thread."""
        while True:
            # check now and then, so Ctrl+C still works
            if not self.wanted.wait(0.5):
                continue
            self.open = True
            self.show()
            self.open = False
            self.wanted.clear()

    def show(self):
        """Show the field in a 3D window until it's closed."""
        rig = self.rig
        copy = mujoco.MjData(rig.model)
        with mujoco.viewer.launch_passive(rig.model, copy, show_left_ui=False, show_right_ui=False) as viewer:
            arena.point_window_at_field(viewer)
            while viewer.is_running():
                with rig.lock:
                    copy.qpos[:] = rig.data.qpos
                mujoco.mj_forward(rig.model, copy)
                viewer.sync()
                time.sleep(0.03)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--port", type=int, default=8000)
    options.add_argument("--hidden", action="store_true", help="don't open the website")
    options.add_argument("--lag", type=float, default=USUAL_LAG, help="milliseconds of delay. 0 turns it off")
    chosen = options.parse_args()

    _, port = serve(chosen.port, chosen.lag)
    if port != chosen.port:
        print(f"Port {chosen.port} is taken, so using {port} instead.")
    address = f"http://127.0.0.1:{port}"
    print(f"Balltoss simulator is running at {address}")
    print("Open that address in a browser to watch, or connect a controller script to it. Close it with Ctrl+C.")

    if not chosen.hidden:
        webbrowser.open(address)
    try:
        Messages.window.keep_showing()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

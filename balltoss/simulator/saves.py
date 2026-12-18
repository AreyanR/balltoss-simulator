"""
Saved games: the ten best scores, each with a replay video and a list of its throws.

1. Record every turn while it's being played.
2. When the turn ends, save the score, the video and the throws.
3. Delete the replays that fell out of the top ten.
"""

import json
import os
from fractions import Fraction
from pathlib import Path

import av

FOLDER = Path(__file__).resolve().parents[2] / "saves"
SCORES_FILE = FOLDER / "scores.json"
NUMBER_TO_KEEP = 10
PICTURES_PER_SECOND = 20


def best_scores():
    """Read the saved scores, best first."""
    if not SCORES_FILE.exists():
        return []
    return json.loads(SCORES_FILE.read_text(encoding="utf8"))


def add_score(player_name, score, turn_id, throws):
    """Save a finished turn, if it scored anything.

    Input:
        throws: every throw that scored, from rig.py.
    """
    if score <= 0:
        (FOLDER / f"{turn_id}.mp4").unlink(missing_ok=True)
        return
    (FOLDER / f"{turn_id}.json").write_text(json.dumps(throws), encoding="utf8")

    scores = best_scores()
    scores.append({
        "label": player_name,
        "comment": "",
        "score": round(score, 3),
        "replay": f"/replays/{turn_id}.mp4",
        "throws": f"/replays/{turn_id}.json",
    })
    scores.sort(key=lambda entry: entry["score"], reverse=True)
    scores = scores[:NUMBER_TO_KEEP]

    # write a copy first, so a crash can't ruin the list
    FOLDER.mkdir(exist_ok=True)
    unfinished = SCORES_FILE.with_suffix(".new")
    unfinished.write_text(json.dumps(scores, indent=1), encoding="utf8")
    os.replace(unfinished, SCORES_FILE)

    # delete replays that fell off the list
    turns_to_keep = [Path(entry["replay"]).stem for entry in scores]
    for file in [*FOLDER.glob("*.mp4"), *FOLDER.glob("practice-*.json")]:
        if file.stem not in turns_to_keep:
            file.unlink(missing_ok=True)


def find_replay(turn_id, kind=".mp4"):
    """Find the video or the throws of a turn, or None. It only looks at files that are really in the folder.

    Input:
        kind: ".mp4" for the video, ".json" for the throws.
    """
    for file in FOLDER.glob("*" + kind):
        if file.stem == turn_id:
            return file
    return None


def tidy_up():
    """Delete half-finished videos from when the simulator was closed mid-game."""
    for video in FOLDER.glob("*.part"):
        try:
            video.unlink()
        except OSError:
            pass    # another simulator is still recording this one


class Recorder:
    """Writes one turn to a video file."""

    def __init__(self, turn_id, width, height):
        FOLDER.mkdir(exist_ok=True)
        self.turn_id = turn_id
        self.next_picture = 0
        self.unfinished = FOLDER / f"{turn_id}.part"

        self.file = av.open(str(self.unfinished), "w", format="mp4", options={"movflags": "faststart"})
        self.video = self.file.add_stream(
            "libx264",
            rate=PICTURES_PER_SECOND,
            options={"preset": "veryfast", "crf": "26"},
        )
        self.video.width = width
        self.video.height = height
        self.video.pix_fmt = "yuv420p"
        self.video.time_base = Fraction(1, PICTURES_PER_SECOND)

    def add(self, picture, seconds):
        """Add one picture.

        Input:
            picture: (height, width, rgb: 0-255).
            seconds: how far into the turn it is, so the replay runs at the right speed.
        """
        number = int(seconds * PICTURES_PER_SECOND)
        if number < self.next_picture:
            return

        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = number
        frame.time_base = Fraction(1, PICTURES_PER_SECOND)
        self.file.mux(self.video.encode(frame))
        self.next_picture = number + 1

    def finish(self):
        """Finish the video and give it its real name."""
        self.file.mux(self.video.encode(None))
        self.file.close()
        os.replace(self.unfinished, FOLDER / f"{self.turn_id}.mp4")

    def throw_away(self):
        """Delete the video, because the turn was never finished."""
        self.file.close()
        self.unfinished.unlink(missing_ok=True)

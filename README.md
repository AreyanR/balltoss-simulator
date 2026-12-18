# Balltoss Simulator

A simulator of comma.ai's [balltoss challenge](https://blog.comma.ai/balltoss/): three SO-101 arms on a slope,
getting balls over the line for points.

It answers the same commands as comma's real rig, so a controller script written for the real thing runs here with only the
address changed. The winning controller script, [i-jared's](https://github.com/i-jared/balltoss-bot), runs here unchanged.

## Setup

Needs Python 3.13. Run these in this folder.

Windows:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Mac or Linux:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run it

Windows: double-click `START.bat`, or
```powershell
.venv\Scripts\python.exe balltoss\simulator\server.py
```

Mac: `.venv/bin/mjpython balltoss/simulator/server.py`
Linux: `.venv/bin/python balltoss/simulator/server.py`

The website opens at http://127.0.0.1:8000. Pick a controller script's folder, press Run, and watch it play a 4.5-minute turn.
To try it straight away, pick `balltoss/controllers` and run `example_controller.py`.

## Plug in your own controller script

Pick its folder on the website and press Run. The simulator gives it the address, ID and token.

If your controller script has comma's address written into it, or you run it yourself instead of with the Run button,
change these three things and nothing else:

| | comma's rig | This simulator |
|---|---|---|
| Address | `https://balltoss.comma.ai` | `http://127.0.0.1:8000` |
| ID | the one you booked | `practice` |
| Token | the one you booked | `practice` |

Same rules as the real rig: an arm stops if it hears nothing for 0.4 seconds, and commands and video have the same delay.

## Files

`balltoss/simulator/`
- `server.py`: start this. Controller scripts connect here
- `rig.py`: comma's rules, moves the arms
- `ticks.py`: motor ticks to angles
- `arena.py`: the field, physics and scoring
- `camera.py`: comma's camera view
- `looks.py`, `saves.py`, `website.html`: the look, replays, and the web page

`balltoss/controllers/`
- `controller_online.py`: my controller script, uses `controller.py` and `eyes.py`
- `example_controller.py`: a simple controller script, one arm, one ball at a time. Uses `connection.py`

`robots/so101/`: the arm model.

## Not the same as the real rig

- Built from comma's photos, videos and public code, never tested on the real robot
- It's a bit easier than the real thing
- Nothing breaks or overheats, and the delay never changes
- Ball weight and grip are guesses

## Credits

- The game, photos and videos: [comma.ai](https://blog.comma.ai/balltoss/)
- Motor numbers and rig measurements: [i-jared](https://github.com/i-jared/balltoss-bot). His code has no license, so none of it is included
- SO-101 arm model: [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100), Apache-2.0
- Physics: MuJoCo

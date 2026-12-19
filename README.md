# Balltoss Simulator

A physics simulator of comma.ai's [Balltoss challenge](https://blog.comma.ai/balltoss/): three SO-101 robot arms on a
sloped field, throwing balls past a red line for points. It answers the same commands as comma's real rig, so a
controller script written for the real arms runs here too.

![The contest winner's three-ball throw on comma's real arms, next to the same script in the simulator](docs/three_ball_throw.gif)

*The contest winner's controller script. Left: comma's real arms. Right: the same script in this simulator. These are
two separate three-ball throws, lined up in time.*

**[Read the write-up](https://areyanr.github.io/Portfolio/balltoss/)** for the story and the full videos, or jump to
[Run it](#run-it).

## Results

I ran the contest winner's [controller script](https://github.com/i-jared/balltoss-bot) for 24 full turns, without
changing a line of it.

| | Simulator, 24 turns | Real rig |
|---|---|---|
| Best score | **1,386** | **943** |
| Average score | 518 (median 460) | unknown |
| All three balls past the line together | 23 of 24 turns | yes, in the winning turn |
| Turns above 943 | 4 of 24 | |

Scores swing a lot from turn to turn, from 3 to 1,386 here. Earlier batches of 24 on nearly the same setup averaged 722
and 651, so treat the average as a rough number.

## How it works

The simulator is built on [MuJoCo](https://mujoco.org/), a physics engine. Here's what happens from a script's command to the
video it gets back:

```mermaid
flowchart LR
    A["Controller<br/>script"] --> B["1. server.py<br/>gets command"]
    B --> C["2. rig.py<br/>moves motors"]
    C --> D["3. arena.py<br/>physics, score"]
    D --> E["4. camera.py<br/>films it"]
    E --> F["5. server.py<br/>sends video"]
```

Then the script decides its next move, and it all repeats. The script is a separate program that only talks to the API, the
same as it would with the real rig.

### 1. The command arrives

`server.py` answers the same addresses as comma's rig:

| Address | What it does |
|---|---|
| `POST /api/reservations` | Books a turn. Returns an ID and a secret token |
| `POST /api/reservations/{id}/command` | `start`, `target`, `stop` or `release` an arm |
| `GET /api/reservations/{id}/status` | Joint positions |
| `GET /api/reservations/{id}/result` | Score |
| `WS /api/live/video` | Live H.264 video |
| `WS /api/live/overlay` | Ball outlines, arm outlines and score, as JSON |

- A target is six joint positions, each from 0 to 4095. That's how the real motors count one full turn.
- Targets are numbered, and one that's out of order is refused.
- Each request waits 95 ms first, because the real rig is played over the internet.

### 2. The motors move

An arm doesn't jump to its target. Every 20 ms, `rig.py` moves it a little closer:

```mermaid
flowchart LR
    A["Limit the<br/>speed"] --> B["Stay near the<br/>real joint"]
    B --> C["Speed up and<br/>slow down gently"]
    C --> D["Limit the<br/>motor's power"]
```

The limits come from [comma's own arm code](https://github.com/commaai/openpilot/pull/39342): how fast a motor may speed up,
how far ahead of the joint it may be sent (100 of those 4,096 steps), how much power each joint gets, and that an arm stops
if it hears nothing for 0.4 seconds.

To stop on target without overshooting, a motor's top speed depends on the distance d it has left, like braking a car:

```math
v_{max} = \sqrt{2\,a\,d} \qquad a = 2000\ \text{steps/s}^2
```

The real shoulders are also a bit loose. In comma's video they flop by about 4° to 12°, so the simulated ones do too.

### 3. The physics runs

MuJoCo moves the world forward 500 times a second. Three things I had to work out:

**The slope is tilted gravity.** The floor is flat in the model and gravity leans θ = 4.8° downhill. Balls roll the same way,
and every other measurement stays simple:

```math
\vec g = 9.81 \cdot (-\sin\theta,\ 0,\ -\cos\theta) = (-0.82,\ 0,\ -9.78)\ \text{m/s}^2
```

**The fingers are cut into slices.** MuJoCo fills in hollow shapes when it checks for collisions, so an open hand acted
like a solid block. `arena.py` cuts each finger into 8 thin slices, so a ball fits between them.

**Held balls slowly slid out of the hand.** Changing three of MuJoCo's contact settings fixed it. They're at the top of
`build()` in `arena.py`.

**Then it counts the points.** With n balls past the line, each one x metres past it:

```math
\text{points per second} = 10^{\,n-1} \times (x_1 + x_2 + \dots + x_n)
```

One ball 0.2 m past the line makes 0.2 points a second. Three make 60. That's why the winning script lets go with all three
arms together.

### 4. The camera films it

comma's camera has a wide lens that makes straight lines look curved, and MuJoCo can only film with a flat one. So `camera.py`
films a flat picture, then moves every pixel to where the wide lens would have put it. For something at angle φ from where the
camera points, its distance r from the middle of the picture is:

```math
r_{wide} = 526.9\,\varphi \qquad\qquad r_{flat} = 360\tan\varphi
```

I measured the 526.9 from edges that are straight in real life but curved in comma's video. Which pixel goes where is worked
out once at the start, so it adds very little work to each picture.

### 5. The video goes back

- Video goes out 20 times a second. Ball positions and the score go out 10 times a second.
- A ball is only reported if the camera can see it, so one hidden behind an arm is left out.
- Everything is sent 125 ms late. In 202 samples that i-jared saved from the real rig, the middle value was 126 ms.

## The included controller

`controller_online.py` is a full three-arm script. It finds the balls in the video, not from the ball positions the API sends:

```mermaid
flowchart LR
    A["Find balls<br/>in the video"] --> B["Work out the<br/>joint angles"]
    B --> C["Check it won't<br/>hit anything"]
    C --> D["Pick up a ball<br/>with each arm"]
    D --> E["Let go<br/>together"]
```

- **Finding balls:** it looks for green, ball-sized circles, then works out where each one is on the floor. On 48 balls in
  simulated pictures it found all 48, at most 0.38 cm off.
- **Joint angles:** it starts from a pose that's already close, checks how each joint moves the hand, and adjusts until the
  hand is within 1 mm. This is called inverse kinematics.

It scored 296 to 443 over four turns on an older version of the simulator. It's here as a complete example, and the winner's
script is the real test.

## How close is it?

I never had access to the real rig, so every number in here is measured, borrowed or guessed:

| | Where it comes from |
|---|---|
| Field size, arm positions, camera, slope | Measured from comma's photos and videos |
| Motor limits | comma's public code |
| Motor zero positions and joint limits | Measured by i-jared on the real rig, with two small corrections |
| Ball weight, ball grip, full motor strength, top speed | **Guessed** |

I tuned it on 5 real videos and kept 5 others aside to test it. How fast balls speed up and slow down on the slope:

| | Real balls | Simulator |
|---|---|---|
| Rolling up, slowing down | 0.70 m/s² | 0.71 m/s² |
| Rolling down, speeding up | 0.42 m/s² | 0.46 m/s² |

**Known differences**

- It may be slightly easier than the real rig, since 4 of 24 turns beat the winner's best real score.
- Too many balls come to rest up on the slope, mostly against the wires: 39%, against 17% on the real rig. That was measured
  on an older version.
- The bottom edge is straight. On the real rig it seems to dip in the middle.
- The left hand sometimes catches on the middle arm, and the script loses time there.
- Nothing breaks or overheats, and the delay never changes.
- If the computer is busy, the simulator falls behind and scores drop.

## Run it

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

1. Start the simulator. Windows: double-click `START.bat`. Mac: `.venv/bin/mjpython balltoss/simulator/server.py`.
   Linux: `.venv/bin/python balltoss/simulator/server.py`. The website opens in your browser.
2. Click **Choose your controller script's folder** and pick the folder.
3. Check **File that starts it**, then press **Run**.

To try it first, pick `balltoss/controllers` and `example_controller.py`.

![The simulator's website, with three balls past the line](docs/simulator.png)

### Your own controller script

It talks to the simulator the same way it talks to comma's rig. If comma's address is written into it, swap it for the
address the simulator prints in its window, and use `practice` as the ID and token.

The simulator only accepts connections from your own computer. Node.js scripts started from the website are also blocked
from connecting anywhere else, so a practice run can't reach the real arms by accident.

## Files

| `balltoss/simulator/` | |
|---|---|
| `server.py` | Start this. The API, the live video and the website |
| `rig.py` | The rules, the motors and the clock |
| `arena.py` | The field, the arms, the balls and the scoring |
| `camera.py` | comma's camera view |
| `ticks.py` | Motor ticks to angles |
| `looks.py`, `saves.py`, `website.html` | The look, the replays and the web page |

| `balltoss/controllers/` | |
|---|---|
| `example_controller.py` | A simple script: one arm, one ball at a time. Start here |
| `controller_online.py` | A three-arm script that finds the balls in the video itself, with `controller.py` and `eyes.py` |

## Credits

- The game, photos and real footage: [comma.ai](https://blog.comma.ai/balltoss/)
- The winning controller script, motor zeros and rig measurements: [i-jared](https://github.com/i-jared/balltoss-bot).
  The script has no license, so none of it is included here
- SO-101 arm model: [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100), Apache-2.0
- Physics engine: [MuJoCo](https://mujoco.org/)

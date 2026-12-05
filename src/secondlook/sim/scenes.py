"""Simulator scenes, one per trial-plan scenario, and the operator stand-in that sets each brick up.

The scenes are the plugin's single_pick_place (same floor, lights, overview camera, robot mount) with
props added. Start one with
    physicalai-mujoco start --profile so101 --model <file> --no-gui --http-port 18080
(no --scene: with a registered scene only its own free joint (block1) is movable and it is respawned at random)
(`secondlook sim scene <scenario> --out <file>` writes the file and prints this line). Only the free bodies
block1..block3 can be moved over HTTP, so fixed props (tray, mat) are part of the scene and the stand-in
moves the blocks:
  plain         block1 (the brick) on the mark
  container     an open tray (1.5 cm walls) fixed around the mark; block1 in it
  multi         block1..block3 are bricks; each cycle the stand-in puts the next one on the mark; none left
                -> the top view is empty and the auto cycle ends
  distractor    block2 is a small grey part placed beside the mark
  surface       a dark wood-coloured mat fixed under the mark
  foreign_item  block1 is a red cylinder, not a brick
  tilted        a fixed plate tilted TILT_DEG about the x axis under the mark; block1 rests on it
  occluded      a thin fixed plate on a post covers the +y side of the brick's top (clear of the jaws, which
                close along x)
The scripted pick only reaches the mark, so multi feeds the bricks to the mark one by one (as the operator
would); picking bricks where they lie is the detect-and-pick mode.
"""
from __future__ import annotations

import json
import logging
import math
import urllib.request
from typing import Callable, Optional

log = logging.getLogger(__name__)

MARK = (0.28, 0.05, 0.02)
PARK = [(0.70, 0.55, 0.02), (0.70, 0.65, 0.02), (0.70, 0.75, 0.02)]    # out of reach and out of view
BRICK = '<geom type="box" size="0.02 0.02 0.02" rgba="0.2 0.6 1.0 1" mass="0.02"/>'
SCENE_SCENARIOS = ("plain", "container", "multi", "distractor", "surface", "foreign_item", "tilted", "occluded")
TILT_DEG = 10.0
_T = math.radians(TILT_DEG)
TILT_PLATE = (MARK[0], MARK[1], 0.012)                       # plate centre (half thickness 0.004)
# brick centre on the plate: plate centre + normal x (plate half thickness + brick half size)
TILT_BRICK = (MARK[0], MARK[1] - math.sin(_T) * 0.024, TILT_PLATE[2] + math.cos(_T) * 0.024)
TILT_WXYZ = (math.cos(_T / 2), math.sin(_T / 2), 0.0, 0.0)

COMMON = """  <visual>
    <headlight diffuse="0.0 0.0 0.0" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.62 0.80 0.96 1"/>
    <quality shadowsize="8192" offsamples="8"/>
  </visual>
  <default><geom condim="4"/></default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.53 0.81 0.98" rgb2="0.20 0.35 0.55" width="512" height="3072"/>
    <texture type="2d" name="floor" builtin="checker" mark="edge" rgb1="0.36 0.37 0.39" rgb2="0.32 0.33 0.35"
             markrgb="0.45 0.46 0.48" width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="4 4"/>
  </asset>"""


def _free(name: str, pos, geom: str) -> str:
    return (f'    <body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">\n'
            f'      <joint type="free" name="{name}:joint" damping="0" frictionloss="0" armature="0"/>\n'
            f'      {geom}\n    </body>\n')


def scene_xml(scenario: str) -> str:
    if scenario not in SCENE_SCENARIOS:
        raise ValueError(f"no sim scene for scenario {scenario!r} (have: {', '.join(SCENE_SCENARIOS)})")
    x, y, _ = MARK
    props, bodies = "", ""
    b1 = BRICK
    if scenario == "container":
        h, half, t = 0.0075, 0.06, 0.004          # 1.5 cm walls, 12 cm inside
        for name, px, py, sx, sy in (("n", x + half, y, t, half + t), ("s", x - half, y, t, half + t),
                                     ("e", x, y + half, half, t), ("w", x, y - half, half, t)):
            props += (f'    <geom name="tray_{name}" type="box" pos="{px} {py} {h}" size="{sx} {sy} {h}" '
                      f'rgba="0.85 0.85 0.8 1"/>\n')
    if scenario == "surface":
        props += (f'    <geom name="mat" type="box" pos="{x} {y} 0.001" size="0.09 0.09 0.001" '
                  f'rgba="0.45 0.30 0.18 1" contype="1" conaffinity="1"/>\n')
    if scenario == "foreign_item":
        b1 = '<geom type="cylinder" size="0.02 0.02" rgba="0.85 0.15 0.15 1" mass="0.02"/>'
    if scenario == "tilted":
        px, py, pz = TILT_PLATE
        props += (f'    <geom name="wedge" type="box" pos="{px} {py} {pz}" size="0.05 0.05 0.004" '
                  f'euler="{_T} 0 0" rgba="0.6 0.6 0.62 1"/>\n')
    if scenario == "occluded":
        props += (f'    <geom name="cover" type="box" pos="{x} {y + 0.045} 0.046" size="0.03 0.02 0.002" '
                  f'rgba="0.3 0.3 0.32 1"/>\n'
                  f'    <geom name="cover_post" type="box" pos="{x} {y + 0.062} 0.023" size="0.006 0.004 0.023" '
                  f'rgba="0.3 0.3 0.32 1"/>\n')
    start = TILT_BRICK if scenario == "tilted" else MARK
    bodies += (_free("block1", start, b1) if scenario != "tilted" else
               _free("block1", start, b1).replace(f'pos="{start[0]} {start[1]} {start[2]}"',
                                                   f'pos="{start[0]} {start[1]} {start[2]}" quat="{" ".join(map(str, TILT_WXYZ))}"'))
    if scenario == "multi":
        bodies += _free("block2", PARK[1], BRICK) + _free("block3", PARK[2], BRICK)
    if scenario == "distractor":
        bodies += _free("block2", PARK[1], '<geom type="box" size="0.012 0.008 0.006" rgba="0.5 0.5 0.55 1" mass="0.01"/>')
    return f"""<?xml version="1.0"?>
<!-- secondlook sim scene: {scenario} (generated by secondlook.sim.scenes; based on single_pick_place) -->
<mujoco model="secondlook_{scenario}">
  <compiler angle="radian" autolimits="true"/>
  <option integrator="implicitfast" timestep="0.002" cone="elliptic" iterations="10" ls_iterations="50" impratio="10"/>
{COMMON}
  <worldbody>
    <light pos="1 1 3.5" dir="-0.227 -0.268 -0.936" directional="false" cutoff="25" exponent="1" diffuse="0.5 0.5 0.5"/>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" type="plane" size="0 0 0.01" pos="0 0 0" material="floor" condim="3" friction="0.5 0.005 0.0001"/>
{props}{bodies}    <body name="target" pos="0.22 -0.30 0.001">
      <geom name="target_disc" type="cylinder" size="0.05 0.001" rgba="0.2 1.0 0.2 0.35" contype="0" conaffinity="0"/>
    </body>
    <frame name="robot_mount"/>
    <body name="overview_camera_rig" pos="-0.10 0.1 0.80" euler="-1.5707963267948966 -1.5707963267948966 0">
      <body name="overview_camera_tilt" euler="1.00 0 0">
        <camera name="overview" mode="fixed" euler="0 0 3.141592653589793" fovy="58"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def start_command(path: str, port: int = 18080) -> str:
    return f"physicalai-mujoco start --profile so101 --model {path} --no-gui --seed 0 --http-port {port}"


def _pose(base_url: str, joint: str, pos, wxyz=(1, 0, 0, 0)) -> bool:
    body = json.dumps({"position": list(pos), "wxyz": list(wxyz)}).encode()
    req = urllib.request.Request(f"{base_url}/objects/{joint}/pose", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=2).read()
        return True
    except OSError as e:
        log.warning("sim stand-in: could not move %s: %s", joint, e)
        return False


def objects(base_url: str) -> dict[str, list]:
    try:
        return {o["joint"]: o["position"] for o in json.loads(urllib.request.urlopen(f"{base_url}/objects",
                                                                                    timeout=2).read())}
    except (OSError, ValueError):
        return {}


class StandIn:
    """Simulator stand-in for the operator setting up the next brick (called before each top look)."""

    def __init__(self, base_url: str, scenario: Optional[str] = None,
                 post: Callable[..., bool] = _pose, known: Optional[Callable[[str], dict]] = None) -> None:
        self.url, self.scenario = base_url, scenario or "plain"
        self.post, self.known = post, known or objects
        self.queue = ["block1:joint", "block2:joint", "block3:joint"] if self.scenario == "multi" else None

    def __call__(self) -> None:
        if self.queue is not None:                    # multi: the next brick onto the mark, if any is left
            have = self.known(self.url)
            while self.queue and self.queue[0] not in have:
                self.queue.pop(0)
            if self.queue:
                self.post(self.url, self.queue.pop(0), MARK)
            return
        if self.scenario == "tilted":
            self.post(self.url, "block1:joint", TILT_BRICK, TILT_WXYZ)
            return
        self.post(self.url, "block1:joint", MARK)
        if self.scenario == "distractor":
            self.post(self.url, "block2:joint", (MARK[0] - 0.02, MARK[1] + 0.06, 0.01))

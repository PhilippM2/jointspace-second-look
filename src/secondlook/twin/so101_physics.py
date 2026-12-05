"""SO-101 physics from its MuJoCo model: forward kinematics by hand, reach,
gravity torque per joint, and torque margin against the real servos.

    python so101_physics.py                 # finds the model in ~/.cache/mujoco_menagerie
    python so101_physics.py --model path/to/so101.xml --payload 0.05

Run it in the sim env:  ~/physical-ai-hackathon/envs/sim/bin/python so101_physics.py

What you learn:
1. Forward kinematics = chain of 4x4 homogeneous transforms, one per link:
       T_child = T_parent @ Trans(body_pos) @ Rot(body_quat) @ Rot(joint_axis, q)
   We compute it ourselves and check it against MuJoCo.
2. Gravity torque on joint i = sum over links after i of  (r x m g) . axis_i
   MuJoCo gives it as qfrc_bias when velocities are zero.
3. Torque margin: compare that load with the servo's stall torque.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os

import mujoco
import numpy as np

G = 9.81
KGCM = 0.0980665  # 1 kg*cm in N*m

# Stall torques. 7.4 V servo: 16.5 kg*cm at 6 V (TheRobotStudio BOM). A DC motor's
# stall torque is proportional to voltage (tau = k_t * V / R), so on the kit's 5 V
# supply expect about 16.5 * 5/6 = 13.75 kg*cm. 12 V servo: 30 kg*cm.
STALL = {"7.4V servo on 5V supply (estimate)": 16.5 * 5 / 6 * KGCM,
         "12V servo on 12V supply": 30 * KGCM}


def find_model() -> str:
    hits = glob.glob(os.path.expanduser("~/.cache/mujoco_menagerie/models/robotstudio_so101-*/so101.xml"))
    if not hits:
        raise SystemExit("SO-101 model not found: run the sim once, or pass --model")
    return hits[0]


# ----------------------------------------------------------------------------- math helpers
def quat_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)  # MuJoCo quaternions are (w, x, y, z)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_angle_R(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: R = I + sin(a) K + (1 - cos(a)) K^2, K = skew(axis)."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def H(R: np.ndarray = np.eye(3), p=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def fk_by_hand(m: mujoco.MjModel, q: np.ndarray, site: str) -> np.ndarray:
    """Our own forward kinematics. Assumes one hinge per body, joint at the body origin
    (true for this model: we assert it)."""
    T = {0: np.eye(4)}
    for b in range(1, m.nbody):
        Tb = T[m.body_parentid[b]] @ H(quat_to_R(m.body_quat[b]), m.body_pos[b])
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and np.allclose(m.jnt_pos[j], 0)
            Tb = Tb @ H(axis_angle_R(m.jnt_axis[j], q[m.jnt_qposadr[j]]))
        T[b] = Tb
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    Ts = T[m.site_bodyid[s]] @ H(quat_to_R(m.site_quat[s]), m.site_pos[s])
    return Ts[:3, 3]


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--payload", type=float, default=0.02, help="kg held in the gripper")
    a = ap.parse_args()
    path = a.model or find_model()
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    tip = "gripperframe"
    tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tip)

    print(f"model: {path}\n\n== Joints (limits from the model)")
    for j, n in enumerate(jn):
        lo, hi = np.degrees(m.jnt_range[j])
        print(f"  {j + 1}. {n:14s} {lo:7.1f}° .. {hi:6.1f}°   axis {m.jnt_axis[j]}")

    print("\n== Link lengths (joint to joint, zero pose)")
    mujoco.mj_forward(m, d)
    chain = ["upper_arm", "lower_arm", "wrist", "gripper"]
    pts = [d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)] for b in chain] + [d.site_xpos[tip_id]]
    for (a_, b_), p0, p1 in zip(itertools.pairwise(chain + [tip]), pts, pts[1:]):
        print(f"  {a_:10s} -> {b_:12s} {np.linalg.norm(p1 - p0) * 100:5.1f} cm")
    print(f"  total mass of the model: {m.body_mass.sum():.3f} kg")

    print("\n== Forward kinematics: ours vs MuJoCo (5 random poses)")
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(m.jnt_range[:, 0], m.jnt_range[:, 1])
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        ours, ref = fk_by_hand(m, q, tip), d.site_xpos[tip_id]
        print(f"  tip ours {np.round(ours, 4)}  mujoco {np.round(ref, 4)}  "
              f"error {np.linalg.norm(ours - ref) * 1e6:.2f} µm")

    print("\n== Reach of the gripper frame")
    P = []
    for q in itertools.product(*[np.linspace(*m.jnt_range[j], n) for j, n in zip(range(4), (9, 15, 15, 9))]):
        d.qpos[:4] = q
        mujoco.mj_kinematics(m, d)
        P.append(d.site_xpos[tip_id].copy())
    P = np.array(P)
    r = np.linalg.norm(P[:, :2], axis=1)
    print(f"  max horizontal reach {r.max() * 100:.1f} cm; at table height (z < 3 cm) {r[P[:, 2] < 0.03].max() * 100:.1f} cm")

    print(f"\n== Worst-case gravity torque (payload {a.payload * 1000:.0f} g at the tip)")
    gb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    m.body_mass[gb] += a.payload  # crude: payload lumped into the gripper body
    worst = np.zeros(m.nv)
    for sl, ef, wf in itertools.product(*[np.linspace(*m.jnt_range[j], 21) for j in (1, 2, 3)]):
        d.qpos[:] = 0
        d.qpos[1:4] = sl, ef, wf
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        worst = np.maximum(worst, np.abs(d.qfrc_bias))  # = gravity torque when qvel = 0
    hdr = "".join(f"{k[:22]:>26s}" for k in STALL)
    print(f"  {'joint':14s}{'N*m':>8s}{'kg*cm':>8s}{hdr}")
    for i, n in enumerate(jn):
        cols = "".join(f"{worst[i] / s * 100:22.0f}% of stall" for s in STALL.values())
        print(f"  {n:14s}{worst[i]:8.3f}{worst[i] / KGCM:8.1f}{cols}")
    print("  (> ~60 % of stall held for long = hot servo; plan poses that keep the arm folded)")

    print("\n== Resolution at the tip")
    reach = r.max()
    tip_mm = np.radians(360 / 4096) * reach * 1000
    print(f"  one encoder step at the base = {tip_mm:.2f} mm at {reach * 100:.0f} cm reach;"
          " real accuracy is set by gear backlash and load, expect a few mm")


if __name__ == "__main__":
    main()

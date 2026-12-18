#!/usr/bin/env python3
"""Which published motions can follow which (docs/hierarchical_planning.md).

    PYTHONPATH=src <fencing venv>/bin/python scripts/skill_graph.py [--set gvhmr|trained] [--json OUT]

Kinematic only: it reads the reference motions, not policy rollouts. It prints

  * per motion: duration, when the body starts and stops moving, net travel, start/end heading;
  * per bladework motion: how long the blade move takes, how far in front of the starting pelvis
    the tip is at the key frame, the heights of the hand and the tip there, the peak tip speed,
    and the time from the key back to the guard;
  * per ordered pair A -> B, switching on A's last frame and B's first: the mean joint offset,
    the stance offset, and the line turn. The MTC controller places B by matching B's first torso
    x, y and yaw to the robot's (MotionCommandTerm::reset), so a difference in torso yaw turns
    B's fencing line by that much.

JOINT_SCREEN_RAD, STANCE_SCREEN_M and LINE_SCREEN_DEG are a screen for choosing which switches to
simulate, not a gate: a pair that fails may still work, and a pair that passes must still be run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from fencing import paths
from fencing.motion.io import read_csv, read_sidecar
from fencing.motion.kinematics import FOOT_BODIES, forward_kinematics, load_g1
from fencing.saber.spec import NOMINAL_SABER, PARENT_BODY, blade_direction_in_hand, tip_in_hand

MOTION_SETS = {
    # the Goal 1 final policies' references (docs/mtc.md, "Goal 1 final set")
    "trained": (
        "en_garde_v3", "advance_v1", "retreat_v1", "lunge_v5", "advance_lunge_v4", "extension_v3",
        "parry_prime_v3", "parry_seconde_v3", "parry_tierce_high_v3", "parry_quinte_v3",
        "parry_sixte_v3", "cut_head_v4", "cut_flank_v3", "cut_chest_v3", "thrust_v3",
        "advance_lunge_cut_v5",
    ),
    # the 2026-11-12 rebuild (goal1_gvhmr.toml), newest version of each
    "gvhmr": (
        "en_garde_v4", "advance_v2", "retreat_v2", "lunge_v6", "advance_lunge_v5", "extension_v5",
        "parry_prime_v4", "parry_seconde_v4", "parry_tierce_high_v4", "parry_quinte_v4",
        "parry_sixte_v4", "cut_head_v5", "cut_flank_v5", "cut_chest_v4", "thrust_v5",
        "advance_lunge_cut_v6",
    ),
}
ANCHOR = "torso_link"
HEAD_GEOM = "head_collision"

MOVING_RAD_S = 0.5  # a frame "moves" when its fastest joint passes this
# 0.097 rad is the largest switch offset that has been run and passed (mtc.md, extension -> quinte).
JOINT_SCREEN_RAD = 0.10
# v1_tip left the stance 15 cm off and six of its ten chains failed on body error; with the stance
# 3 cm off (v1_feet, v1_feetjoint05) all ten passed.
STANCE_SCREEN_M = 0.05
# At a 1.3 m reach, 5 deg moves the tip 11 cm sideways, about one blade-tip gate.
LINE_SCREEN_DEG = 5.0


@dataclass(frozen=True)
class Skill:
    name: str
    duration_s: float
    move_start_s: float | None
    move_end_s: float | None
    travel_m: float
    yaw_start_deg: float
    yaw_end_deg: float
    blade_move_s: float | None = None
    key_s: float | None = None
    key_to_guard_s: float | None = None
    tip_forward_m: float | None = None
    tip_height_m: float | None = None
    blade_base_height_m: float | None = None
    peak_tip_speed_m_s: float | None = None


@dataclass(frozen=True)
class Ends:
    joints: tuple[np.ndarray, np.ndarray]  # first, last frame
    stance: tuple[np.ndarray, np.ndarray]  # front (right) minus back foot, anchor heading frame
    yaw_deg: tuple[float, float]


def head_top_height(motion, g1) -> float:
    """Top of the head collision sphere on the first frame (m)."""
    data = mujoco.MjData(g1.model)
    data.qpos[:] = g1.qpos_from_motion(motion)[0]
    mujoco.mj_kinematics(g1.model, data)
    geom = mujoco.mj_name2id(g1.model, mujoco.mjtObj.mjOBJ_GEOM, HEAD_GEOM)
    return float(data.geom_xpos[geom, 2] + g1.model.geom_size[geom, 0])


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def describe(name: str, motions_dir: Path = paths.MOTIONS_DIR) -> tuple[Skill, Ends]:
    csv = motions_dir / f"{name}.csv"
    motion, sidecar = read_csv(csv), read_sidecar(csv) or {}
    g1, dt = load_g1(), 1.0 / motion.fps
    fk = forward_kinematics(motion, g1)
    pos, rot, pelvis = fk.body_pos, fk.body_rot, fk.pelvis_pos
    left, right = (fk.body(foot) for foot in FOOT_BODIES)
    anchor = rot[:, g1.body_id(ANCHOR)]
    yaw = np.arctan2(anchor[:, 1, 0], anchor[:, 0, 0])

    def stance(frame: int) -> np.ndarray:
        x, y = (right - left)[frame, :2]
        c, s = np.cos(yaw[frame]), np.sin(yaw[frame])
        return np.array([c * x + s * y, -s * x + c * y])

    speed = np.abs(np.gradient(motion.joint_pos, dt, axis=0)).max(axis=1)
    moving = np.flatnonzero(speed > MOVING_RAD_S)
    blade = {}
    if key_frames := sidecar.get("key_frames"):
        key = key_frames[0]
        keys = sidecar["blade"]["keys"]
        this = next(k for k in keys if k["index"] == key["index"])
        following = [k for k in keys if k["index"] > key["index"]]
        hand_pos, hand_rot = pos[:, g1.body_id(PARENT_BODY)], rot[:, g1.body_id(PARENT_BODY)]
        tip_offset = tip_in_hand(NOMINAL_SABER)
        base_offset = tip_offset - NOMINAL_SABER.blade_length * blade_direction_in_hand(NOMINAL_SABER)
        tip, base = (hand_pos + hand_rot @ offset for offset in (tip_offset, base_offset))
        tip_speed = np.linalg.norm(np.gradient(tip, dt, axis=0), axis=1)
        frame = key["frame"]
        blade = {
            "blade_move_s": this["move_s_used"],
            "key_s": key["time_s"],
            "key_to_guard_s": (following[0]["frame"] - frame) * dt if following else None,
            "tip_forward_m": float(tip[frame, 0] - pelvis[0, 0]),  # fencing line = world +x
            "tip_height_m": float(tip[frame, 2]),
            "blade_base_height_m": float(base[frame, 2]),
            "peak_tip_speed_m_s": float(tip_speed[: frame + 1].max()),
        }
    skill = Skill(
        name=name, duration_s=motion.duration_s,
        move_start_s=float(moving[0] * dt) if moving.size else None,
        move_end_s=float(moving[-1] * dt) if moving.size else None,
        travel_m=float(np.linalg.norm(pelvis[-1, :2] - pelvis[0, :2])),
        yaw_start_deg=float(np.degrees(yaw[0])), yaw_end_deg=float(np.degrees(yaw[-1])), **blade,
    )
    ends = Ends((motion.joint_pos[0], motion.joint_pos[-1]), (stance(0), stance(-1)),
                (skill.yaw_start_deg, skill.yaw_end_deg))
    return skill, ends


def edge(a: Ends, b: Ends) -> dict:
    joint = float(np.abs(a.joints[1] - b.joints[0]).mean())
    stance = float(np.linalg.norm(a.stance[1] - b.stance[0]))
    # B is rotated so its first torso yaw equals A's last one; its line turns by the difference.
    line = wrap_deg(a.yaw_deg[1] - b.yaw_deg[0])
    return {
        "joint_rad": joint, "stance_m": stance, "line_turn_deg": line,
        "pose_ok": joint <= JOINT_SCREEN_RAD and stance <= STANCE_SCREEN_M,
        "ok": (joint <= JOINT_SCREEN_RAD and stance <= STANCE_SCREEN_M
               and abs(line) <= LINE_SCREEN_DEG),
    }


def fmt(value, spec: str = ".2f") -> str:
    return "–" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=sorted(MOTION_SETS), default="gvhmr", dest="motion_set")
    parser.add_argument("--json", type=Path, help="also write everything, every edge included, here")
    args = parser.parse_args()

    names = MOTION_SETS[args.motion_set]
    described = {name: describe(name) for name in names}
    edges = {(a, b): edge(described[a][1], described[b][1]) for a in names for b in names}

    print("| motion | duration s | moves s | travel m | torso yaw start, end deg |")
    print("|---|---|---|---|---|")
    for skill, _ in described.values():
        moves = ("still" if skill.move_start_s is None
                 else f"{skill.move_start_s:.2f}–{skill.move_end_s:.2f}")
        print(f"| {skill.name} | {skill.duration_s:.2f} | {moves} | {skill.travel_m:.2f} | "
              f"{skill.yaw_start_deg:.0f}, {skill.yaw_end_deg:.0f} |")

    print("\n| bladework | blade move s | key at s | key to guard s | tip ahead of pelvis m | "
          "blade height, base to tip m | peak tip m/s |")
    print("|---|---|---|---|---|---|---|")
    for skill, _ in described.values():
        if skill.key_s is not None:
            print(f"| {skill.name} | {fmt(skill.blade_move_s)} | {skill.key_s:.2f} | "
                  f"{fmt(skill.key_to_guard_s)} | {skill.tip_forward_m:.2f} | "
                  f"{skill.blade_base_height_m:.2f}–{skill.tip_height_m:.2f} | "
                  f"{skill.peak_tip_speed_m_s:.1f} |")

    guard = read_csv(paths.MOTIONS_DIR / f"{names[0]}.csv")
    print(f"\nTop of the head on {names[0]} frame 0: {head_top_height(guard, load_g1()):.2f} m")

    print("\n| from -> to | joint rad | stance cm | line turn deg | pose ok | all ok |")
    print("|---|---|---|---|---|---|")
    for (a, b), e in edges.items():
        print(f"| {a} -> {b} | {e['joint_rad']:.2f} | {100 * e['stance_m']:.0f} | "
              f"{e['line_turn_deg']:+.0f} | {'yes' if e['pose_ok'] else ''} | "
              f"{'yes' if e['ok'] else ''} |")
    print(f"\n{args.motion_set}: {sum(e['pose_ok'] for e in edges.values())} of {len(edges)} "
          f"ordered pairs pass the pose screen, {sum(e['ok'] for e in edges.values())} also pass "
          f"the line screen")

    if args.json:
        args.json.write_text(json.dumps({
            "set": args.motion_set,
            "screen": {"joint_rad": JOINT_SCREEN_RAD, "stance_m": STANCE_SCREEN_M,
                       "line_deg": LINE_SCREEN_DEG},
            "skills": [asdict(skill) for skill, _ in described.values()],
            "edges": [{"from": a, "to": b, **e} for (a, b), e in edges.items()],
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()

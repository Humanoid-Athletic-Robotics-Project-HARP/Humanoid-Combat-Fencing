#!/usr/bin/env python3
"""Prototype: generate the missing movement between two motions (docs/hierarchical_planning.md).

    PYTHONPATH=src <fencing venv>/bin/python scripts/build_transition.py advance_v2 parry_quinte_v4 \
        [--exit-s S] [--entry-s S] [--out stitched.csv] [--json report.json]
    PYTHONPATH=src <fencing venv>/bin/python scripts/build_transition.py --table

Builds A[:exit] + bridge + B[entry:] as one reference motion. The two motions keep their own poses
(there is no shared guard) and B is only translated, never turned, so both keep the same fencing
line (world +x). In the bridge:

  * the arms, waist, pelvis orientation and pelvis height follow quintics that match A's exit
    velocity and B's entry velocity (acceleration is zero at both ends);
  * a foot that has to move or turn takes a lifted step, one foot at a time; the other stays put;
  * the centre of mass (CoM) follows a linear-inverted-pendulum plan. Its zero-moment point (ZMP)
    is pulled towards the supporting foot, and its position and velocity match A and B;
  * leg IK (fencing.motion.ik) puts the feet and the CoM where that plan says.

It tries every foot order, B placement and tempo below, then prints the fastest bridge that passes
the screen, or the one with the least ZMP excess if none does. --table does this for every ordered
pair of TABLE_MOTIONS, from A's last frame to B's first. The screen checks the result, not the plan: MuJoCo inverse dynamics (no saber) gives the whole-body ZMP and the friction the floor
would have to supply. References from video also break these rules, and policies still track them,
so the ZMP limit comes from a reference that has a passing policy (see ZMP_SCREEN_M).

This is a reference generator, not proof that the robot can do it. Joint torque, self-collision
and contact are not checked. A policy still has to learn each transition and pass the sim gates.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, Slerp

from fencing import paths
from fencing.motion.contacts import contacts_from_fk
from fencing.motion.filters import lowpass, smoothstep
from fencing.motion.fixes import hardware_velocity_limits
from fencing.motion.ik import LegIK
from fencing.motion.io import Motion, read_csv, write_csv
from fencing.motion.kinematics import G1Model, foot_point_world, forward_kinematics, load_g1
from fencing.motion.quality import quality_report

LEFT, RIGHT = 0, 1
GRAVITY = 9.81

# (double support, one step) in seconds; a bridge is ds + step (+ ds + step) + ds
TEMPOS = ((0.10, 0.20), (0.10, 0.27), (0.13, 0.33), (0.20, 0.40), (0.30, 0.50), (0.50, 0.60))
STEP_IF_MOVED_M = 0.02
STEP_IF_TURNED_DEG = 8.0
LIFT_M = 0.06  # above the contact detector's exit height, as in fencing.motion.entry
ZMP_WEIGHT, ACCEL_WEIGHT = 1.0, 1e-4  # CoM plan: follow the supporting foot, stay smooth

# The screen. Provisional: it picks candidates for training, it is not an evaluation gate.
ACCEL_CUTOFF_HZ = 6.0  # 30 fps positions are too noisy to differentiate twice unfiltered
CONTACT_HEIGHT_M = 0.02  # a foot this low counts as support
# How far the ZMP may leave the support polygon. This is advance_v2's 95th percentile, but applied
# to a bridge's worst frame. Of the step references with a passing policy, advance_v2's ZMP leaves
# least: its peak is 37 cm, against 57 (retreat_v1), 66 (advance_v1) and 198 cm (lunge_v5).
ZMP_SCREEN_M = 0.125
FRICTION_SCREEN = 0.6
PLANTED_IK_M, SWING_IK_M = 2e-3, 1e-2  # as in fencing.motion.entry
SPEED_SCREEN = 0.9  # of the motor limit: the quality check's fail level
PAD_S = 0.07  # also judge this much of A and B: the joins, but not A's own footwork
# The ten standing blade moves start in the same pose and end within 0.01 rad of each other, so
# parry_quinte_v4 stands for all of them.
TABLE_MOTIONS = ("en_garde_v4", "advance_v2", "retreat_v2", "lunge_v6", "advance_lunge_v5",
                 "advance_lunge_cut_v6", "parry_quinte_v4")


@dataclass(frozen=True)
class Candidate:
    order: tuple[int, ...]
    anchor: str
    double_s: float
    step_s: float
    bridge_s: float
    stepped: tuple[int, ...]
    ik_planted_m: float
    ik_swing_m: float
    zmp_excess_m: float
    friction: float
    joint_speed_fraction: float
    limit_frames: int

    @property
    def ok(self) -> bool:
        return (self.zmp_excess_m <= ZMP_SCREEN_M and self.friction <= FRICTION_SCREEN
                and self.ik_planted_m <= PLANTED_IK_M and self.ik_swing_m <= SWING_IK_M
                and self.joint_speed_fraction <= SPEED_SCREEN)


def quintic(p0, v0, p1, v1, duration: float, t: float):
    """Position at t of the quintic with these end positions and velocities, zero end acceleration."""
    s = np.clip(t / duration, 0.0, 1.0)
    h = 10 * s**3 - 15 * s**4 + 6 * s**5
    h0 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
    h1 = -4 * s**3 + 7 * s**4 - 3 * s**5
    return p0 + h * (p1 - p0) + duration * (h0 * v0 + h1 * v1)


class Body:
    """Feet and CoM of one qpos."""

    def __init__(self, g1: G1Model):
        self.g1, self.data = g1, mujoco.MjData(g1.model)

    def run(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.g1.model, self.data)
        mujoco.mj_comPos(self.g1.model, self.data)
        return self.data

    def com(self, qpos) -> np.ndarray:
        return self.run(qpos).subtree_com[self.g1.pelvis_body_id].copy()

    def feet(self, qpos):
        d = self.run(qpos)
        return (np.array([foot_point_world(self.g1, d, f) for f in (LEFT, RIGHT)]),
                np.array([d.xmat[b].reshape(3, 3).copy() for b in self.g1.foot_body_ids]))


def plan_com(c0, v0, c1, v1, zmp_ref: np.ndarray, height: float, dt: float) -> np.ndarray:
    """CoM xy at frames 0..n (n + 1 rows). The ends and their velocities are fixed; in between,
    least squares keeps c - (height / g) c'' near zmp_ref and c'' small."""
    n = len(zmp_ref) - 1
    # Frames -1 and n + 1 exist only to fix the end velocities (central differences).
    second = np.zeros((n + 1, n + 3))
    for k in range(n + 1):
        second[k, k:k + 3] = np.array([1.0, -2.0, 1.0]) / dt**2
    position = np.eye(n + 3)[1:-1]
    a = np.vstack([np.sqrt(ZMP_WEIGHT) * (position - height / GRAVITY * second),
                   np.sqrt(ACCEL_WEIGHT) * second])
    b = np.vstack([np.sqrt(ZMP_WEIGHT) * zmp_ref, np.zeros((n + 1, 2))])
    fixed = np.zeros((4, n + 3))
    fixed[0, 1] = fixed[1, n + 1] = 1.0
    fixed[2, [0, 2]] = fixed[3, [n, n + 2]] = np.array([-1.0, 1.0]) / (2 * dt)
    kkt = np.block([[a.T @ a, fixed.T], [fixed, np.zeros((4, 4))]])
    rhs = np.vstack([a.T @ b, np.array([c0, c1, v0, v1])])
    return np.linalg.lstsq(kkt, rhs, rcond=None)[0][1:n + 2]


def dynamics(motion: Motion, g1: G1Model) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: how far (m) the whole-body ZMP is outside the support polygon (0 = inside), and
    the friction coefficient needed. Infinite when no foot is down or the floor would have to pull."""
    model, data = g1.model, mujoco.MjData(g1.model)
    dt = 1.0 / motion.fps
    qpos = g1.qpos_from_motion(motion)
    n = len(qpos)
    qvel = np.zeros((n, model.nv))
    for t in range(n):
        lo, hi = max(t - 1, 0), min(t + 1, n - 1)
        mujoco.mj_differentiatePos(model, qvel[t], (hi - lo) * dt, qpos[lo], qpos[hi])
    qvel = lowpass(qvel, ACCEL_CUTOFF_HZ, motion.fps)
    qacc = np.gradient(qvel, dt, axis=0)
    lowest = forward_kinematics(motion, g1).foot_lowest_z
    excess, friction = np.full(n, np.inf), np.full(n, np.inf)
    flags = model.opt.disableflags
    model.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    try:
        for t in range(n):
            data.qpos[:], data.qvel[:], data.qacc[:] = qpos[t], qvel[t], qacc[t]
            mujoco.mj_inverse(model, data)
            # Free joint: force in the world frame, torque in the pelvis frame, at the pelvis origin.
            # Passive joint forces are internal, so these six are what the floor must supply.
            force = data.qfrc_inverse[:3]
            torque = data.xmat[g1.pelvis_body_id].reshape(3, 3) @ data.qfrc_inverse[3:6]
            down = [f for f in (LEFT, RIGHT) if lowest[t, f] < CONTACT_HEIGHT_M]
            if force[2] <= 0 or not down:
                continue
            x, y, z = qpos[t, :3]
            zmp = np.array([x - (torque[1] + z * force[0]) / force[2],
                            y + (torque[0] - z * force[1]) / force[2]])
            points = np.vstack([
                g1.feet[f].capsule_endpoints @ data.xmat[g1.foot_body_ids[f]].reshape(3, 3).T
                + data.xpos[g1.foot_body_ids[f]] for f in down])[:, :2]
            excess[t] = outside(points, zmp)
            friction[t] = np.linalg.norm(force[:2]) / force[2]
    finally:
        model.opt.disableflags = flags
    return excess, friction


def outside(points: np.ndarray, p: np.ndarray) -> float:
    """Distance from p to the convex hull of points; 0 inside."""
    try:
        hull = ConvexHull(points)
    except QhullError:
        return float(np.linalg.norm(points - p, axis=1).min())
    if (hull.equations[:, :2] @ p + hull.equations[:, 2]).max() <= 0:
        return 0.0
    a = points[hull.vertices]
    ab = np.roll(a, -1, axis=0) - a
    s = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    return float(np.linalg.norm(a + s[:, None] * ab - p, axis=1).min())


def build(a: Motion, b: Motion, i: int, j: int, order, anchor: str, double_s: float, step_s: float,
          g1: G1Model) -> tuple[Motion, Candidate, dict]:
    """A[: i + 1] + bridge + B[j:], with the numbers that the screen uses."""
    body, fps, dt = Body(g1), a.fps, 1.0 / a.fps
    qa, qb = g1.qpos_from_motion(a), g1.qpos_from_motion(b)
    feet0, rot0 = body.feet(qa[i])
    feet1, rot1 = body.feet(qb[j])
    weights = {"mid": (0.5, 0.5), "left": (1.0, 0.0), "right": (0.0, 1.0)}[anchor]
    shift = np.zeros(3)
    shift[:2] = np.average(feet0 - feet1, axis=0, weights=weights)[:2]
    b = b.replace(root_pos=b.root_pos + shift)
    qb, feet1 = g1.qpos_from_motion(b), feet1 + shift

    moved = np.linalg.norm((feet1 - feet0)[:, :2], axis=1)
    turned = [np.degrees(Rotation.from_matrix(rot1[f] @ rot0[f].T).magnitude()) for f in (LEFT, RIGHT)]
    stepped = tuple(f for f in order if moved[f] > STEP_IF_MOVED_M or turned[f] > STEP_IF_TURNED_DEG)
    ds, ss = (max(2, round(s * fps)) for s in (double_s, step_s))
    steps = {f: (ds + k * (ss + ds), ds + k * (ss + ds) + ss) for k, f in enumerate(stepped)}
    n = ds + len(stepped) * (ss + ds)
    duration = n * dt

    def velocity(motion_q, k):
        lo, hi = max(k - 1, 0), min(k + 1, len(motion_q) - 1)
        out = np.zeros(g1.model.nv)
        mujoco.mj_differentiatePos(g1.model, out, (hi - lo) * dt, motion_q[lo], motion_q[hi])
        return out

    va, vb = velocity(qa, i), velocity(qb, j)

    def com_velocity(motion_q, k):
        lo, hi = max(k - 1, 0), min(k + 1, len(motion_q) - 1)
        return (body.com(motion_q[hi]) - body.com(motion_q[lo])) / ((hi - lo) * dt)

    # Supporting foot over time. Each double support moves the ZMP to the next supporting foot.
    com0, com1 = body.com(qa[i]), body.com(qb[j])
    knots_t, knots_p = [0], [com0[:2]]
    for f, (start, end) in steps.items():
        support = 1 - f
        at = (feet1 if support in steps and steps[support][1] <= start else feet0)[support, :2]
        knots_t += [start, end]
        knots_p += [at, at]
    knots_t.append(n)
    knots_p.append(com1[:2])
    frames = np.arange(n + 1)
    zmp_ref = np.stack([np.interp(frames, knots_t, np.array(knots_p)[:, k]) for k in (0, 1)], axis=1)
    com = plan_com(com0[:2], com_velocity(qa, i)[:2], com1[:2], com_velocity(qb, j)[:2],
                   zmp_ref, 0.5 * (com0[2] + com1[2]), dt)

    # Pelvis orientation as a rotation vector from A's exit pose. Its end velocity is differenced
    # in the same coordinates, so both ends match to first order.
    r0 = Rotation.from_quat(a.root_quat[i])

    def rotvec(motion, k):
        return (r0.inv() * Rotation.from_quat(motion.root_quat[k])).as_rotvec()

    def rotvec_velocity(motion, k):
        lo, hi = max(k - 1, 0), min(k + 1, motion.n_frames - 1)
        return (rotvec(motion, hi) - rotvec(motion, lo)) / ((hi - lo) * dt)

    w0, w1 = rotvec_velocity(a, i), rotvec_velocity(b, j)
    turns = [Slerp([0.0, 1.0], Rotation.from_matrix([rot0[f], rot1[f]])) for f in (LEFT, RIGHT)]

    solver = LegIK(g1, damping=0.01, rotation_weight=0.5)
    legs = np.concatenate([g1.leg_columns["left"], g1.leg_columns["right"]])
    upper = np.setdiff1d(np.arange(len(g1.qpos_index)), legs)
    ja, jb = va[g1.dof_index], vb[g1.dof_index]
    previous, xy = a.joint_pos[i].copy(), a.root_pos[i, :2].copy()
    out, worst = [], {"planted": 0.0, "swing": 0.0}
    for k in range(1, n):
        t = k * dt
        joints = previous.copy()
        joints[upper] = quintic(a.joint_pos[i, upper], ja[upper], b.joint_pos[j, upper], jb[upper],
                                duration, t)
        height = quintic(a.root_pos[i, 2], va[2], b.root_pos[j, 2], vb[2], duration, t)
        quat = (r0 * Rotation.from_rotvec(quintic(0.0, w0, rotvec(b, j), w1, duration, t))).as_quat()
        feet, rots = feet0.copy(), [rot0[LEFT], rot0[RIGHT]]
        for f in (LEFT, RIGHT):
            start, end = steps.get(f, (0, n))  # a foot that does not step absorbs its small offset
            s = np.clip((k - start) / (end - start), 0.0, 1.0)
            move = float(smoothstep(np.array([s]))[0])
            feet[f] = feet0[f] + move * (feet1[f] - feet0[f])
            rots[f] = turns[f](move).as_matrix()
            if f in steps:
                feet[f, 2] += LIFT_M * 16 * s**2 * (1 - s) ** 2

        qpos = np.r_[xy, height, quat[3], quat[:3], np.zeros(len(joints))]
        qpos[g1.qpos_index] = joints
        for _ in range(5):  # move the pelvis until the CoM is on plan, re-solving the legs each time
            for f in (LEFT, RIGHT):
                qpos, _ = solver.solve(qpos, f, feet[f], rots[f], iterations=40)
            qpos[:2] += com[k] - body.com(qpos)[:2]
        for f in (LEFT, RIGHT):
            qpos, error = solver.solve(qpos, f, feet[f], rots[f], iterations=40)
            swinging = f in steps and steps[f][0] < k < steps[f][1]
            kind = "swing" if swinging else "planted"
            worst[kind] = max(worst[kind], error)
        previous, xy = qpos[g1.qpos_index].copy(), qpos[:2].copy()
        out.append((qpos[:3].copy(), quat, previous))

    bridge = [np.array(column) for column in zip(*out)]
    motion = Motion(
        np.vstack([a.root_pos[:i + 1], bridge[0], b.root_pos[j:]]),
        np.vstack([a.root_quat[:i + 1], bridge[1], b.root_quat[j:]]),
        np.vstack([a.joint_pos[:i + 1], bridge[2], b.joint_pos[j:]]), fps, {"transition": True})

    pad = round(PAD_S * fps)
    window = slice(max(i - pad, 0), min(i + n + pad + 1, motion.n_frames))
    excess, friction = dynamics(motion, g1)
    # i .. i + n covers the bridge and both joins
    speed = np.abs(np.diff(motion.joint_pos[i:i + n + 1], axis=0)) * fps / hardware_velocity_limits()
    inside = motion.joint_pos[i + 1:i + n]
    at_limit = ((inside <= g1.joint_lower + 1e-4) | (inside >= g1.joint_upper - 1e-4)).any(axis=1)
    candidate = Candidate(
        order=tuple(order), anchor=anchor, double_s=ds * dt, step_s=ss * dt, bridge_s=duration,
        stepped=stepped, ik_planted_m=worst["planted"], ik_swing_m=worst["swing"],
        zmp_excess_m=float(excess[window].max()), friction=float(friction[window].max()),
        joint_speed_fraction=float(speed.max()), limit_frames=int(at_limit.sum()))
    info = {"foot_move_m": moved.tolist(), "foot_turn_deg": [float(x) for x in turned],
            "bridge_frames": [i + 1, i + n]}
    return motion, candidate, info


def planted(motion: Motion, frame: int, g1: G1Model) -> bool:
    """Both feet planted there. A bridge starts and ends with still feet."""
    contacts, _ = contacts_from_fk(forward_kinematics(motion, g1), motion.fps, floor_known=True)
    return bool(contacts[frame].all())


def search(a: Motion, b: Motion, i: int, j: int, g1: G1Model):
    """(the chosen (motion, candidate, info), every candidate)."""
    built = [build(a, b, i, j, order, anchor, *tempo, g1)
             for tempo, order, anchor in itertools.product(
                 TEMPOS, ((LEFT, RIGHT), (RIGHT, LEFT)), ("mid", "left", "right"))]
    passing = [r for r in built if r[1].ok]
    chosen = (min(passing, key=lambda r: (r[1].bridge_s, r[1].zmp_excess_m)) if passing
              else min(built, key=lambda r: r[1].zmp_excess_m))
    return chosen, [r[1] for r in built]


def table(g1: G1Model) -> None:
    motions = {name: read_csv(paths.MOTIONS_DIR / f"{name}.csv") for name in TABLE_MOTIONS}
    print("| from -> to | screen | bridge s | steps | ZMP excess cm | friction | "
          "joint speed / limit | frames at a joint limit | motion check |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (name_a, a), (name_b, b) in itertools.product(motions.items(), repeat=2):
        i, j = a.n_frames - 1, 0
        if not (planted(a, i, g1) and planted(b, j, g1)):
            print(f"| {name_a} -> {name_b} | a foot is not planted at the join | | | | | | | |")
            continue
        (motion, c, _), _ = search(a, b, i, j, g1)
        print(f"| {name_a} -> {name_b} | {'pass' if c.ok else 'FAIL'} | {c.bridge_s:.2f} | "
              f"{''.join('LR'[f] for f in c.stepped) or '–'} | {100 * c.zmp_excess_m:.1f} | "
              f"{c.friction:.2f} | {c.joint_speed_fraction:.2f} | {c.limit_frames} | "
              f"{quality_report(motion)['verdict']} |", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--table", action="store_true", help="every ordered pair of TABLE_MOTIONS")
    parser.add_argument("--exit-s", type=float, help="leave A here (default: its last frame)")
    parser.add_argument("--entry-s", type=float, default=0.0, help="join B here (default: its start)")
    parser.add_argument("--out", type=Path, help="write the stitched motion CSV here")
    parser.add_argument("--json", type=Path, help="write every candidate here")
    args = parser.parse_args()

    g1 = load_g1()
    if args.table:
        table(g1)
        return
    if not (args.a and args.b):
        parser.error("give two motions, or --table")
    a, b = (read_csv(paths.MOTIONS_DIR / f"{name}.csv") for name in (args.a, args.b))
    if a.fps != b.fps:
        parser.error(f"{args.a} is {a.fps} fps and {args.b} is {b.fps} fps")
    i = a.n_frames - 1 if args.exit_s is None else round(args.exit_s * a.fps)
    j = round(args.entry_s * b.fps)
    if not (1 <= i < a.n_frames and 0 <= j < b.n_frames - 1):
        parser.error("--exit-s or --entry-s is outside its motion")
    for name, motion, frame in ((args.a, a, i), (args.b, b, j)):
        if not planted(motion, frame, g1):
            parser.error(f"{name} has a foot off the floor or moving at frame {frame}")

    for name, motion in ((args.a, a), (args.b, b)):
        excess, friction = dynamics(motion, g1)
        print(f"source {name}: ZMP outside support, max {100 * excess.max():.1f} cm, "
              f"p95 {100 * np.percentile(excess, 95):.1f} cm; friction max {friction.max():.2f}")

    (motion, best, info), candidates = search(a, b, i, j, g1)
    passing = [c for c in candidates if c.ok]
    report = quality_report(motion)
    print(f"{len(passing)} of {len(candidates)} candidates pass the screen; "
          f"{'fastest passing' if passing else 'NONE PASS, least ZMP excess'}:")
    print(f"  bridge {best.bridge_s:.2f} s, steps {['LR'[f] for f in best.stepped]}, "
          f"B placed by {best.anchor}, feet move "
          f"{[round(100 * x, 1) for x in info['foot_move_m']]} cm and turn "
          f"{[round(x) for x in info['foot_turn_deg']]} deg (L, R)")
    print(f"  ZMP excess {100 * best.zmp_excess_m:.1f} cm, friction {best.friction:.2f}, joint speed "
          f"{best.joint_speed_fraction:.2f} of limit, {best.limit_frames} frames at a joint limit, IK "
          f"planted {1000 * best.ik_planted_m:.1f} mm, swing {1000 * best.ik_swing_m:.1f} mm")
    print(f"  stitched motion check: {report['verdict']} {report['reasons']}")

    if args.out:
        write_csv(motion, args.out)
    if args.json:
        args.json.write_text(json.dumps({
            "a": args.a, "b": args.b, "exit_frame": i, "entry_frame": j, "passed": bool(passing),
            "chosen": asdict(best), **info, "quality": report["verdict"],
            "quality_reasons": report["reasons"],
            "candidates": [{**asdict(c), "ok": c.ok} for c in candidates],
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()

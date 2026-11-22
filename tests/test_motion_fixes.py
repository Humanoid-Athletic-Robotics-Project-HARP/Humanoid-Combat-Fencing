import warnings
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fencing import paths
from fencing.motion import fixes
from fencing.motion.contacts import contacts_from_fk
from fencing.motion.ik import LegIK
from fencing.motion.io import JOINT_NAMES, read_csv
from fencing.motion.kinematics import forward_kinematics, load_g1
from fencing.motion.normalize import fencing_line, rotate_about_z, yaw_of
from fencing.motion.pipeline import CleanConfig, clean_motion
from fencing.motion.quality import quality_report
from fencing.motion.synthetic import (
    Stance,
    add_jitter,
    add_root_slide,
    add_vertical_drift,
    add_yaw_drift,
    footwork_keys,
    solve_keys,
    synthesize,
)

LAFAN_WALK = paths.LAFAN1_G1 / "walk1_subject1.csv"


@lru_cache(maxsize=1)
def truth():
    motion, _ = synthesize([("en_garde", 1.0), ("advance", 0.6), ("en_garde", 0.6), ("lunge", 1.2), ("en_garde", 0.8)])
    return motion


def planted_heights(motion):
    fk = forward_kinematics(motion)
    contacts, _ = contacts_from_fk(fk, motion.fps, floor_known=False)
    return fk.foot_lowest_z[contacts], contacts


def test_vertical_drift_and_offset_are_removed():
    clean = truth()
    corrupted = add_vertical_drift(clean, amplitude_m=0.05, period_s=3.0, offset_m=0.06)
    fk = forward_kinematics(corrupted)
    contacts, _ = contacts_from_fk(fk, corrupted.fps)
    fixed, _ = fixes.remove_vertical_drift(corrupted, contacts, fk)
    fixed, _ = fixes.align_to_ground(fixed, contacts)
    error = fixed.root_pos[:, 2] - clean.root_pos[:, 2]
    assert np.abs(corrupted.root_pos[:, 2] - clean.root_pos[:, 2]).max() > 0.1
    assert np.abs(error).max() < 0.012
    heights, _ = planted_heights(fixed)
    assert np.percentile(np.abs(heights), 95) < 0.01


def test_floor_track_follows_the_lower_foot_after_the_last_contact():
    """Monocular depth sinks the held lunge 10 cm (the only frames with a planted foot), then
    the clip is cut while the fencer recovers with both feet moving (no contact). Holding the
    sunken contact height through those frames lifted the end en garde 8-16 cm off the floor
    (aY1P3wzvNBM, 53FZTK_8qOI); outside the contact frames the lower foot is the floor."""
    n = 40
    lowest = np.zeros((n, 2))
    lowest[10:30] = [0.04, -0.10]  # front foot planted, sunk 10 cm; back foot sliding
    lowest[30:] = np.linspace([0.02, -0.08], [0.02, 0.01], 10)
    contacts = np.zeros((n, 2), dtype=bool)
    contacts[10:30, 1] = True
    fk = SimpleNamespace(foot_lowest_z=lowest)
    track = fixes.contact_floor_track(fk, contacts)
    np.testing.assert_allclose(track[10:30], -0.10)
    np.testing.assert_allclose(track[30:], lowest[30:].min(axis=1))
    np.testing.assert_allclose(track[:10], 0.0)  # before the first contact: the lower foot too


def test_floor_track_interpolates_through_flight():
    lowest = np.full((30, 2), 0.2)
    lowest[:10, 0] = 0.0
    lowest[20:, 1] = 0.03
    contacts = np.zeros((30, 2), dtype=bool)
    contacts[:10, 0] = contacts[20:, 1] = True
    track = fixes.contact_floor_track(SimpleNamespace(foot_lowest_z=lowest), contacts)
    np.testing.assert_allclose(track[9:21], np.linspace(0.0, 0.03, 12))


def test_lunge_pelvis_drop_survives_drift_removal():
    """A real pelvis drop bends the legs; it is not drift and must not be removed."""
    clean = truth()
    fk = forward_kinematics(clean)
    contacts, _ = contacts_from_fk(fk, clean.fps)
    fixed, _ = fixes.remove_vertical_drift(clean, contacts, fk)
    assert np.ptp(fixed.root_pos[:, 2]) > 0.05
    assert np.abs(fixed.root_pos[:, 2] - clean.root_pos[:, 2]).max() < 0.005


def test_root_slide_is_removed_by_foot_pinning():
    corrupted = add_root_slide(truth(), speed_mps=0.12)
    before = quality_report(corrupted)["metrics"]["foot_slip"]["max_deviation_m"]
    fk = forward_kinematics(corrupted)
    contacts, _ = contacts_from_fk(fk, corrupted.fps, floor_known=True)
    fixed, info = fixes.remove_foot_slide(corrupted, contacts)
    after = quality_report(fixed)["metrics"]["foot_slip"]["max_deviation_m"]
    assert before > 0.05
    assert info["slip_after_m"] < 0.005
    assert after < 0.02


@lru_cache(maxsize=1)
def hovering_lunge():
    """En garde + lunge whose front foot floats 10 cm through the held lunge (the
    aY1P3wzvNBM / 53FZTK_8qOI retargets: front knee over-bent), and the frames of that hold."""
    script = [("en_garde", 1.0), ("lunge", 1.2), ("en_garde", 0.8)]
    keys, spans = footwork_keys(script)
    a, b, _ = spans[1]
    ext, hold = int(0.30 * (b - a)), int(0.25 * (b - a))
    profile = np.zeros(keys.feet.shape[0])
    profile[a + ext - 4 : a + ext + hold + 4] = 1.0
    profile[a + ext - 4 : a + ext] = fixes.smoothstep(np.linspace(0.2, 1.0, 4))
    profile[a + ext + hold : a + ext + hold + 4] = fixes.smoothstep(np.linspace(1.0, 0.2, 4))
    keys.feet[:, 1, 2] += 0.10 * profile
    return solve_keys(keys), (a + ext, a + ext + hold)


def test_still_hovering_foot_is_put_on_the_floor():
    motion, (h0, h1) = hovering_lunge()
    before = forward_kinematics(motion).foot_lowest_z
    fixed, info = fixes.plant_still_feet(motion)
    after = forward_kinematics(fixed).foot_lowest_z
    assert before[h0:h1, 1].min() > 0.09
    assert np.abs(after[h0:h1, 1]).max() < 0.005, after[h0:h1, 1]
    # Blends never push a sole into the floor; the leg IK holds foot orientation only
    # approximately (weighted), which can leave the lowest sole point a mm or two low.
    assert after[:, 1].min() > -0.003
    g1 = load_g1()
    right_leg = g1.leg_columns["right"]
    others = np.setdiff1d(np.arange(motion.joint_pos.shape[1]), right_leg)
    np.testing.assert_array_equal(fixed.joint_pos[:, others], motion.joint_pos[:, others])
    np.testing.assert_array_equal(fixed.root_pos, motion.root_pos)
    assert info["planted_phases"] == [0, 1]


def foot_tilt_deg(fk):
    """(T, 2) angle between each sole's normal and vertical."""
    return np.degrees(np.arccos(np.clip(fk.foot_rot[:, :, 2, 2], -1.0, 1.0)))


@lru_cache(maxsize=1)
def tilted_feet():
    """truth() with GVHMR-like foot tilt: back (left) foot rolled 0.25 rad, front foot pitched
    0.35 rad toe-down (lunge_v6: back foot rolled up to 42 deg, front heel 22 deg up in the end hold),
    the lowest sole point put back on the floor as the retarget's grounding does."""
    motion = truth().copy()
    motion.joint_pos[:, JOINT_NAMES.index("left_ankle_roll_joint")] += 0.25
    motion.joint_pos[:, JOINT_NAMES.index("right_ankle_pitch_joint")] += 0.35
    motion.root_pos[:, 2] -= forward_kinematics(motion).foot_lowest_z.min(axis=1)
    return motion


def test_flatten_planted_feet_levels_soles_by_lowering_the_root_never_by_lengthening_a_leg():
    motion = tilted_feet()
    fk = forward_kinematics(motion)
    contacts, _ = contacts_from_fk(fk, motion.fps, floor_known=False)
    fixed, info = fixes.flatten_planted_feet(motion, contacts)
    after = forward_kinematics(fixed)
    assert foot_tilt_deg(fk)[contacts].min() > 10
    # Front (right) foot: level, on its old lowest-point height. Back (left) foot: truth() rolls it in
    # the lunge and its ankle is at its pitch and roll limits, so it levels only part way and the IK
    # compromises (worst_ik_error_m); it never ends up more tilted than it was.
    right, left = contacts[:, 1], contacts[:, 0]
    assert foot_tilt_deg(after)[right, 1].max() < 1.0, info
    np.testing.assert_allclose(after.foot_lowest_z[right, 1], fk.foot_lowest_z[right, 1], atol=0.002)
    assert (foot_tilt_deg(after)[left, 0] <= foot_tilt_deg(fk)[left, 0] + 0.5).all(), info
    sink = fk.foot_lowest_z[left, 0] - after.foot_lowest_z[left, 0]
    assert sink.max() <= info["worst_ik_error_m"] + 0.002 and sink.min() > -0.002, (sink.max(), info)
    roll = fixed.joint_pos[:, JOINT_NAMES.index("left_ankle_roll_joint")]
    assert roll.min() >= -0.2618 - 1e-3
    assert info["max_tilt_before_deg"] > 14 and info["max_tilt_after_deg"] < info["max_tilt_before_deg"] - 10
    np.testing.assert_allclose(np.degrees(after.foot_yaw[right, 1]), np.degrees(fk.foot_yaw[right, 1]), atol=1.0)
    np.testing.assert_allclose(np.degrees(after.foot_yaw[left, 0]), np.degrees(fk.foot_yaw[left, 0]), atol=5.0)
    # The root comes down by the larger lift; no planted leg is stretched to reach the floor
    # (retreat_v3's front knee was straightened to 0.005 rad that way).
    drop = motion.root_pos[:, 2] - fixed.root_pos[:, 2]
    assert drop.min() >= 0.0 and np.isclose(drop.max(), info["max_root_drop_m"]) and drop.max() > 0.01
    np.testing.assert_array_equal(fixed.root_pos[:, :2], motion.root_pos[:, :2])
    for f, side in enumerate(("left", "right")):
        hip, ankle = f"{side}_hip_pitch_link", f"{side}_ankle_roll_link"
        before_len = np.linalg.norm(fk.body(hip) - fk.body(ankle), axis=-1)
        after_len = np.linalg.norm(after.body(hip) - after.body(ankle), axis=-1)
        assert (after_len[contacts[:, f]] <= before_len[contacts[:, f]] + 0.002).all(), side
    # A swing foot (outside its contact phases' edge blends) stays where it was while the root drops.
    blend = int(round(0.15 * motion.fps))
    near_contact = np.convolve(contacts[:, 0].astype(float), np.ones(2 * blend + 1), mode="same") > 0
    swing = ~near_contact & (drop > 0.005)
    assert swing.any()
    # (truth()'s back leg sits at its ankle-pitch limit, -0.873 rad, so the IK keeps it to a few mm.)
    moved = np.linalg.norm(after.sole_center[swing, 0] - fk.sole_center[swing, 0], axis=-1)
    assert moved.max() <= info["worst_ik_error_m"] + 0.001 and moved.max() < 0.012, moved.max()
    legs = np.concatenate([load_g1().leg_columns["left"], load_g1().leg_columns["right"]])
    others = np.setdiff1d(np.arange(motion.joint_pos.shape[1]), legs)
    np.testing.assert_array_equal(fixed.joint_pos[:, others], motion.joint_pos[:, others])


def test_flatten_planted_feet_lowers_the_root_smoothly_where_a_contact_phase_starts_and_ends():
    """The drop follows the larger lift through a max-filter and moving average: never under it in a
    planted frame, and no one-frame step at a phase edge (the first same_floor version stepped
    retreat_v4's pelvis 1.2 cm in one frame, left knee +5.6 rad/s)."""
    motion = tilted_feet()
    fk = forward_kinematics(motion)
    contacts = np.zeros((motion.n_frames, 2), dtype=bool)
    contacts[-20:, 1] = True  # the front foot planted over the clip's last 20 frames only
    fixed, info = fixes.flatten_planted_feet(motion, contacts, blend_s=0.0)
    after = forward_kinematics(fixed)
    drop = motion.root_pos[:, 2] - fixed.root_pos[:, 2]
    assert drop.max() > 0.01, info
    assert np.abs(np.diff(drop)).max() < 0.4 * drop.max(), np.abs(np.diff(drop)).max()
    # Planted soles stay on their old lowest-point height: the root never comes down by less.
    np.testing.assert_allclose(after.foot_lowest_z[-20:, 1], fk.foot_lowest_z[-20:, 1], atol=0.003)
    assert foot_tilt_deg(after)[-20:, 1].max() < 1.0


def test_flatten_planted_feet_warns_only_when_a_planted_sole_stays_off_level():
    motion = tilted_feet()
    front_only = np.zeros((motion.n_frames, 2), dtype=bool)
    front_only[-20:, 1] = True  # the front ankle has the range to level its sole
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixes.flatten_planted_feet(motion, front_only)
    # The back ankle sits at its pitch and roll limits in the lunge, so its sole levels only part way.
    contacts, _ = contacts_from_fk(forward_kinematics(motion), motion.fps, floor_known=False)
    with pytest.warns(UserWarning, match=r"still [0-9.]+ deg off level") as caught:
        _, info = fixes.flatten_planted_feet(motion, contacts)
    assert info["max_tilt_after_deg"] > 5.0
    assert f"{info['worst_ik_error_m'] * 1000:.1f} mm" in str(caught[0].message)


def test_turn_and_place_foot_bends_a_straight_knee_when_the_root_comes_down():
    """A straight knee is a singular pose for the damped least-squares leg IK: with the root lowered
    over it, a plain solve left advance_lunge's front foot 18 cm off and its knee at the -0.087 limit."""
    g1 = load_g1()
    motion = truth().copy()  # truth() is cached
    motion.joint_pos[:, JOINT_NAMES.index("right_knee_joint")] = 0.0
    fk = forward_kinematics(motion, g1)
    t, foot = 0, 1
    qpos = g1.qpos_from_motion(motion)[t]
    qpos[2] -= 0.015
    knee = g1.qpos_index[g1.leg_columns["right"][3]]
    solver = LegIK(g1)
    ankle, rotation = fk.body("right_ankle_roll_link")[t], fk.foot_rot[t, foot]
    sole = ankle + rotation @ g1.feet[foot].sole_center
    plain, plain_err = solver.solve(qpos, foot, sole, rotation, iterations=40)
    assert plain_err > 0.01 and plain[knee] < -0.08  # the singular pose: the plain solve hyperextends
    placed, err, _ = fixes._turn_and_place_foot(solver, qpos, foot, ankle, rotation, np.zeros(3), 0.0, 5.0)
    assert err < 1e-3, err
    assert placed[knee] > 0.1, placed[knee]
    reached, _ = solver.foot_pose(placed, foot)
    np.testing.assert_allclose(reached, sole, atol=1e-3)


def test_flatten_planted_feet_leaves_a_flat_foot_alone():
    motion = truth()  # front (right) sole level throughout; the synthetic back foot rolls in the lunge
    fk = forward_kinematics(motion)
    contacts, _ = contacts_from_fk(fk, motion.fps, floor_known=False)
    assert foot_tilt_deg(fk)[:, 1].max() < 0.5
    fixed, _ = fixes.flatten_planted_feet(motion, contacts)
    right_leg = load_g1().leg_columns["right"]
    np.testing.assert_allclose(fixed.joint_pos[:, right_leg], motion.joint_pos[:, right_leg], atol=1e-3)


def test_clean_with_flat_holds_levels_only_the_start_and_end_hold_windows():
    """flat_holds_s without flat_feet: the soles are levelled in the first and last flat_holds_s
    of the clip, which the start and end holds then copy, and nowhere else."""
    motion = tilted_feet()
    config = CleanConfig(straighten=False, flat_holds_s=0.05)
    plain = clean_motion(motion, CleanConfig(straighten=False)).motion
    held = clean_motion(motion, config).motion
    fk_plain, fk_held = forward_kinematics(plain), forward_kinematics(held)
    hold = int(round(config.hold_s * motion.fps))  # the holds are appended after levelling
    window = hold + int(round(0.05 * motion.fps))
    for frames in (slice(0, window), slice(-window, None)):
        assert foot_tilt_deg(fk_plain)[frames].max() > 10
        assert foot_tilt_deg(fk_held)[frames, 1].max() < 1.0  # the front sole levels fully
        # back ankle at its pitch and roll limits: never more tilted, and clearly less
        assert foot_tilt_deg(fk_held)[frames, 0].max() < foot_tilt_deg(fk_plain)[frames, 0].max() - 5
    # Away from the windows and their slide_blend_s ramp, the feet keep their old orientation.
    ramp = int(round(2 * config.slide_blend_s * motion.fps))
    middle = slice(window + ramp, -window - ramp)
    np.testing.assert_allclose(foot_tilt_deg(fk_held)[middle], foot_tilt_deg(fk_plain)[middle], atol=0.5)


def test_clean_with_flat_feet_stands_on_flat_soles():
    """The robot stands on flat soles; a foot on its edge lifts the ankle and the reference pelvis
    with it (lunge_v6: robot pelvis 4.8 cm under the reference's at the end of the eval hold).
    Levelled, the root comes down and the legs stay bent: no knee is straightened to reach the floor."""
    motion = tilted_feet()
    plain = clean_motion(motion, CleanConfig(straighten=False)).motion
    flat = clean_motion(motion, CleanConfig(straighten=False, flat_feet=True)).motion
    fk_plain, fk_flat = forward_kinematics(plain), forward_kinematics(flat)
    end = slice(-10, None)
    assert foot_tilt_deg(fk_plain)[end].max() > 10
    assert foot_tilt_deg(fk_flat)[end].max() < 2.0  # back ankle at its pitch and roll limits
    assert np.abs(fk_flat.foot_lowest_z[end]).max() < 0.01
    ankles = [JOINT_NAMES.index(f"{side}_ankle_roll_joint") for side in ("left", "right")]
    assert flat.root_pos[-1, 2] < plain.root_pos[-1, 2] - 0.01  # the ankle came down, the root with it
    for side in ("left", "right"):
        knee = JOINT_NAMES.index(f"{side}_knee_joint")
        # retreat_v3 (ankle-pivot levelling) pulled a lifted sole down by straightening the knee to 0.005 rad.
        assert plain.joint_pos[end, knee].min() > 0.5 and flat.joint_pos[end, knee].min() > 0.5, side
    for ankle in ankles:
        assert np.abs(flat.joint_pos[:, ankle]).max() <= 0.2618 + 1e-3


@pytest.mark.parametrize("target_deg", [-45.0, 30.0])
def test_set_foot_heading_turns_the_foot_in_place(target_deg):
    """en_garde_v1's front foot came out of monocular pose 47 deg off the line; fencers point it down it."""
    motion = truth()
    before = forward_kinematics(motion)
    fixed, info = fixes.set_foot_heading(motion, foot_index=1, target_yaw_rad=np.radians(target_deg))
    after = forward_kinematics(fixed)
    np.testing.assert_allclose(np.degrees(after.foot_yaw[:, 1]), target_deg, atol=2.0)
    np.testing.assert_allclose(after.sole_center[:, 1], before.sole_center[:, 1], atol=0.005)
    np.testing.assert_allclose(after.foot_lowest_z[:, 1], before.foot_lowest_z[:, 1], atol=0.005)
    np.testing.assert_allclose(np.degrees(after.foot_yaw[:, 0]), np.degrees(before.foot_yaw[:, 0]))
    others = np.setdiff1d(np.arange(motion.joint_pos.shape[1]), load_g1().leg_columns["right"])
    np.testing.assert_array_equal(fixed.joint_pos[:, others], motion.joint_pos[:, others])
    np.testing.assert_array_equal(fixed.root_pos, motion.root_pos)
    assert info["worst_ik_error_m"] < 0.005 and info["max_turn_deg"] > 25
    assert info["worst_heading_error_deg"] < 2.0


def test_set_foot_heading_wraps_across_180_and_reports_a_short_turn():
    motion = truth()
    turned, _ = fixes.set_foot_heading(motion, foot_index=1, target_yaw_rad=np.radians(170.0))
    # 170 -> -170 is a 20 deg turn through 180, not 340 deg the long way
    _, info = fixes.set_foot_heading(turned, foot_index=1, target_yaw_rad=np.radians(-170.0))
    assert info["max_turn_deg"] < 30
    # far past what the hip can turn: the heading it could not reach is reported
    _, info = fixes.set_foot_heading(motion, foot_index=1, target_yaw_rad=np.radians(150.0))
    assert info["worst_heading_error_deg"] > 2.0


def _arm_torso_depth(motion, side):
    import mujoco
    g1 = load_g1(); data = mujoco.MjData(g1.model); worst = np.zeros(motion.n_frames)
    arm = {b for b in range(g1.model.nbody) if (g1.body_names[b] or "").startswith(f"{side}_") and
           any(k in g1.body_names[b] for k in ("shoulder", "elbow", "wrist", "hand", "rubber"))}
    for t in range(motion.n_frames):
        data.qpos[:] = g1.qpos_from_motion(motion)[t]
        mujoco.mj_forward(g1.model, data)
        for c in data.contact[:data.ncon]:
            bodies = {g1.model.geom_bodyid[c.geom1], g1.model.geom_bodyid[c.geom2]}
            if bodies & arm and not bodies <= arm and 0 not in bodies:
                worst[t] = min(worst[t], c.dist)
    return worst


@pytest.mark.parametrize("side,inward", [("right", 0.6), ("left", -0.6)])
def test_arm_pushed_into_the_torso_is_abducted_just_clear(side, inward):
    """lunge_v2's sword arm hangs adducted inside the torso (up to 3.7 cm) for the whole clip."""
    motion = truth().copy()
    roll = JOINT_NAMES.index(f"{side}_shoulder_roll_joint")
    motion.joint_pos[:, roll] = inward
    assert _arm_torso_depth(motion, side).min() < -0.01
    fixed, info = fixes.clear_arm_torso_collision(motion, side, margin_m=0.005)
    assert _arm_torso_depth(fixed, side).min() >= 0.0
    others = np.setdiff1d(np.arange(motion.joint_pos.shape[1]), [roll])
    np.testing.assert_array_equal(fixed.joint_pos[:, others], motion.joint_pos[:, others])
    outward = -1 if side == "right" else 1
    assert np.all(np.sign(fixed.joint_pos[:, roll] - inward) == outward) and info["frames_fixed"] > 0
    # just clear (5 mm margin): 0.08 rad back toward the body at the worst frame touches again
    worst = int(np.argmax(np.abs(fixed.joint_pos[:, roll] - inward)))
    back = fixed.copy()
    back.joint_pos[:, roll] = fixed.joint_pos[worst, roll] - outward * 0.08
    assert _arm_torso_depth(back, side)[worst] < 0


def test_arm_clearance_is_smoothed_and_stays_inside_the_joint_limit():
    """Smoothing spreads a neighbour's larger push; it must neither re-enter the body nor pass the limit."""
    motion = truth().copy()
    roll = JOINT_NAMES.index("right_shoulder_roll_joint")
    g1 = load_g1()
    motion.joint_pos[:, roll] = 0.6  # inside the torso
    motion.joint_pos[60:64, roll] = np.linspace(0.6, g1.joint_lower[roll] + 0.05, 4)  # dash out to the limit
    fixed, info = fixes.clear_arm_torso_collision(motion, "right", g1=g1)
    assert fixed.joint_pos[:, roll].min() >= g1.joint_lower[roll]
    assert _arm_torso_depth(fixed, "right").min() >= 0.0
    assert info["frames_still_touching"] == 0
    step = np.abs(np.diff(fixed.joint_pos[:, roll]))
    assert step[:55].max() < 0.05  # the eased offset has no jumps where the need is constant

def test_plant_still_feet_leaves_clean_footwork_alone():
    fixed, info = fixes.plant_still_feet(truth())
    assert info["planted_phases"] == [0, 0]
    np.testing.assert_array_equal(fixed.joint_pos, truth().joint_pos)


def test_clean_plants_the_hovering_front_foot():
    motion, (h0, h1) = hovering_lunge()
    result = clean_motion(motion, CleanConfig(hold_s=0))
    lowest = forward_kinematics(result.motion).foot_lowest_z
    assert lowest[h0 + 2 : h1 - 2, 1].max() < 0.01
    assert result.report["verdict"] in ("pass", "warn"), result.report["reasons"]


def test_clip_cut_while_the_front_foot_lands_ends_on_both_feet():
    """aY1P3wzvNBM: the drill flows from the recovery into a retreat, so the clip is cut
    while the front foot is still coming down; the synthesized end hold must stand on it."""
    motion, spans = synthesize([("en_garde", 1.0), ("lunge", 1.2)])
    a, b, _ = spans[1]
    cut = b - int(0.4 * 0.45 * (b - a))  # 60 % into the recovery step: front foot ~4 cm up
    cut_motion = motion.slice(0, cut)
    assert forward_kinematics(cut_motion).foot_lowest_z[-1, 1] > 0.03
    result = clean_motion(cut_motion, CleanConfig())
    last = forward_kinematics(result.motion).foot_lowest_z[-1]
    assert np.abs(last).max() < 0.01, last


def test_floor_penetration_is_lifted_smoothly():
    sunk = truth().replace()
    sunk.root_pos[:, 2] -= 0.03
    fixed, info = fixes.remove_floor_penetration(sunk)
    lowest = forward_kinematics(fixed).foot_lowest_z.min()
    assert info["max_depth_m"] > 0.025
    assert lowest > -1e-6
    assert np.abs(np.diff(fixed.root_pos[:, 2], 2)).max() < 0.01  # no steps


def test_smoothing_reduces_jitter():
    clean = truth()
    noisy = add_jitter(clean, joint_sigma_rad=0.03, root_sigma_m=0.005)
    smooth, _ = fixes.smooth_motion(noisy, cutoff_hz=6.0)
    err_noisy = np.abs(noisy.joint_pos - clean.joint_pos).mean()
    err_smooth = np.abs(smooth.joint_pos - clean.joint_pos).mean()
    # White noise up to Nyquist (15 Hz); a 6 Hz cutoff keeps ~40 % of its power -> ~0.6x amplitude.
    assert err_smooth < 0.7 * err_noisy
    np.testing.assert_allclose(np.linalg.norm(smooth.root_quat, axis=1), 1.0, atol=1e-12)


def test_smoothing_handles_quaternion_sign_flips():
    motion = truth().replace()
    motion.root_quat[::2] *= -1  # same rotations, alternating sign
    smooth, _ = fixes.smooth_motion(motion)
    dots = np.abs(np.sum(smooth.root_quat * truth().root_quat, axis=1))
    assert dots.min() > 0.9999


def test_joint_limits_are_clamped_with_margin():
    g1 = load_g1()
    motion = truth().replace()
    motion.joint_pos[10, 3] = g1.joint_upper[3] + 0.5
    out, info = fixes.clamp_joint_limits(motion, margin_rad=0.02)
    assert out.joint_pos[10, 3] == pytest.approx(g1.joint_upper[3] - 0.02)
    assert info["clamped_values"] >= 1


def test_joint_speed_is_clamped():
    motion = truth().replace()
    motion.joint_pos[40:, 3] += 0.8  # a 24 rad/s step on the left knee
    out, info = fixes.clamp_joint_velocity(motion, hardware_fraction=0.5)
    speed = np.abs(np.diff(out.joint_pos, axis=0)) * motion.fps
    assert info["frames_over"] > 0
    assert (speed <= fixes.hardware_velocity_limits() * 0.5 + 1e-9).all()


def test_global_max_joint_speed():
    out, _ = fixes.clamp_joint_velocity(truth(), hardware_fraction=1.0, max_joint_speed=1.0)
    assert (np.abs(np.diff(out.joint_pos, axis=0)) * 30 <= 1.0 + 1e-9).all()


def test_time_scale_slows_down_and_keeps_endpoints():
    motion = truth()
    slow, info = fixes.time_scale(motion, 2.0)
    assert slow.n_frames == 2 * (motion.n_frames - 1) + 1
    np.testing.assert_allclose(slow.joint_pos[0], motion.joint_pos[0])
    np.testing.assert_allclose(slow.joint_pos[-1], motion.joint_pos[-1], atol=1e-12)
    np.testing.assert_allclose(slow.joint_pos[::2], motion.joint_pos, atol=1e-9)
    speed_ratio = np.abs(np.diff(slow.joint_pos, axis=0)).max() / np.abs(np.diff(motion.joint_pos, axis=0)).max()
    assert speed_ratio < 0.7  # PCHIP keeps local peaks, so ~0.6 rather than exactly 0.5


def test_full_chain_fixes_combined_corruption():
    clean = truth()
    corrupted = add_jitter(add_root_slide(add_vertical_drift(clean, 0.05, 3.0, 0.04), 0.1), 0.01, 0.003)
    raw = quality_report(corrupted)
    result = clean_motion(corrupted, CleanConfig(hold_s=0))
    m = result.report["metrics"]
    assert raw["verdict"] == "fail"
    assert result.report["verdict"] == "pass", result.report["reasons"]
    assert m["foot_slip"]["max_deviation_m"] < 0.02
    assert m["penetration"]["max_depth_m"] < 0.002
    assert m["joint_limits"]["violations"] == 0


@pytest.mark.skipif(not LAFAN_WALK.exists(), reason="LAFAN1 G1 data not downloaded")
def test_clean_lafan1_is_not_materially_altered():
    raw = read_csv(LAFAN_WALK).slice(0, 600)
    result = clean_motion(raw, CleanConfig(hand="R", hold_s=0, velocity_fraction=None))
    change = np.abs(result.motion.joint_pos - raw.joint_pos)
    assert change.mean() < 0.01, change.mean()
    assert np.percentile(change, 99) < 0.06
    # placement: same trajectory up to the canonical rigid transform
    path_raw = np.linalg.norm(np.diff(raw.root_pos[:, :2], axis=0), axis=1).sum()
    path_out = np.linalg.norm(np.diff(result.motion.root_pos[:, :2], axis=0), axis=1).sum()
    assert abs(path_out - path_raw) / path_raw < 0.15
    assert np.abs(result.motion.root_pos[:, 2] - raw.root_pos[:, 2]).max() < 0.03
    assert result.report["verdict"] in ("pass", "warn")


# ---------------------------------------------------------------- fencing line / heading drift


@lru_cache(maxsize=1)
def drill():
    """Three advances: 0.75 m along +x with a constant heading (the truth)."""
    motion, _ = synthesize([("en_garde", 0.6), ("advance", 0.6), ("advance", 0.6), ("advance", 0.6), ("en_garde", 0.6)])
    return motion


def line_frame_stats(motion):
    """Pelvis yaw relative to the fitted fencing line, and lateral root offsets from it."""
    angle, _ = fencing_line(motion, forward_kinematics(motion))
    u, n = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    rel = motion.root_pos[:, :2] - motion.root_pos[0, :2]
    yaw = np.unwrap(yaw_of(motion.root_quat)) - angle
    return np.degrees(yaw), rel @ u, rel @ n


def test_fencing_line_follows_travel_and_points_to_the_front_foot():
    motion = rotate_about_z(drill(), 0.8, np.zeros(2))
    angle, source = fencing_line(motion, forward_kinematics(motion))
    assert source == "travel"
    assert abs(np.degrees(angle - 0.8)) < 2.0
    hold, _ = synthesize([("en_garde", 1.0)])
    hold = rotate_about_z(hold, -2.0, np.zeros(2))
    angle, source = fencing_line(hold, forward_kinematics(hold))
    assert source == "feet"
    stance = Stance()
    feet_angle = np.arctan2(stance.front_y - stance.back_y, stance.front_x - stance.back_x)  # not exactly +x
    assert abs(np.degrees(angle - (feet_angle - 2.0))) < 2.0


def test_straighten_line_removes_heading_drift_and_bent_path():
    truth_yaw, truth_s, _ = line_frame_stats(drill())
    corrupted = add_yaw_drift(drill(), 40.0)
    yaw0, _, lat0 = line_frame_stats(corrupted)
    assert np.ptp(yaw0) > 30.0 and np.ptp(lat0) > 0.08
    fixed, info = fixes.straighten_line(corrupted)
    yaw, s, lat = line_frame_stats(fixed)
    assert info["line_source"] == "travel" and not info.get("skipped")
    # The drift is gone; a constant heading offset (part of the mean drift) may remain, since
    # nothing in the data says which moment of a drifting clip had the right heading.
    assert np.ptp(yaw - truth_yaw) < 6.0, np.ptp(yaw - truth_yaw)
    assert np.abs(yaw - truth_yaw).max() < 25.0
    assert np.ptp(lat) < 0.3 * np.ptp(lat0)
    assert abs(s[-1] - truth_s[-1]) < 0.05


def test_straighten_line_leaves_a_clean_drill_alone():
    fixed, _ = fixes.straighten_line(drill())
    yaw0, _, _ = line_frame_stats(drill())
    yaw, _, _ = line_frame_stats(fixed)
    assert np.abs(yaw - yaw0).max() < 2.0
    assert np.abs(fixed.root_pos - drill().root_pos).max() < 0.01
    np.testing.assert_array_equal(fixed.joint_pos, drill().joint_pos)


def test_straighten_line_keeps_fast_rotations():
    motion = drill().copy()
    t = np.arange(motion.n_frames) / motion.fps
    bump = np.radians(15.0) * np.exp(-0.5 * ((t - 1.5) / 0.08) ** 2)  # a 0.3 s hip turn
    motion = motion.replace(root_quat=(Rotation.from_euler("z", bump[:, None]) * Rotation.from_quat(motion.root_quat)).as_quat())
    fixed, _ = fixes.straighten_line(motion)
    kept = np.unwrap(yaw_of(fixed.root_quat)) - np.unwrap(yaw_of(drill().root_quat))
    assert np.degrees(kept.max()) > 11.0


def test_straighten_line_skips_a_real_turn():
    turned = add_yaw_drift(drill(), 120.0)
    fixed, info = fixes.straighten_line(turned)
    assert info["skipped"]
    np.testing.assert_array_equal(fixed.to_array(), turned.to_array())


def test_full_chain_puts_footwork_on_plus_x():
    corrupted = rotate_about_z(add_yaw_drift(drill(), 35.0), 1.1, np.array([0.5, -0.3]))
    result = clean_motion(corrupted, CleanConfig(hold_s=0))
    out = result.motion
    travel = out.root_pos[-1, :2] - out.root_pos[0, :2]
    assert travel[0] > 0.6 and abs(travel[1]) < 0.05, travel
    assert np.ptp(out.root_pos[:, 1]) < 0.05
    assert result.report["verdict"] == "pass", result.report["reasons"]


def test_unobserved_wrist_angles_are_set_to_the_neutral_pose():
    """Video pose has no wrist rotation, yet the retargeter emits wrist pitch/yaw up to 1.2 rad.
    The wrist motors' action scale is 0.075 rad, so the policy never reaches them
    (advance_lunge_cut_v3: left wrist error 0.27 rad, mean joint gate missed at 0.110)."""
    motion = truth().copy()
    pitch, yaw = (JOINT_NAMES.index(f"left_wrist_{axis}_joint") for axis in ("pitch", "yaw"))
    motion.joint_pos[:, pitch] = np.linspace(-0.95, -0.38, motion.n_frames)
    motion.joint_pos[:, yaw] = -1.2
    fixed, info = fixes.neutralize_wrists(motion, sides=("left",))
    assert np.all(fixed.joint_pos[:, [pitch, yaw]] == 0.0)
    others = np.setdiff1d(np.arange(motion.joint_pos.shape[1]), [pitch, yaw])
    np.testing.assert_array_equal(fixed.joint_pos[:, others], motion.joint_pos[:, others])
    assert info["max_change_rad"] == pytest.approx(1.2) and info["joints"] == ["left_wrist_pitch_joint", "left_wrist_yaw_joint"]


def test_neutralize_wrists_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="middle"):
        fixes.neutralize_wrists(truth().copy(), sides=("middle",))

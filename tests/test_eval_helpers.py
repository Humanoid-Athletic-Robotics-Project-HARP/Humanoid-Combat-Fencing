"""Pure helpers behind `fencing train eval` and `fencing sim2sim` (no mjlab, no GPU)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from fencing.sim2sim import cli as sim2sim_cli
from fencing.train import evaluate


class _Steps:
    """Stand-in for a torch tensor: supports += on all/indexed entries and clamp_."""

    def __init__(self, values):
        self.values = list(values)

    def __iadd__(self, other):
        self.values = [v + other for v in self.values]
        return self

    def __getitem__(self, ids):
        return _Indexed(self, ids)

    def __setitem__(self, ids, indexed):
        pass  # _Indexed already wrote through

    def clamp_(self, max):
        self.values = [min(v, max) for v in self.values]


class _Indexed:
    def __init__(self, parent, ids):
        self.parent, self.ids = parent, ids

    def __iadd__(self, other):
        for i in self.ids:
            self.parent.values[i] += other
        return self


def _command(time_steps, pending_forward=False):
    forwards = []
    command = SimpleNamespace(
        time_steps=_Steps(time_steps), _pending_forward=pending_forward,
        _env=SimpleNamespace(sim=SimpleNamespace(forward=lambda: forwards.append(1))),
        relative_updates=0,
    )

    def update_relative_body_poses():
        command.relative_updates += 1

    command.update_relative_body_poses = update_relative_body_poses
    return command, forwards


def test_hold_last_frame_clamps_instead_of_wrapping():
    command, forwards = _command([3, 4, 5])
    evaluate.hold_last_frame(command, last_frame=5)
    command._update_command()
    assert command.time_steps.values == [4, 5, 5]
    command._update_command(env_ids=[0])
    assert command.time_steps.values == [5, 5, 5]
    assert command.relative_updates == 2
    assert forwards == []


def test_hold_last_frame_runs_a_pending_forward_once():
    command, forwards = _command([0], pending_forward=True)
    evaluate.hold_last_frame(command, last_frame=10)
    command._update_command()
    command._update_command()
    assert forwards == [1]
    assert command._pending_forward is False


def test_summary_line_handles_missing_metrics():
    line = evaluate.summary_line({"success_rate": 0.5, "num_envs": 8, "body_pos_error_m": 0.0312})
    assert "success 0.5 (8 envs)" in line
    assert "body 3.12 cm" in line
    assert "blade n/a" in line


def _eval_args(*argv):
    import argparse

    parser = argparse.ArgumentParser()
    evaluate.add_arguments(parser)
    return parser.parse_args(["some_run", *argv])


def test_probe_options_default_to_off():
    args = _eval_args()
    assert args.saber_mass_kg is None and args.push_scale is None
    assert evaluate.probe_option_errors(evaluate.ALL_PASSES, args.saber_mass_kg, args.push_scale) == []


def test_probe_options_parse_as_floats():
    args = _eval_args("--saber-mass-kg", "0.75", "--push-scale", "1.5")
    assert args.saber_mass_kg == 0.75 and args.push_scale == 1.5


@pytest.mark.parametrize("value", [0.0, -0.5, float("nan"), float("inf")])
def test_probe_options_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match="--push-scale must be a positive finite number"):
        evaluate.positive_finite("--push-scale", value)


def test_a_probe_option_without_its_pass_is_refused_before_mjlab_loads():
    # evaluate() would import torch/mjlab after this check; the fencing venv has neither.
    with pytest.raises(ValueError, match="--saber-mass-kg 0.5 needs the saber_mass pass"):
        evaluate.evaluate(_eval_args("--passes", "push", "--saber-mass-kg", "0.5"))
    with pytest.raises(ValueError, match="--push-scale 2.0 needs the push pass"):
        evaluate.evaluate(_eval_args("--passes", "saber_mass", "--push-scale", "2"))
    with pytest.raises(ValueError, match="--saber-mass-kg must be a positive"):
        evaluate.evaluate(_eval_args("--passes", "saber_mass", "--saber-mass-kg", "0"))


def test_scaled_velocity_range_scales_every_axis_and_leaves_the_input_alone():
    training = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2), "yaw": (-0.78, 0.78)}
    doubled = evaluate.scaled_velocity_range(training, 2.0)
    assert doubled == {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-0.4, 0.4), "yaw": (-1.56, 1.56)}
    assert training["x"] == (-0.5, 0.5)


@pytest.mark.parametrize("mass", [0.12, 0.2, 0.35, 0.5, 0.75, 1.0])
def test_fixed_mass_alpha_inverts_the_pseudo_inertia_mass_scale(mass):
    alpha = evaluate.fixed_mass_alpha(mass, 0.2)
    assert 0.2 * math.exp(2 * alpha) == pytest.approx(mass)


def test_fixed_mass_alpha_matches_the_saber_task_training_range_endpoints():
    pytest.importorskip("mujoco")
    from fencing.saber.mjlab_task import saber_alpha_range
    from fencing.saber.spec import MASS_RANDOMIZATION_KG, NOMINAL_SABER

    low, high = saber_alpha_range()
    assert evaluate.fixed_mass_alpha(MASS_RANDOMIZATION_KG[0], NOMINAL_SABER.total_mass) == pytest.approx(low)
    assert evaluate.fixed_mass_alpha(MASS_RANDOMIZATION_KG[1], NOMINAL_SABER.total_mass) == pytest.approx(high)


NOMINAL_INERTIA = (5.2325e-05, 1.3945525e-02, 1.3932775e-02)


def test_check_saber_mass_accepts_a_correct_read_back_in_any_principal_order():
    scale = 0.75 / 0.2
    # pseudo_inertia re-diagonalizes: the principal moments can come back sorted.
    inertias = [sorted(i * scale for i in NOMINAL_INERTIA)] * 3
    measured = evaluate.check_saber_mass([0.75, 0.75, 0.7501], inertias, 0.2, NOMINAL_INERTIA, 0.75)
    assert measured["saber_mass_kg_measured"] == [0.75, 0.7501]
    assert measured["saber_inertia_scale_measured"] == pytest.approx([scale, scale])


def test_check_saber_mass_refuses_a_sim_still_at_the_nominal_saber():
    """The failure the probe guards against: asking for 0.75 kg and simulating 0.20 kg."""
    with pytest.raises(ValueError, match=r"0\.2-0\.2 kg, not the requested 0\.75 kg"):
        evaluate.check_saber_mass([0.2, 0.2], [NOMINAL_INERTIA] * 2, 0.2, NOMINAL_INERTIA, 0.75)


def test_check_saber_mass_refuses_mass_scaled_without_inertia():
    with pytest.raises(ValueError, match="saber inertia read back"):
        evaluate.check_saber_mass([0.5, 0.5], [NOMINAL_INERTIA] * 2, 0.2, NOMINAL_INERTIA, 0.5)


def test_mjlab_gap_diffs_shared_metrics(tmp_path):
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps({"seconds": 20.0, "nominal": {
        "num_envs": 256, "success_rate": 0.9, "joint_angle_error_rad": 0.05, "blade_tip_error_m": None}}))
    gap = sim2sim_cli.mjlab_gap({"success_rate": 1.0, "joint_angle_error_rad": 0.08, "blade_tip_error_m": None},
                                metrics_json)
    assert gap["mjlab_seconds"] == 20.0
    assert gap["mjlab_num_envs"] == 256
    assert set(gap["metrics"]) == {"success_rate", "joint_angle_error_rad"}
    assert gap["metrics"]["joint_angle_error_rad"]["diff"] == pytest.approx(0.03)


def test_mjlab_gap_without_metrics_or_nominal(tmp_path):
    assert sim2sim_cli.mjlab_gap({}, tmp_path / "missing.json") is None
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps({"nominal": None, "robustness": {}}))
    assert sim2sim_cli.mjlab_gap({"success_rate": 1.0}, metrics_json)["metrics"] == {}


def test_resolve_export_dir_accepts_an_export_dir(tmp_path):
    (tmp_path / "policy.onnx").write_bytes(b"")
    assert sim2sim_cli.resolve_export_dir(str(tmp_path), None) == tmp_path.resolve()
    with pytest.raises(ValueError, match="--checkpoint"):
        sim2sim_cli.resolve_export_dir(str(tmp_path), "500")

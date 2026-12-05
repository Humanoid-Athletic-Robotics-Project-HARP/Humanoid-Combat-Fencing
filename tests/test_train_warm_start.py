"""Warm start (fencing.train.warm_start): the rescaled checkpoint commands the same joint targets.

The scale arithmetic runs in the fencing venv. The checkpoint tests need torch and are skipped
there; run them in the mjlab venv (docs/evaluation.md, Tests):

    PYTHONPATH=src ~/hcf-data/venvs/mjlab/bin/python -m pytest -q -p no:cacheprovider tests/test_train_warm_start.py
"""

from __future__ import annotations

import numpy as np
import pytest

from fencing.train import warm_start

JOINTS = ("left_wrist_pitch_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint", "right_elbow_joint")
PLAIN_SCALE = {".*_wrist_pitch_joint": 0.075, ".*_wrist_yaw_joint": 0.075, ".*_elbow_joint": 0.35}
SABER_SCALE = {"left_wrist_pitch_joint": 0.075, "right_wrist_pitch_joint": 0.25,
               "right_wrist_yaw_joint": 0.25, "left_wrist_yaw_joint": 0.075, ".*_elbow_joint": 0.35}


def test_per_joint_scale_resolves_regex_keys_in_joint_order():
    assert warm_start.per_joint_scale(PLAIN_SCALE, JOINTS).tolist() == [0.075, 0.075, 0.075, 0.35]
    assert warm_start.per_joint_scale(0.5, JOINTS).tolist() == [0.5] * 4


def test_per_joint_scale_fails_when_a_joint_has_no_entry_or_two():
    with pytest.raises(ValueError, match="0 entries matching joint 'right_elbow_joint'"):
        warm_start.per_joint_scale({".*_wrist_.*": 0.075}, JOINTS)
    with pytest.raises(ValueError, match="2 entries matching joint 'left_wrist_pitch_joint'"):
        warm_start.per_joint_scale({**PLAIN_SCALE, "left_wrist_pitch_joint": 0.1}, JOINTS)


def test_scale_ratio_is_old_over_new_and_exactly_one_where_the_scale_is_unchanged():
    ratio = warm_start.scale_ratio(PLAIN_SCALE, SABER_SCALE, JOINTS)
    assert ratio.tolist() == [1.0, 0.075 / 0.25, 0.075 / 0.25, 1.0]


def test_scale_ratio_rejects_a_nonpositive_scale():
    with pytest.raises(ValueError, match="must be positive"):
        warm_start.scale_ratio(PLAIN_SCALE, {**SABER_SCALE, ".*_elbow_joint": 0.0}, JOINTS)


# ---------------------------------------------------------------- checkpoints (torch)

NUM_ACTIONS = 4
ACTOR_OBS, CRITIC_OBS = 11, 15
EPS = warm_start.NORMALIZER_EPS


def _state(torch, generator, num_obs: int, num_outputs: int, std_key: str | None) -> dict:
    def rand(*shape):
        return torch.rand(*shape, generator=generator, dtype=torch.float64)

    std = 0.2 + rand(1, num_obs)
    state = {
        "obs_normalizer._mean": rand(1, num_obs) - 0.5, "obs_normalizer._std": std,
        "obs_normalizer._var": std.square(), "obs_normalizer.count": torch.tensor(1000),
        "mlp.0.weight": rand(8, num_obs) - 0.5, "mlp.0.bias": rand(8) - 0.5,
        "mlp.2.weight": rand(num_outputs, 8) - 0.5, "mlp.2.bias": rand(num_outputs) - 0.5,
    }
    if std_key == "distribution.std_param":
        state[std_key] = 0.1 + rand(num_outputs)
    elif std_key == "distribution.log_std_param":
        state[std_key] = (0.1 + rand(num_outputs)).log()
    return state


def _checkpoint(torch, std_key: str = "distribution.std_param") -> dict:
    generator = torch.Generator().manual_seed(0)
    return {"actor_state_dict": _state(torch, generator, ACTOR_OBS, NUM_ACTIONS, std_key),
            "critic_state_dict": _state(torch, generator, CRITIC_OBS, 1, None),
            "optimizer_state_dict": {"state": {}}, "iter": 2999,
            "infos": {"env_state": {"common_step_counter": 72000}}}


def _forward(torch, state: dict, obs):
    """rsl_rl's MLPModel: EmpiricalNormalization, then Linear-ELU-Linear."""
    x = (obs - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + EPS)
    hidden = torch.nn.functional.elu(x @ state["mlp.0.weight"].T + state["mlp.0.bias"])
    return hidden @ state["mlp.2.weight"].T + state["mlp.2.bias"]


def _obs_pair(torch, num_obs: int, ratio):
    """The same situation seen by the old and the new policy: only the last action differs, by `ratio`."""
    obs = torch.rand(5, num_obs, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 4 - 2
    rescaled = obs.clone()
    rescaled[:, -NUM_ACTIONS:] *= ratio
    return obs, rescaled


RATIO = np.array([1.0, 0.3, 0.3, 2.0])


def test_rescaled_actor_commands_the_same_joint_targets():
    torch = pytest.importorskip("torch")
    old = _checkpoint(torch)
    new = warm_start.rescale_actions(old, RATIO)
    ratio = torch.as_tensor(RATIO)
    obs, rescaled_obs = _obs_pair(torch, ACTOR_OBS, ratio)
    old_actions = _forward(torch, old["actor_state_dict"], obs)
    new_actions = _forward(torch, new["actor_state_dict"], rescaled_obs)
    # target = default + scale * action and new_scale = old_scale / ratio, so the targets agree
    # exactly when the new action is the old one times ratio.
    torch.testing.assert_close(new_actions, old_actions * ratio, rtol=1e-12, atol=1e-12)


def test_rescaled_critic_gives_the_same_value_for_the_same_situation():
    torch = pytest.importorskip("torch")
    old = _checkpoint(torch)
    new = warm_start.rescale_actions(old, RATIO)
    obs, rescaled_obs = _obs_pair(torch, CRITIC_OBS, torch.as_tensor(RATIO))
    torch.testing.assert_close(_forward(torch, new["critic_state_dict"], rescaled_obs),
                               _forward(torch, old["critic_state_dict"], obs), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("std_key", ["distribution.std_param", "distribution.log_std_param"])
def test_action_noise_is_rescaled_with_the_action_in_scalar_and_log_form(std_key):
    torch = pytest.importorskip("torch")
    old = _checkpoint(torch, std_key)
    new = warm_start.rescale_actions(old, RATIO)

    def std(checkpoint):
        value = checkpoint["actor_state_dict"][std_key]
        return value.exp() if "log" in std_key else value

    torch.testing.assert_close(std(new), std(old) * torch.as_tensor(RATIO), rtol=1e-12, atol=1e-12)


def test_rescale_leaves_the_source_untouched_keeps_var_as_std_squared_and_restarts_the_iterations():
    torch = pytest.importorskip("torch")
    old = _checkpoint(torch)
    before = {k: v.clone() for k, v in old["actor_state_dict"].items()}
    new = warm_start.rescale_actions(old, RATIO)
    assert all(torch.equal(old["actor_state_dict"][k], v) for k, v in before.items())
    assert old["iter"] == 2999 and new["iter"] == 0
    assert old["infos"]["env_state"]["common_step_counter"] == 72000
    assert new["infos"]["env_state"]["common_step_counter"] == 0
    for group in ("actor_state_dict", "critic_state_dict"):
        torch.testing.assert_close(new[group]["obs_normalizer._var"], new[group]["obs_normalizer._std"].square())
    # Inputs that are not the last action keep their statistics.
    assert torch.equal(new["actor_state_dict"]["obs_normalizer._mean"][:, :-NUM_ACTIONS],
                       old["actor_state_dict"]["obs_normalizer._mean"][:, :-NUM_ACTIONS])


def test_a_ratio_of_one_changes_nothing_but_the_iteration_count():
    torch = pytest.importorskip("torch")
    old = _checkpoint(torch)
    new = warm_start.rescale_actions(old, np.ones(NUM_ACTIONS))
    for group in ("actor_state_dict", "critic_state_dict"):
        for key, value in old[group].items():
            torch.testing.assert_close(new[group][key], value, rtol=1e-15, atol=1e-15)


def test_rescale_fails_loudly_on_the_wrong_number_of_joints_or_a_std_too_small_to_rescale():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="4 outputs but the action scale has 3 joints"):
        warm_start.rescale_actions(_checkpoint(torch), np.ones(3))
    tiny = _checkpoint(torch)
    tiny["actor_state_dict"]["obs_normalizer._std"][0, -1] = 1e-4
    with pytest.raises(ValueError, match="too small to rescale"):
        warm_start.rescale_actions(tiny, np.array([1.0, 1.0, 1.0, 0.3]))


def test_require_actions_last_names_the_group_that_breaks_the_assumption():
    from types import SimpleNamespace

    def cfg(actor_terms, critic_terms):
        return SimpleNamespace(observations={"actor": SimpleNamespace(terms=dict.fromkeys(actor_terms)),
                                             "critic": SimpleNamespace(terms=dict.fromkeys(critic_terms))})

    warm_start.require_actions_last(cfg(["joint_pos", "actions"], ["body_pos", "actions"]))
    with pytest.raises(ValueError, match="last critic observation term"):
        warm_start.require_actions_last(cfg(["joint_pos", "actions"], ["actions", "body_pos"]))


def test_prepare_writes_a_saber_scale_checkpoint_next_to_the_new_run(tmp_path):
    """End to end on the real tasks: a plain-task checkpoint, prepared for the saber task."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    from mjlab.tasks.registry import load_env_cfg

    from fencing import paths
    from fencing.saber.mjlab_task import SABER_WRIST_JOINTS, TASK_ID, register
    from fencing.train import naming

    register()
    plain, saber = load_env_cfg(paths.TRACKING_TASK), load_env_cfg(TASK_ID)
    joints = warm_start.robot_joint_names(saber)
    assert joints == warm_start.robot_joint_names(plain) and len(joints) == 29

    source_run = tmp_path / "2026-01-01_00-00-00_thrust_v1_nosaber"
    (source_run / "params").mkdir(parents=True)
    scale_lines = "".join(f"      {key}: {value}\n" for key, value in plain.actions["joint_pos"].scale.items())
    (source_run / "params" / "env.yaml").write_text(f"actions:\n  joint_pos:\n    scale:\n{scale_lines}seed: 1\n")
    generator = torch.Generator().manual_seed(0)
    checkpoint = {"actor_state_dict": _state(torch, generator, 40, 29, "distribution.std_param"),
                  "critic_state_dict": _state(torch, generator, 50, 1, None), "iter": 2999}
    torch.save(checkpoint, source_run / "model_2999.pt")

    log_dir = tmp_path / "2026-01-02_00-00-00_thrust_v1_saberft"
    out, record = warm_start.prepare(source_run, source_run / "model_2999.pt", saber, log_dir)

    assert out == log_dir / "warm_start_model_2999.pt" and naming.list_checkpoints(log_dir) == []
    old_wrist = warm_start.per_joint_scale(plain.actions["joint_pos"].scale, SABER_WRIST_JOINTS)
    new_wrist = warm_start.per_joint_scale(saber.actions["joint_pos"].scale, SABER_WRIST_JOINTS)
    assert record["action_rescale"] == pytest.approx(dict(zip(SABER_WRIST_JOINTS, old_wrist / new_wrist)))
    assert record["source_iteration"] == 2999 and record["file"] == out.name
    loaded = torch.load(out, weights_only=False)
    rows = [joints.index(joint) for joint in SABER_WRIST_JOINTS]
    ratio = torch.as_tensor(old_wrist / new_wrist)
    torch.testing.assert_close(loaded["actor_state_dict"]["mlp.2.bias"][rows],
                               checkpoint["actor_state_dict"]["mlp.2.bias"][rows] * ratio)
    assert loaded["iter"] == 0


def _with_adam_state(torch, checkpoint: dict) -> dict:
    """Adam moments for every actor parameter then every critic one, in PPO's parameter order."""
    generator = torch.Generator().manual_seed(2)
    parameters = [value for group in ("actor_state_dict", "critic_state_dict")
                  for key, value in checkpoint[group].items() if not key.startswith("obs_normalizer.")]
    checkpoint["optimizer_state_dict"] = {"state": {
        index: {"step": torch.tensor(60000.0),
                "exp_avg": torch.rand(value.shape, generator=generator, dtype=torch.float64) - 0.5,
                "exp_avg_sq": torch.rand(value.shape, generator=generator, dtype=torch.float64)}
        for index, value in enumerate(parameters)}, "param_groups": [{"lr": 5e-5}]}
    return checkpoint


def test_adam_moments_follow_the_gradient_scale_of_the_rescaled_rows_only():
    torch = pytest.importorskip("torch")
    old = _with_adam_state(torch, _checkpoint(torch))
    new = warm_start.rescale_actions(old, RATIO)
    ratio = torch.as_tensor(RATIO)
    keys = [key for key in old["actor_state_dict"] if not key.startswith("obs_normalizer.")]
    old_state, new_state = old["optimizer_state_dict"]["state"], new["optimizer_state_dict"]["state"]
    expected = {"mlp.2.weight": ratio[:, None], "mlp.2.bias": ratio, "distribution.std_param": ratio}
    for index in old_state:
        scale = expected.get(keys[index]) if index < len(keys) else None
        scale = torch.ones(()) if scale is None else scale
        torch.testing.assert_close(new_state[index]["exp_avg"], old_state[index]["exp_avg"] / scale)
        torch.testing.assert_close(new_state[index]["exp_avg_sq"], old_state[index]["exp_avg_sq"] / scale.square())
    # Adam's step direction m / sqrt(v) is what the source would have taken, per parameter.
    row = keys.index("mlp.2.bias")
    torch.testing.assert_close(new_state[row]["exp_avg"] / new_state[row]["exp_avg_sq"].sqrt(),
                               old_state[row]["exp_avg"] / old_state[row]["exp_avg_sq"].sqrt())


def test_an_optimizer_state_that_does_not_match_the_actor_is_refused():
    torch = pytest.importorskip("torch")
    checkpoint = _with_adam_state(torch, _checkpoint(torch))
    state = checkpoint["optimizer_state_dict"]["state"]
    state[0], state[1] = state[1], state[0]
    with pytest.raises(ValueError, match="unknown optimizer layout"):
        warm_start.rescale_actions(checkpoint, RATIO)


def test_launch_refuses_two_starting_points_and_a_checkpoint_without_a_run(tmp_path):
    import argparse

    from fencing.train import launch

    motion = tmp_path / "thrust_v1_mjlab.npz"
    motion.write_bytes(b"")
    parser = argparse.ArgumentParser()
    launch.add_arguments(parser)
    both = parser.parse_args([str(motion), "--name", "x", "--resume", "a", "--warm-start", "b"])
    with pytest.raises(ValueError, match="pass one"):
        launch.run(both)
    alone = parser.parse_args([str(motion), "--name", "x", "--checkpoint", "2999"])
    with pytest.raises(ValueError, match="--resume or --warm-start"):
        launch.run(alone)


def test_background_launch_passes_the_warm_start_on(tmp_path, monkeypatch):
    import argparse

    from fencing.train import launch

    motion = tmp_path / "thrust_v1_mjlab.npz"
    motion.write_bytes(b"")
    spawned = {}
    monkeypatch.setattr(launch, "spawn_background", lambda argv, run_name: spawned.update(argv=argv) or 0)
    parser = argparse.ArgumentParser()
    launch.add_arguments(parser)
    launch.run(parser.parse_args([str(motion), "--name", "saberft", "--warm-start", "thrust_v1_nosaber",
                                  "--checkpoint", "2999"]))
    argv = spawned["argv"]
    assert argv[argv.index("--warm-start") + 1] == "thrust_v1_nosaber"
    assert argv[argv.index("--checkpoint") + 1] == "2999"

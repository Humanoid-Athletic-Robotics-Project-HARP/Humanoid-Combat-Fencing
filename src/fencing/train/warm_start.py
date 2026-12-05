"""Warm start: carry a trained checkpoint over to a task with a different action scale.

`fencing train run ... --warm-start <run>` starts a new run from another run's weights instead of
from scratch. The case it exists for: the no-saber tracking policies (Mjlab-Tracking-Flat-Unitree-G1)
as the starting point of the saber policies (Fencing-Tracking-Flat-G1-Saber), docs/saber.md.

The two tasks differ in the joint_pos action scale (the saber task widens the right wrist pitch
and yaw from 0.075 to 0.25 rad per unit action), so the source weights cannot be loaded as they
are: the same network would command wrist targets 3.3 times as far from the default pose. With
r_j = old_scale_j / new_scale_j per action j, `rescale_actions` makes the new policy command
exactly the PD targets the old one did:

    actor last layer    weight[j, :] *= r_j, bias[j] *= r_j      (action mean)
    action noise std    std[j] *= r_j                            (same noise in PD-target space)
    last-action input   in the actor and critic observation normalizers, mean[j] *= r_j and
                        std[j] = r_j (std[j] + eps) - eps (var = std^2), so the (now r_j times
                        smaller) last action still normalizes, as (x - mean) / (std + eps), to
                        exactly the value the network was trained on

    Adam moments        of those rows: the gradient of a parameter scaled by r_j is 1/r_j times as
                        large, so exp_avg /= r_j and exp_avg_sq /= r_j^2. Left alone, the second
                        moment lags and the rescaled rows take steps about 1/r_j times too large
                        for the first tens of iterations.

The iteration counter and mjlab's env step counter are reset to 0, so the new run's checkpoints
count its own iterations (model_<N-1>.pt after N, like a run from scratch). The learning rate is
the source's adapted one (the optimizer state carries it), not the task's initial rate.

What does not carry over exactly: the reward. A new term (the saber task's blade_tip_pos) and the
action-rate penalty, which is on raw actions, shift the critic's target; it re-fits in training.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ACTION_OBS_TERM = "actions"
WARM_START_PREFIX = "warm_start_"
# Compared as floats read back from env.yaml: anything closer than this is the same scale.
SAME_SCALE_RTOL = 1e-9
# rsl_rl EmpiricalNormalization's default eps; mjlab's runner configs do not override it.
NORMALIZER_EPS = 1e-2


def per_joint_scale(scale, joint_names: list[str] | tuple[str, ...]) -> np.ndarray:
    """A joint_pos action scale (one float, or {regex: float} as mjlab takes it) per joint."""
    if isinstance(scale, (int, float)):
        return np.full(len(joint_names), float(scale))
    values = []
    for joint in joint_names:
        matches = [float(value) for key, value in scale.items() if re.fullmatch(key, joint)]
        if len(matches) != 1:
            raise ValueError(f"action scale has {len(matches)} entries matching joint {joint!r} (need exactly 1); "
                             f"keys: {sorted(scale)}")
        values.append(matches[0])
    return np.array(values)


def scale_ratio(old_scale, new_scale, joint_names: list[str] | tuple[str, ...]) -> np.ndarray:
    """r_j = old_j / new_j: what an action must be multiplied by to keep its PD target."""
    old, new = per_joint_scale(old_scale, joint_names), per_joint_scale(new_scale, joint_names)
    if np.any(old <= 0) or np.any(new <= 0):
        raise ValueError(f"action scales must be positive; old {old.tolist()}, new {new.tolist()}")
    ratio = old / new
    ratio[np.isclose(ratio, 1.0, rtol=SAME_SCALE_RTOL, atol=0.0)] = 1.0
    return ratio


def _last_linear(state: dict) -> str:
    """Key prefix of the output layer of an rsl_rl MLP state dict ("mlp.6" for three hidden layers)."""
    layers = sorted({int(m.group(1)) for key in state if (m := re.fullmatch(r"mlp\.(\d+)\.weight", key))})
    if not layers:
        raise ValueError(f"no mlp.<k>.weight in the state dict (keys: {sorted(state)})")
    return f"mlp.{layers[-1]}"


def _rescale_action_inputs(state: dict, ratio, what: str, eps: float) -> None:
    """Rescale the normalizer statistics of the last-action observation: the last len(ratio) inputs."""
    count = ratio.shape[0]
    keys = {name: f"obs_normalizer.{name}" for name in ("_mean", "_std", "_var")}
    for key in keys.values():
        if key not in state:
            raise ValueError(f"{what} has no {key}: observation normalization is off, so the first layer's "
                             "weights would need rescaling instead, which is not implemented")
        if state[key].shape[-1] < count:
            raise ValueError(f"{what} {key} has {state[key].shape[-1]} inputs, fewer than the {count} actions")
    ratio = ratio.to(state[keys["_std"]])
    std = ratio * (state[keys["_std"]][..., -count:] + eps) - eps
    if bool((std <= 0).any()):
        worst = int(std.flatten().argmin())
        raise ValueError(f"{what}: last-action input {worst} has running std "
                         f"{float(state[keys['_std']][..., -count:].flatten()[worst]):.4g}, too small to rescale by "
                         f"{float(ratio[worst]):.4g} with normalizer eps {eps}")
    state[keys["_mean"]][..., -count:] *= ratio
    state[keys["_std"]][..., -count:] = std
    state[keys["_var"]][..., -count:] = std.square()


def _rescale_adam_moments(optimizer_state: dict, actor: dict, rescaled: dict) -> None:
    """Scale the Adam moments of the actor parameters in `rescaled` ({key: ratio tensor shaped to
    broadcast over that parameter}).

    rsl_rl's PPO optimizes the actor's parameters first, in the actor's own parameter order, which
    is the state dict's order without the normalizer buffers; each one's shape is checked against
    its moments so a different layout fails here instead of scaling the wrong tensor.
    """
    state = optimizer_state.get("state") or {}
    if not state:
        return
    parameters = [key for key in actor if not key.startswith("obs_normalizer.")]
    for index, key in enumerate(parameters):
        moments = state.get(index)
        if moments is None or tuple(moments["exp_avg"].shape) != tuple(actor[key].shape):
            raise ValueError(f"optimizer state {index} does not belong to actor parameter {key!r} "
                             f"(shape {tuple(actor[key].shape)}): unknown optimizer layout")
        if key in rescaled:
            ratio = rescaled[key].to(moments["exp_avg"])
            moments["exp_avg"] /= ratio
            moments["exp_avg_sq"] /= ratio.square()


def rescale_actions(checkpoint: dict, ratio: np.ndarray, normalizer_eps: float = NORMALIZER_EPS) -> dict:
    """A copy of an rsl_rl checkpoint whose actions are `ratio` times the original's (module docstring).

    The last-action observation term must be the last term of the actor and of the critic
    observations: its normalizer statistics are rescaled as the last len(ratio) inputs. The caller
    checks that against the task (`require_actions_last`).
    """
    import copy

    import torch

    result = copy.deepcopy(checkpoint)
    ratio_t = torch.as_tensor(np.asarray(ratio, dtype=np.float64))
    actor, critic = result["actor_state_dict"], result["critic_state_dict"]
    output = _last_linear(actor)
    weight, bias = actor[f"{output}.weight"], actor[f"{output}.bias"]
    if weight.shape[0] != ratio_t.shape[0]:
        raise ValueError(f"the actor has {weight.shape[0]} outputs but the action scale has {ratio_t.shape[0]} joints")
    weight *= ratio_t.to(weight)[:, None]
    bias *= ratio_t.to(bias)
    rescaled = {f"{output}.weight": ratio_t[:, None], f"{output}.bias": ratio_t}
    if "distribution.std_param" in actor:
        actor["distribution.std_param"] *= ratio_t.to(actor["distribution.std_param"])
        rescaled["distribution.std_param"] = ratio_t
    elif "distribution.log_std_param" in actor:
        # Shifted, not scaled: its gradient, and so its Adam moments, are unchanged.
        actor["distribution.log_std_param"] += ratio_t.to(actor["distribution.log_std_param"]).log()
    else:
        raise ValueError(f"the actor has no learned action std (keys: {sorted(actor)})")
    _rescale_adam_moments(result.get("optimizer_state_dict") or {}, actor, rescaled)
    _rescale_action_inputs(actor, ratio_t, "actor", normalizer_eps)
    _rescale_action_inputs(critic, ratio_t, "critic", normalizer_eps)
    result["iter"] = 0
    env_state = (result.get("infos") or {}).get("env_state")
    if env_state and "common_step_counter" in env_state:
        env_state["common_step_counter"] = 0
    return result


def require_actions_last(env_cfg) -> None:
    """The last-action term must close both observation groups (what rescale_actions assumes)."""
    for group in ("actor", "critic"):
        terms = list(env_cfg.observations[group].terms)
        if not terms or terms[-1] != ACTION_OBS_TERM:
            raise ValueError(f"warm start needs {ACTION_OBS_TERM!r} as the last {group} observation term, "
                             f"got {terms}")


def robot_joint_names(env_cfg) -> list[str]:
    """The robot's actuated joints in model order, which is the order of the joint_pos action."""
    import mujoco

    model = env_cfg.scene.entities["robot"].spec_fn().compile()
    return [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]


def prepare(source_run: Path, source_checkpoint: Path, env_cfg, log_dir: Path) -> tuple[Path, dict]:
    """Write the source checkpoint, rescaled to env_cfg's action scale, into `log_dir`.

    Returns (file, record): the file is `log_dir/warm_start_<source checkpoint name>` (not a
    `model_<N>.pt`, so it is never mistaken for one of the new run's own checkpoints), and the
    record is what run.json keeps about it.
    """
    import torch

    from fencing.train import provenance

    require_actions_last(env_cfg)
    old_scale = provenance.trained_action_scale(source_run)
    if old_scale is None:
        raise ValueError(f"{source_run} has no per-joint action scale in params/env.yaml: cannot tell how "
                         "its actions map to joint targets")
    joint_names = robot_joint_names(env_cfg)
    ratio = scale_ratio(old_scale, env_cfg.actions["joint_pos"].scale, joint_names)
    checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    out = Path(log_dir) / f"{WARM_START_PREFIX}{source_checkpoint.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rescale_actions(checkpoint, ratio), out)
    param_groups = (checkpoint.get("optimizer_state_dict") or {}).get("param_groups") or [{}]
    record = {
        "source_run": str(source_run),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": provenance.sha256_file(source_checkpoint),
        "source_task": (provenance.read_run_json(source_run) or {}).get("task"),
        "source_iteration": int(checkpoint.get("iter", -1)),
        "source_learning_rate": param_groups[0].get("lr"),
        "file": out.name,
        "action_rescale": {joint: float(r) for joint, r in zip(joint_names, ratio) if r != 1.0},
    }
    return out, record

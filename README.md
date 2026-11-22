<div align="center">

# 🤺 Humanoid Combat Fencing

**Teaching a humanoid robot to fence with a saber.**

A community project from the **Humanoid Athletic Robotics Project (HARP)**

![Robot](https://img.shields.io/badge/robot-Unitree%20G1%20(29%20DoF)-1f6feb)
![Weapon](https://img.shields.io/badge/weapon-saber-8957e5)
![Simulation](https://img.shields.io/badge/sim-mjlab%20%7C%20Isaac%20Sim%204.5-2ea44f)
![Status](https://img.shields.io/badge/status-Goal%201%20simulation%20done-yellowgreen)
![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

[Goals](#-goals) · [Approach](#-approach) · [Current work](#-current-work) · [Roadmap](docs/roadmap.md) · [Get involved](#-get-involved)

</div>

---

## Why fencing?

Fencing is a hard test of whole-body control. It needs:

- a **low, wide stance** held in balance
- **fast, explosive lunges** with a clean landing and recovery
- **precise arm and wrist movement** to place the blade
- and, in the end, **reacting to an opponent** in a fraction of a second

If a humanoid can fence, it can do many other athletic motions.

---

## 🎯 Goals

We work towards four goals. Each one builds on the one before it.

| | Goal | The robot can… | Status |
|:-:|---|---|:-:|
| **1** | **Footwork and saber coordination** | Advance, retreat and lunge; parry and hit; do an advance-lunge with a cut. All learned from human fencing video | 🟡 Passing in simulation; hardware tests next |
| **2** | **Targeted hits and perception** | Hit a chosen target on a stationary dummy, and see the opponent's blade with its own camera | ⚪ Planned |
| **3** | **Footwork and bladework aimed at a target** | Close the distance and pick an attack (e.g. advance-lunge to the flank) to hit a given target | ⚪ Planned |
| **4** | **Reactive and autonomous fencing** | Parry an incoming attack in real time and, in the end, fence a short bout on its own | ⚪ Stretch |

Goal 1 **replays** motions learned from video. Goals 2–4 need the robot to **aim and react**, which takes new methods (goal-conditioned and reactive policies) and perception. Details for every goal are in the **[roadmap](docs/roadmap.md)**.

---

## 🛠 Approach

Goal 1 turns ordinary fencing video into robot motion:

```mermaid
flowchart LR
    A["🎥 Fencing video"] -->|GVHMR| B["🧍 Human motion<br/>(SMPL-X)"]
    B -->|GMR| C["🤖 G1 reference<br/>motion"]
    C -->|BeyondMimic RL| D["🧠 Tracking<br/>policy"]
    D --> E["💻 Simulation<br/>Isaac Sim + MuJoCo"]
    E -->|human-supervised| F["🦾 Real G1"]
```

| Step | Tool | What it does |
|---|---|---|
| Video → human motion | [GVHMR](https://github.com/zju3dv/GVHMR) | Estimates the fencer's 3D body pose from a single camera |
| Human → robot motion | [GMR](https://github.com/YanjieZe/GMR) | Maps that motion onto the G1's joints and proportions |
| Robot motion → policy | [BeyondMimic](https://arxiv.org/abs/2508.08241) via [mjlab](https://github.com/mujocolab/mjlab) | Trains a whole-body tracking policy with RL, using one fixed recipe for every motion. The original Isaac Lab code is kept as a second simulator ([ADR 0001](docs/adr/0001-training-stack.md)) |
| Simulation → hardware | mjlab, Isaac Sim, [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) | Each policy passes sim-to-sim before any supervised test on the real robot |

**Our rule:** when a motion fails, we fix the **data** (foot contacts, vertical drift, segment choice) before changing the training recipe.

---

## 📍 Current work

### Goal 1 motions, easiest first

| # | Motion | What it tests |
|:-:|---|---|
| 1 | En garde | Balance in the fencing stance |
| 2 | Advance / retreat | Footwork and shifting weight |
| 3 | Extension | Precise arm movement while balanced |
| 4 | Lunge | Fast, explosive whole-body movement; the main footwork challenge |
| 5 | Parries | Precise blade positions; wrist range |
| 6 | Hits | Fast arm and wrist motion ending at a precise blade position |
| 7 | Advance-lunge with hit | Everything above in one motion |

Since 2026-11-13 every tracking policy, bladework included, is trained **without the saber** in hand (plain G1, run tag `nosaber`), on the GVHMR motions with level soles ([pipeline.md](docs/pipeline.md)). Balancing with the saber is planned as a separate PPO policy afterwards. The earlier saber-task policies stay in the results as saber-task results.

### Goal 1 phases

| Phase | Description | Status |
|:-:|---|:-:|
| 1.0 | Repository setup and pinned upstream code | ✅ Done |
| 1.1 | Environments: Mac, the WSL2 GPU PC (mjlab) and motion_tracking_controller ([mtc.md](docs/mtc.md)) done; Isaac Lab (does not run on WSL2) and SMPL-X still open | 🟡 In progress |
| 1.2 | Train one known motion end to end to prove the pipeline: LAFAN1 `dance1_subject2` trained to the upstream 30,000 iterations; passes every gate in mjlab, CPU MuJoCo, CPU PhysX and the C++ controller (joint 0.093 vs 0.10); no Isaac Lab run | 🟡 In progress |
| 1.3 | Saber and hardware decisions (grip, wrist range, sim model): [ADR 0002](docs/adr/0002-saber-grip-and-mount.md), [saber.md](docs/saber.md) | 🟡 Mostly done |
| 1.4 | Fencing motion dataset: video → G1 motion ([pipeline.md](docs/pipeline.md)); all footwork (en garde, advance, retreat, lunge, advance-lunge) from video, GVHMR body pose with SMPL-X, planted soles levelled; bladework keyframed | 🟡 Mostly done |
| 1.5 | Train and evaluate all seven motions in simulation: on the MediaPipe-era motions 16 policies pass in mjlab, CPU MuJoCo, the motion_tracking_controller sim and CPU PhysX ([results](results/SUMMARY.md)); the no-saber retraining of all 17 GVHMR motions is running (2026-11-13); no Isaac Sim cross-check (it does not run on WSL2) | 🟡 Retraining without the saber |
| 1.6 | Human-supervised hardware tests | ⚪ Planned |

**This week:** [week plan, 9–15 Nov 2026](docs/plans/2026-11-09-week.md). Goal: the first fencing motion (en garde) working in simulation.

---

## 🚀 Getting started

```bash
git clone --recurse-submodules https://github.com/Humanoid-Athletic-Robotics-Project-HARP/Humanoid-Combat-Fencing.git
cd Humanoid-Combat-Fencing
scripts/setup_mac.sh            # Mac: retargeting, motion cleanup, playback (no training)
scripts/setup_linux_gpu.sh      # Linux + NVIDIA GPU: training (mjlab, Isaac Lab), GVHMR
```

**Requirements for training:** native Ubuntu 22.04 with an NVIDIA GPU, and a Weights & Biases organization (for the motion registry). The full guide, including the manual downloads (SMPL-X, GVHMR checkpoints) and commands for every phase, is in **[docs/setup.md](docs/setup.md)**.

Upstream projects (mjlab, BeyondMimic, Isaac Lab, GMR, GVHMR, motion_tracking_controller) are pinned git submodules in `third_party/`.

---

## 📁 Repository layout

| Path | Contents |
|---|---|
| [`docs/setup.md`](docs/setup.md) | Environment setup and commands for every phase |
| [`results/`](results/README.md) | Trained policies (ONNX and last checkpoint), scores from all four simulators, training curves, logs and pipeline intermediates; [`SUMMARY.md`](results/SUMMARY.md) is the table |
| [`docs/roadmap.md`](docs/roadmap.md) | All goals and phases; Goal 1 in detail |
| [`docs/adr/`](docs/adr/) | Decisions (e.g. the training stack) |
| [`docs/plans/`](docs/plans/) | Weekly plans |
| [`docs/log.md`](docs/log.md) | Every run and environment change |
| [`data/video_log.md`](data/video_log.md) | Links to source fencing videos (never the videos themselves) |
| [`motions/`](motions/) | Small retargeted G1 motion CSVs |
| [`training/`](training/) | Run notes and W&B links, no checkpoints |
| [`safety/checklist.md`](safety/checklist.md) | Checklist for human-led hardware tests |
| [`docs/hardware_tests.md`](docs/hardware_tests.md) | Phase 1.6 hardware test plan: policy per test, order, space, abort criteria, results template |
| [`scripts/`](scripts/) | Setup scripts and our own glue (`replay_csv.sh`) |
| `third_party/` | Upstream code as pinned git submodules |

---|---|
| [`docs/roadmap.md`](docs/roadmap.md) | All goals and phases; Goal 1 in detail |
| [`docs/plans/`](docs/plans/) | Weekly plans |
| [`data/video_log.md`](data/video_log.md) | Links to source fencing videos (never the videos themselves) |
| `motions/` | Small retargeted G1 motion CSVs *(coming)* |
| `training/` | Run notes and W&B links, no checkpoints *(coming)* |
| `safety/checklist.md` | Checklist for human-led hardware tests *(coming)* |
| `scripts/` | Our own glue scripts *(coming)* |
| `third_party/` | Upstream code as pinned git submodules *(coming)* |

---

## 🛡 Safety

> [!IMPORTANT]
> **Nothing in this repository sends commands to a real robot.**
> Hardware tests are run by people only, with a gantry or harness, a cleared space, and **foam or padded weapons only**.

---

## 🤝 Get involved

We welcome **fencers**, **roboticists** and **ML people**.

- **Fencers:** suggest clear, single-fencer saber clips for [`data/video_log.md`](data/video_log.md). Side-on, steady camera, whole body in frame. Drills and lessons are best.
- **Roboticists:** help with the saber grip, the wrist range and the sim model (Phase 1.3).
- **ML people:** help with motion cleanup, training and evaluation (Phases 1.4–1.5).

Open an issue or a pull request to get started.

---

## 📄 License

Code and docs in this repository are **Apache-2.0** (see [LICENSE](LICENSE)). Third-party projects keep their own licenses.

> [!WARNING]
> GVHMR, the SMPL / SMPL-X body models and the LAFAN1 dataset are restricted to **non-commercial research use**.

## 🙏 Acknowledgements

This project builds on [BeyondMimic](https://arxiv.org/abs/2508.08241) (Hybrid Robotics), [mjlab](https://github.com/mujocolab/mjlab), [GMR](https://github.com/YanjieZe/GMR) (Yanjie Ze et al.) and [GVHMR](https://github.com/zju3dv/GVHMR) (Zhejiang University 3D Vision Group).

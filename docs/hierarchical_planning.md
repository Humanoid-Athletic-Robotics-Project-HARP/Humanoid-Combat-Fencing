# Hierarchical planning: R&D plan

**Status:** proposal, 2026-11-28. Updated 2026-12-01: generate and train transitions instead of rebuilding every move to a shared guard. Nothing here has been trained. Covers the long-term path from single replayed motions (Goal 1) to choosing and sequencing moves against an opponent (Goals 3–4 in the [roadmap](roadmap.md)).

**How to read the claims.** *Measured* = computed from this repo's reference motions by [`scripts/skill_graph.py`](../scripts/skill_graph.py) or [`scripts/build_transition.py`](../scripts/build_transition.py), so it describes the references, not what a policy does. *Paper* = from the literature (see [Related work](#related-work) for how closely each was read). *Judgement* = my call, to be tested. All new gates are provisional.

## Summary

1. **The planner is not the first problem. The moves do not connect yet.** In the newest (GVHMR) set, no footwork motion hands over to any bladework motion, or back, within the pose screen. A planner today could only chain standing blade moves.
2. **Switching motions can turn the robot off the fencing line, and no current gate can see it.** By the controller's placement rule, `retreat_v2 → parry_quinte_v4` would turn the line 38°. This has not been checked in a rollout yet ([E1](#experiments)).
3. **Parrying on reaction alone looks too slow at standing distance,** even against our own cuts. Tactics must start with distance and reading footwork, not with a fast parry.
4. **Recommended design:** an explicit graph of moves with a learned chooser on top. Learn a continuous skill space later, if there is enough data for it.
5. **Do this now:** generate the missing transitions with IK and train on stitched phrases (H0). **There is no shared guard**: each move keeps its own start and end. Put GPU time into a stitched phrase (E3) before the remaining single-motion GVHMR policies, which would never see a transition.

## What we found

Reproduce with the fencing venv (add `--set trained` for the Goal 1 final set, `--json OUT` for every pair):

```bash
PYTHONPATH=src ~/hcf-data/venvs/fencing/bin/python scripts/skill_graph.py
```

The numbers below were run with MuJoCo 3.17 (the project pins 3.11). Only forward kinematics is used. An independent numpy version of it matched `lunge_v5_mjlab.npz` to under 1e-6 m.

### 1. The move graph is disconnected (measured)

For each ordered pair A → B, the script compares A's last frame with B's first. The pose screen is joint offset ≤ 0.10 rad and stance offset ≤ 5 cm. Both limits come from our switch tests in [mtc.md](mtc.md#entry-from-standby-2026-11-11): 0.097 rad worked, and being 15 cm off in stance failed six of ten chains. It is **a screen, not a gate**. A pair that fails might still work.

| Set | Pairs passing the pose screen | What they are |
|---|---|---|
| GVHMR (newest) | 101 of 256 | 100 pairs among the ten standing blade moves, plus en garde → itself |
| Trained (Goal 1 final) | 102 of 256 | the same 101 kinds of pair, plus `retreat_v1 → advance_v1` |

`retreat_v1 → advance_v1` is the only footwork pair that passes, and the only footwork chain we have run. It passed in the C++ controller, so the screen agrees with the one data point we have.

| GVHMR switch | Joint offset (rad) | Stance offset (cm) | Line turn (°) |
|---|---|---|---|
| any blade move → any blade move | 0.02 | 1 | +1 |
| advance → any blade move | 0.28 | 31 | −30 |
| retreat → any blade move | 0.28 | 18 | −38 |
| lunge → any blade move | 0.32 | 20 | −10 |
| parry quinte → advance | 0.28 | 15 | +24 |
| parry quinte → advance-lunge-cut | 0.20 | 17 | +5 |

- **Most of the gap is the sword arm** (0.58–0.62 rad on average after a step). Footwork keeps the arm from the video, not the saber guard. `en_garde_v4 → parry_quinte_v4` has the same problem (0.16 rad): the feet match and the arm does not.
- **Better cut points do not fix it.** A one-off search (not in the script) tried every exit frame of A from its first movement on, against B's opening frames. The eight footwork ↔ blade pairs it tried, lunges included, stayed at 0.17–0.34 rad, 8–37 cm apart in stance. Cut points do help footwork → footwork: advance → retreat drops from 0.14 to 0.06 rad, though the stance is 10 cm off. The search ignored velocity.
- **The stance column depends on the torso turn.** It compares each stance in its own torso heading, as the controller would place it. On a fixed fencing line, advance → parry is 14 cm, not 31 cm, plus a foot rotation of 35° (left) and 22° (right). Those are full 3D rotations, because the back foot also has to come down flat. A short step can cover both.
- **A hard switch is far outside the training resets.** Tracking resets vary each joint by ±0.1 rad, but the sword arm is 0.58–0.62 rad off on average after a step.
- **The final footwork policies were trained without the saber.** They use `Mjlab-Tracking-Flat-Unitree-G1`, not the saber task. Connecting them to bladework needs retraining whatever we do to the motions.

### 2. Each switch can turn the fencing line (code read + measured, not yet seen in a rollout)

At activation, [`MotionCommand.cpp:37-43`](../third_party/motion_tracking_controller/src/MotionCommand.cpp) rotates the whole new motion so that its first **torso yaw** matches the robot's current one. Our motions start and end with the torso at different angles to the line:

| | Torso yaw, start → end (°) |
|---|---|
| blade moves | 79 → 81 |
| advance_v2 | 57 → 49 |
| retreat_v2 | 31 → 41 |
| lunge_v6 | 82 → 69 |

If A ends exactly on its reference, B's fencing line turns by *A's end yaw − B's start yaw*. After a retreat, that is 38°. With the cut's 1.31 m reach, the tip would land about 0.8 m to the side. Repeats add up: `advance → advance` turns 8° each time, so five advances in a row (four switches) turn 32°.

**Our gates cannot see this.** `align_reference` in [`mtc.py`](../src/fencing/sim2sim/mtc.py) copies the same rotation before scoring. The passing retreat → advance chain should have turned about 16° and would still pass.

**Fix both sides.** The generated transitions turn the torso back between moves, with each move's own line fixed (a data fix, which is our rule). Separately, keep a **fixed bout line** that every move is placed on, because small tracking errors will add up anyway. Upstream code stays unchanged, so this needs our own controller layer and an ADR. Training resets already vary yaw by ±0.2 rad (about 11°), so small corrections stay within what the policy has seen. Large ones do not.

### 2b. IK can generate most transitions from a standstill (measured, prototype)

[`scripts/build_transition.py`](../scripts/build_transition.py) builds A + bridge + B with no shared guard. Arms, waist and pelvis follow quintics that match the velocity at both ends. Feet that must move take lifted steps. A linear-inverted-pendulum plan moves the centre of mass, and leg IK does the rest. B is moved but never turned, so both moves keep the same line.

```bash
PYTHONPATH=src ~/hcf-data/venvs/fencing/bin/python scripts/build_transition.py --table
```

It tries 36 bridges per pair. Inverse dynamics (no saber) then checks whether the zero-moment point (ZMP, the balance point) leaves the feet. The limit is 12.5 cm, which is `advance_v2`'s 95th percentile, applied to each bridge's worst frame. `advance_v2` has a passing policy and peaks at 37 cm. I first guessed 3 cm and changed it when that reference failed it badly. **It is a screen, not a gate**, and the new limit has not been tested by training.

- **41 of 49 pairs pass,** joining A's last frame to B's first. There are six footwork or en garde motions, and parry quinte stands in for the ten standing blade moves. None of the 41 fails `motion check`, but six get warnings.

| Transition | Bridge (s) | Steps |
|---|---|---|
| advance or retreat → parry | 0.70 | 2 |
| parry → advance or retreat | 0.70 | 2 |
| parry → lunge | 0.40 | 1 |
| advance-lunge (with or without cut) → parry | 0.40 | 1 |

- **Balance limits these bridges, not reach.** In advance → parry, joint speed peaks at 0.31 of the motor limit, no joint reaches its position limit and the planted feet stay within 0.2 mm. The ZMP goes 10 cm outside the feet. Skipping the holds (`--exit-s 1.3 --entry-s 0.57`) also gives 0.70 s. There are no self-collisions in either bridge (one-off check).
- **All eight failures start in a retreat or lunge:** retreat → retreat, advance-lunge or advance-lunge-cut; and lunge → en garde, advance, advance-lunge, advance-lunge-cut or parry. Some narrowly miss a limit and some cannot be solved by leg IK. Five of them need the robot to get out of a lunge, so they need a **recovery step**, not only a blend.
- **It cannot switch mid-step yet.** Leaving retreat at 0.93 s, while the body moves at about 0.6 m/s, fails for all 36 bridges. The contact detector calls the front foot planted there, but it is already 2.4 cm up, and the generator freezes it. This is a limit of the generator, not evidence that the robot can't do it. The next version must **continue the step already in progress and move its landing point**.
- **What was checked:** a second ZMP calculation, from momentum, agreed to within 0.3 cm on advance and retreat. They differ more on fast blade moves (up to 17 cm in `cut_head_v5`), so do not use this screen there. Joint torque, self-collision on the other pairs, and contact were not checked. **No policy has tracked a generated bridge.**

IK only makes the reference. At run time the policy still has to balance, so don't play these bridges straight to the motors.

### 3. Reaction alone leaves almost no time (measured + one assumption)

Here our own cuts stand in for the opponent. A human may well be faster. "Slack" is the attack's blade-move time minus the parry's, before any sensing or thinking time.

| Attack (blade move) | Closest parry in the set (blade move) | Slack (s) | Slack after an assumed 0.10 s delay (s) |
|---|---|---|---|
| cut_head_v5 (0.30 s) | quinte (0.30 s) | 0.00 | **−0.10** |
| cut_flank_v5 (0.40 s) | seconde (0.30 s) | 0.10 | 0.00 |
| cut_chest_v4 (0.40 s) | none (no quarte in the Goal 1 set) | – | – |

The 0.10 s is an assumption, about the latency the DeepMind table tennis paper lists as a limit. It must be measured on our hardware. The table also ignores policy lag. A parry may block before its final pose, so the real measure is when the blade first **closes the line**, which we do not have yet.

Footwork gives much more warning. `advance_lunge_cut_v6` starts moving at 0.83 s and lands at 2.57 s: **1.7 s of visible preparation**. So the first tactical skills to learn are:

1. Stay outside the opponent's standing reach.
2. Read their preparation.
3. Attack when they step into reach.

### 4. Full clips are too slow to use as actions (measured)

Every blade move begins with a 0.6 s guard hold and ends with a 2 s hold. Those holds help training and recovery, but they make each clip a 3.7–4.4 s commitment. Parry quinte to the end of a head-cut riposte:

| How the riposte starts | Time from parry to hit |
|---|---|
| Play both full clips (today) | 4.0 s |
| Skip the holds: parry → guard → cut | 1.4 s (1.10 + 0.30) |
| Go straight from the parry into the cut | not built; target ≤ 0.6 s |

We need motions with marked **decision points**, and direct parry-riposte motions.

### 5. Names are not results: measure what each move hits (measured)

Blade targets are poses set relative to the fencer's *own shoulder*, not points on an opponent.

- **`cut_head_v5` is below head height when it lands.** At the key frame, the whole blade is 0.82–1.13 m high. The top of the head of a same-size G1 in our guard is at 1.28 m, and its head sphere starts at 1.16 m. The blade might pass through head height earlier in the swing, which has not been checked.
- **Reach**, from the starting pelvis to the tip at the key frame, along the line:

| Move | Reach (m) |
|---|---|
| cut_flank, cut_chest, cut_head | 1.20, 1.24, 1.31 |
| extension, thrust | 1.36, 1.40 |
| advance_lunge_cut_v6 | 1.87 |

Nothing covers 1.40–1.87 m. An advance or retreat moves about 0.35 m, so one step can cross most of that gap. **The set is missing** a lunge-cut without the advance, an advance-cut, a parry while retreating, direct ripostes, a quarte and any feint.

### 6. The sim cannot score a bout yet

- **Blade contact is off** ([ADR 0002](adr/0002-saber-grip-and-mount.md)), so there are no hits and no parries.
- **Turning it on is not enough.** The reference tip peaks at 13.6 m/s in seconde. At 200 Hz that is 6.8 cm per physics step. Two 2.4 cm blades overlap over only 4.8 cm, so they can pass through each other between steps. Two moving blades are worse. Use a **swept** blade-vs-blade and blade-vs-body check between steps for scoring. Add physical contact later.
- **There is no opponent.** mjlab's motion command loads one clip, and its clock only moves forward or wraps.

## Design

```mermaid
flowchart TB
    OPP["Opponent estimate<br/>(delayed, noisy)"] --> TAC
    ADAPT["Opponent model<br/>updated between touches"] --> TAC
    TAC["Tactician<br/>picks a move and its settings"] --> MASK["Rule check<br/>allowed switch? in reach? safe?"]
    MASK --> SKILL["Skill executor<br/>move clock, fixed bout line, decision points"]
    SKILL --> WBC["Whole-body policy, 50 Hz<br/>29 joint targets"]
    WBC --> SIM["G1 + saber"]
    SIM --> OPP
    SIM --> TAC
```

| Layer | Decides | When | Built from |
|---|---|---|---|
| **3. Opponent model** | How this opponent tends to attack, and which of our moves work on them | between touches | running statistics, then a bandit |
| **2. Tactician** | Next move and its settings | at decision points, checked at 10–25 Hz | rules → solved simple game → learned policy |
| **1. Skill executor** | Move timing, legal switches, placement on the bout line | 50 Hz | new code, no learning |
| **0. Whole-body policy** | Joint targets | 50 Hz | BeyondMimic-style tracking, one multi-move policy |

The rates are provisional. If no move is chosen or a check fails, the executor falls back to **hold guard** or **retreat**. Goals 2–3 use the same interface, so this work does not compete with them.

### What the tactician sends

```text
skill:      advance | retreat | hold | parry(line) | cut(target) | lunge_cut(target) | riposte(...) | ...
target:     point on the opponent, in the bout-line frame   (attacks)
time_to_hit: seconds until contact                          (attacks, parries)
step:       how far to move along the line
```

Version 1 only sends `skill`. The other fields come with Goal 2's goal-conditioned policy. HITTER's planner sends its G1 policy a similar command (racket position and velocity, strike time and base target), and it returned 24 of 26 balls (*paper*).

### Decision points

Each move is split into three parts:

- **Preparation:** can be cancelled or changed.
- **Commit:** cannot be changed. DeepMind found that switching mid-swing made play worse, so they decide once per ball (*paper*).
- **Recovery:** can branch into another move from marked frames, for example parry → riposte.

A decision can only happen at a marked frame with a tested switch. Fencing needs more decision points than table tennis, because distance and intent change during the phrase.

### What the tactician sees

- **Distance:** between the torsos along the bout line, how fast it is closing, and position on the piste.
- **Own state:** current move, its part and its clock.
- **Opponent:** torso, front foot and blade, from the **last 0.5 s or so**. One frame cannot show a feint or preparation.
- **Phrase:** who has priority, and whether a parry just happened.
- **Never** the opponent's chosen move, or sim state a camera could not see. Add delay (start at 50–150 ms), noise and dropouts **from the first experiment**. Otherwise it will learn reactions the real robot cannot make.

### Skill cards

Each move gets a card of **measured rollout results**, not its name or reference. This follows DeepMind's skill descriptors, which the high-level controller used to choose between skills. Each card has:

- reach and time-to-hit, with their spread
- hit rate per target zone, by distance and by what the opponent is doing
- for parries, when each line closes and for how long
- distance moved and any line turn
- which switches work, and how often
- fall rate and recovery time

Real-robot results update the cards later. `skill_graph.py --json` gives the reference-only first version.

### Why not a learned skill space first?

RoboStriker (boxing on the G1) is the closest system: a tracker, a 32-D skill space, then self-play in that space (*paper*). It is the best long-term template, but not the first step for us:

- **Data.** Its two versions report about 14 or 30 minutes of mirrored motion. Our 16 clips total **69 seconds**, including holds, and the standing blade moves share one base clip. Mirroring does not help us, because the sword must stay in the right hand.
- **Checking.** With named moves we can test each switch, block unsafe ones and see why a bout was lost.
- **No lock-in.** A learned skill space can later replace `skill` in the same interface. Revisit it at about 15 minutes of varied, two-sided fencing motion. That number is a judgement, based on RoboStriker.

**Guided diffusion** (named in roadmap Phase 4.2) is still worth testing for aiming and for smooth transitions. It should not be the tactician. BeyondMimic's plans cover 0.64 s, while our advance-lunge-cut needs 1.7 s of preparation and cut. Its paper also reports weaker results on fine-grained goals ([notes](beyondmimic_notes.md)).

## How the tactician learns

Fencing is **simultaneous and adversarial**: a fencer who always does the same thing can be read. So we want a mix of actions that is hard to exploit, not one "best" move. Build it in this order, and only move up when the simpler version stops improving:

1. **Rules.** Hold distance, attack in reach, retreat or parry when threatened. This is the baseline every learned version must beat.
2. **A simple bout game (no physics).** Distance + move clocks + priority, driven by the skill cards. It is small enough to solve on a CPU for near-optimal mixed strategies. It also tells us **which move is worth training next**: add a pretend riposte or cut 0.1 s from a parry and see how the win rate changes.
3. **Learned chooser in full physics.** PPO picks moves, the moves stay frozen, and only legal switches are allowed. Start against a still target, then scripted opponents, then a pool.
4. **Self-play against a pool** of rules, scripted styles and past versions, sampled by how hard they are to beat. Swap sides and share one policy.
5. **Adapt between touches** with a small bandit over the skill cards. Keep the base strategy fixed, and limit how far it can move towards exploiting one opponent.

Evidence for this order (*paper*, all in simulation):

- **Warm-up matters most.** Without its warm-up, RoboStriker's landing rate fell from 0.685 to 0.050. The full system won 98.5% of bouts against that version.
- **Plain self-play is weaker.** The full system won 76% against naive self-play and 69% against standard fictitious self-play.
- **Sparse rewards can split the roles.** In Won et al.'s simulated fencing, one fencer usually became aggressive and the other stayed put and defended. Each match had one win/loss reward, plus closeness and penalty terms. Sharing a policy, swapping sides and testing against a pool are our safeguards.

**Reward:** touch won, lost or double, plus small penalties for falls and leaving the piste. Use shaping only in the warm-up, then fade it out. Otherwise the policy may learn to chase distance or make pointless parries.

**Bout rules.** Start simple and version them, because the rules decide which tactics are worth learning:

| Version | Rule |
|---|---|
| R0 | First valid touch wins. Valid area is above the waist. Two touches within 170 ms count as a double (no score) |
| R1 | Add **priority (right of way)** to decide doubles: attack → parry → riposte, with ambiguous cases thrown out |
| R2 | Add counter-attacks, remises, the piste edge and 5-touch bouts. Check with a saber referee |

The FIE sabre lockout is 170 ms (± 10 ms). Priority is only decided when both hits land inside it. **A parry needs blade contact**, so R1 depends on the swept blade check. Have a fencer or referee label about 100 simulated phrases before training on R1. A scoring bug will become a tactic.

## Experiments

Cheapest first. Each one can change the plan. GPU time uses our clean-run speed (about 0.95 s per iteration, or about 50 minutes for 3,000 iterations).

| # | Question | Test | Cost | What we learn |
|---|---|---|---|---|
| **E1** | Do switches really turn the line? | Read the saved `retreat_v1 → advance_v1` chain on the GPU PC: `/home/nathan/hcf-data/mtc/runs_entry/2026-11-09_19-10-15_advance_v1_pipe_model_2999/bag.npz`. Compare the line before and after the switch. Prediction: about 16° | minutes, no training | About 16° confirms finding 2. Near 0° means the placement model above is wrong: fix it before building the bout-line frame |
| **E2** | Can IK join the moves? | `build_transition.py --table`, then mid-step joins | CPU | **Standing joins done:** 41 of 49 pass the screen. Mid-step joins need step retargeting. If they still fail, use captured transitions |
| **E3** | Can the unchanged recipe learn a phrase? | Train advance → generated bridge → parry quinte as one motion on the saber task (with a sidecar, see H0). Compare with a hard switch between separate saber-task policies for advance and parry. Then add a riposte | about 1 GPU-hour for the phrase, plus any missing baseline policies | If it fails, check the bridge (try a slower one first), then the stitched data, before changing the recipe |
| **E4** | How should one policy learn to switch? | Same moves, three ways: (a) separate policies with hard switches; (b) one policy on stitched phrases; (c) one policy that also switches at random between allowed frames. Test **every** allowed switch, 1,024 episodes each | several GPU runs, plus multi-clip code | Pick the simplest one that passes. If (a) passes, we can delay the combined policy |
| **E5** | Which missing move matters most? | Simple bout game (step 2 above): add ripostes, a lunge-cut or faster sensing one at a time, with uncertainty ranges on every skill card | CPU | A ranked list of motions to make next. If the ranking flips within those ranges, measure better cards first |
| **E6** | What delay can we tolerate? | Scripted attacks with 0–200 ms delay, at several distances | CPU first, then physics | A latency target for Goal 2 perception, and when to parry or retreat |
| **E7** | Does learning beat the rules? | Learned chooser vs the rules, on opponents it never trained against, with 3+ seeds | GPU | If it does not win, improve the moves or cards before trying more self-play |

**Why E4 compares these methods (*paper*).** RPG, for G1 fighting skills, randomises switches while training its experts, then learns how to blend them. Across 16 transitions, success was 0.70–0.95 (20 trials each), against 0.05–0.65 for hard switches between experts trained with a baseline method (ASAP). PHP (G1 parkour) instead stitches clips with motion matching, trains BeyondMimic-style experts and distils them into one policy. Its version without stitched clips nearly always failed in simulation (0–6%, against 95–100%). These are different tasks, so neither result predicts ours.

## Phases

These run alongside the roadmap. H0–H2 help Goals 2–3 as well. H3–H6 are the detailed plan for Goals 3–4. Every gate also keeps the existing [evaluation](evaluation.md) gates.

### H0. Generate and learn transitions (next)
- [x] Prototype the generator for standing joins (2026-12-01).
- [ ] Write the stitched motion's **sidecar**: move the blade key frames and times to their new place, and mark the bridge. Without it, the saber task can't score the parry. The script only writes the CSV.
- [ ] Run E1, then E3. This is the first evidence of whether a policy can learn a generated bridge.
- [ ] **Join while moving:** finish the step in progress but change where it lands, and choose B's place from the robot's speed (its capture point). Start moving the sword arm during the step.
- [ ] Add recovery steps for the five lunge failures and fix the three retreat ones. Use captured footage where IK looks unnatural.
- [ ] Generate several versions of each bridge (exit frame, speed and landing spot), so the policy doesn't memorise one path.
- [ ] Mark preparation, commit, recovery and switch frames in each motion's sidecar.
- [ ] Train E3 before the remaining single-motion GVHMR policies, and train new work on the saber task. `en_garde_v4` and `advance_v2` have passed. Run folders for `retreat_v2` and `extension_v4` exist, but have no scores in the summary yet.

**Gate:** every required transition passes the generator's screen and `motion check`, with a fencer's review of how it looks. The E3 policy passes the existing gates over the whole phrase, and separately in the window around the bridge. Required: advance ↔ retreat, advance or retreat ↔ each parry and cut, and lunge → recovery. At least one advance → parry must join while the body is still moving.

### H1. A reliable move executor
- [ ] E3, then E4. Add a multi-clip motion command in our own code (`third_party/` stays unchanged).
- [ ] Add the fixed bout line and report line error after each switch. Score in the **bout frame**, as well as the current re-aligned one.
- [ ] Build direct parry-ripostes, then a lunge-cut. Let E5 decide the order after that.

**Gate:** at least 95% success on each allowed switch (1,024 episodes, nominal), at least 80% with pushes, and line error ≤ 5° after a 10-move random sequence. Repeat the sequence in CPU MuJoCo, then PhysX. Direct riposte lands ≤ 0.6 s after the parry.

### H2. A bout we can score
- [ ] Two G1s in one scene, with swept blade checks and R0 rules. Log each phrase so that it can be replayed and reviewed.
- [ ] Test the scorer on hand-made cases: hit, miss, block, fast crossing blades and double touch.
- [ ] Build each skill card from rollouts. Check whether `cut_head` really reaches a head, and fix it if not.
- [ ] Measure two-robot speed before planning training time. Our single-robot runs are limited by the CPU.

**Gate:** every scorer test passes at 200 Hz and gives the same result at 1 kHz on recorded trajectories. Each skill card reports confidence intervals.

### H3. First tactics
- [ ] Rule-based fencer, the simple bout game and E5–E6.
- [ ] Scripted opponents: still, approaching, retreating, constant attack, parry-riposte and a feint.
- [ ] Compare the game's predictions with full physics. If they disagree on which move is better, fix the cards before learning.

**Gate:** the rules beat a random legal fencer in at least 70% of decided touches (95% confidence interval above 50%), with no illegal switches or added falls. For at least 80% of move comparisons, the simple game and full physics pick the same winner.

### H4. Learned chooser
- [ ] E7: warm-up against a still target, scripted opponents, then the opponent pool. Delay and noise stay on throughout.
- [ ] Compare against three alternatives: the rules, the simple game's strategy, and no opponent history.

**Gate:** beats the rules on **unseen** opponents, with the 95% interval above 50% for each of three seeds. It must also hold up against a **best response**: a fresh policy trained only to beat it. Set that limit after the first run, because we have no baseline yet.

### H5. Priority, self-play and adapting
- [ ] R1 once the labelled phrases agree, then pool self-play.
- [ ] Adapting between touches, then a comparison with the fixed strategy. Test against opponents who change style mid-bout.
- [ ] If there is enough data, compare a learned skill space at the same training cost.

**Gate:** adapting beats the fixed strategy on unseen opponents, does not do significantly worse on any one style, and passes the H4 best-response test.

### H6. Hardware (people only; after Goals 2–3)
- [ ] First, replay the tactician's decisions offline from real perception logs. No robot moves.
- [ ] Next, tests on the gantry with a fixed sequence and **no opponent**, following [`safety/checklist.md`](../safety/checklist.md).
- [ ] Then a static dummy, then slow, scripted attacks with foam. Each step needs its own review. Free bouts with a person need a separate safety plan covering speed and force limits, a stop that does not rely on the policy, protective gear and a separation rule. A learned policy must not be the safety system.

**Gate:** a written human review at each step. This repo still sends nothing to the robot.

## Metrics

A win rate on its own can hide an exploitable or unrealistic fencer. Report by layer:

| Layer | Metrics |
|---|---|
| Moves | success per switch; line and stance error; time to next decision; falls |
| Blade | touches per attempt by distance and zone; parries per threat; when the line closes; scorer errors |
| Tactics | results against each opponent, not just the average; touches conceded by distance; reaction time; move variety |
| Robustness | loss to a best response; unseen opponents; delay, noise and dropouts; seed spread |
| Real-world readiness | illegal choices; time in the fallback; decision latency; sim-to-sim gap |

Always report the number of touches, confidence intervals and seeds. Count doubles and timeouts separately.

## Main risks

| Risk | Early sign | Response |
|---|---|---|
| Learns sim or rule bugs | odd phrases win; results change at 1 kHz | replay review, scorer tests, rule versions |
| Moves limit the strategy | the simple game and physics favour the same few moves | use E5 to choose the next motions |
| Self-play goes in circles | wins against the latest version, loses to old ones | opponent pool, best-response tests |
| Real delay is too high | results collapse in E6 | play at longer distance, attack preparation, improve sensing |
| Fencing style gets lost | stance or blade drift; fencers reject the phrases | frozen moves first, blind review by fencers |
| Two-robot sim is too slow | poor speed in H2 | simple game, frozen moves and fewer envs; measure before scaling |

## Related work

Papers were fetched on 2026-11-28. **Text** = I read the relevant sections. **Extract** = read through a fetch tool, and some details came from its summary, so check the paper before relying on a number. **Search** = search results only. None of these shows tactical sabre play by a real humanoid. That is only what these searches found, not proof that nobody has done it.

| Work | Why it matters here | Read |
|---|---|---|
| [Won et al. 2021](https://ai.meta.com/research/publications/control-strategies-for-physically-simulated-characters-performing-two-player-competitive-sports/) | Simulated humanoid **fencing** (foil-like): learn moves alone, then compete. Keeps the motion decoder fixed for the first 300–500 iterations, then alternates to keep its style. Fencing took 2–3 days on 12 CPU machines, plus 1 day of pretraining | Text (method, fencing, limitations) |
| RoboStriker ([Jan 2026](https://arxiv.org/abs/2601.22517), [Aug 2026](https://arxiv.org/abs/2608.16195)) | Closest system: G1 boxing with a skill space and self-play. The August version reports two real G1s tracked by motion capture; its win rates are sim only. The versions disagree on data size | Extract |
| [RPG 2026](https://arxiv.org/abs/2604.21355) | Trains transitions between four G1 fighting skills, including a sword swing. Moves are chosen by joystick | Extract |
| [PHP 2026](https://arxiv.org/abs/2602.15827) | Stitches skills with motion matching, then distils them; BeyondMimic-style tracking on the G1 | Extract |
| [DeepMind table tennis 2024](https://arxiv.org/abs/2408.03906) | Skill cards + chooser + adaptation, played against people (won 13 of 29 matches). Robot arm, not a humanoid | Extract |
| [HITTER 2025](https://arxiv.org/abs/2508.21043) | Planner → whole-body policy interface on a G1. Uses motion capture | Extract |
| [BeyondMimic](https://arxiv.org/abs/2508.08241) | Our tracking recipe. Its diffusion stage is a candidate for aiming | [Our notes](beyondmimic_notes.md) |
| [OmniInteract 2026](https://arxiv.org/abs/2610.26043) | Two-G1 interactions, including a fencing clip. It tracks a fixed sequence and does not choose tactics. It is unclear whether fencing ran on hardware | Extract |
| [Yang et al. 2021](https://arxiv.org/abs/2202.07068) | A PR2 robot played a fencing game against people, trained with multi-agent RL. Useful for the human study | Search |
| [Unitree sparring demo 2026](https://interestingengineering.com/ai-robotics/humanoid-robot-learns-to-fight-autonomously) | Reported autonomous G1 sparring that predicts what happens next. I found no technical report, so do not design around it | Search |
| [FIE sabre timing (British Fencing)](https://www.britishfencing.com/update-new-fie-rules-for-sabre/), [priority (overview)](https://en.wikipedia.org/wiki/Priority_(fencing)) | 170 ms lockout, priority, and parries needing blade contact. Check the current FIE rulebook before R1 | Search |

## Decisions needed

1. **Shared guard:** decided 2026-12-01, **no**. Moves keep their own poses, and transitions are generated and learned.
2. **First rules:** R0, then R1? *Recommended.* Going straight to priority would mix scoring bugs with tactics.
3. **Named moves first, learned skill space later?** *Recommended*, for the data reason above.
4. **Who are the fencing reviewers** for the transitions, the missing moves and the R1 labels?
5. **The bout-line frame** needs a controller layer of our own. Should it be a separate package or a fork? Decide after E1.

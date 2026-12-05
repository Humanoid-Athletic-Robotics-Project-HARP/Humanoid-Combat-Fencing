#!/usr/bin/env bash
# Zero-shot saber check: the no-saber tracking policies, unchanged, on the robot with the saber.
#
#   scripts/saber_zero_shot.sh [--mtc] [run dir name ...]     (default: the 17 final *_nosaber runs)
#
# Per policy, into $HCF_DATA/eval/saber_zero_shot/<motion>/:
#   metrics.json        mjlab, 1024 envs, all passes (`train eval --task Fencing-Tracking-Flat-G1-Saber`;
#                       the eval keeps the wrist action scale the policy trained with)
#   policy.onnx, export.json, scene/   the policy's own ONNX on the saber task's exported scene; export.json's
#                       task is set to the saber task so every scorer picks the saber plant, with the original
#                       kept as zero_shot_of / zero_shot_trained_task
#   sim2sim.json        CPU MuJoCo, sim2sim_physx.json  CPU PhysX
#   mtc.json            with --mtc: the C++ controller on the saber plant (one at a time, quiet machine)
# Finished files are kept, so the script resumes. Results table: docs/saber.md, "Zero-shot".
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HCF_DATA="${HCF_DATA:-$HOME/hcf-data}"
OUT="$HCF_DATA/eval/saber_zero_shot"
SABER_TASK="Fencing-Tracking-Flat-G1-Saber"
# Any export of the saber task: its scene is the plain scene plus the saber body (checked below).
SABER_SCENE="${SABER_SCENE:-$HCF_DATA/eval/2026-11-12_19-05-42_extension_v4_pipe/model_2999/scene}"
CHECKPOINT=2999
MTC=0
RUNS=()
for arg in "$@"; do
  if [ "$arg" = "--mtc" ]; then MTC=1; else RUNS+=("$arg"); fi
done
if [ ${#RUNS[@]} -eq 0 ]; then
  RUNS=(2026-11-13_03-21-27_en_garde_v7_nosaber 2026-11-13_03-21-51_advance_v5_nosaber
        2026-11-13_05-59-24_retreat_v5_nosaber 2026-11-13_05-59-56_extension_v8_nosaber
        2026-11-13_08-06-50_lunge_v9_nosaber 2026-11-13_08-08-07_parry_prime_v7_nosaber
        2026-11-13_10-02-47_parry_seconde_v7_nosaber 2026-11-14_01-40-20_parry_tierce_high_v8_nosaber
        2026-11-13_11-46-57_parry_quinte_v7_nosaber 2026-11-13_11-48-25_parry_sixte_v7_nosaber
        2026-11-13_13-27-26_cut_head_v8_nosaber 2026-11-13_13-28-49_cut_flank_v8_nosaber
        2026-11-13_15-08-55_cut_chest_v7_nosaber 2026-11-13_15-10-22_thrust_v8_nosaber
        2026-11-13_16-56-54_advance_lunge_v8_nosaber 2026-11-13_16-57-53_advance_lunge_cut_v9_nosaber
        2026-11-13_18-43-50_stand_to_en_garde_v5_nosaber)
fi
[ -f "$SABER_SCENE/scene.xml" ] || { echo "[zero-shot] no saber scene at $SABER_SCENE (set SABER_SCENE)" >&2; exit 2; }

verdict() { python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$1" 2>/dev/null; }

for run in "${RUNS[@]}"; do
  motion="$(echo "$run" | sed -E 's/^[0-9-]+_[0-9-]+_//; s/_nosaber$//')"
  src="$HCF_DATA/eval/$run/model_$CHECKPOINT"
  dir="$OUT/$motion"
  mkdir -p "$dir"
  if [ ! -f "$src/policy.onnx" ] || [ ! -f "$src/export.json" ]; then
    echo "[zero-shot] $motion: no export at $src (fencing train export $run --checkpoint $CHECKPOINT)" >&2
    continue
  fi
  if [ -z "$(verdict "$dir/metrics.json")" ]; then
    "$REPO/scripts/hcf" train eval "$run" --checkpoint "$CHECKPOINT" --task "$SABER_TASK" --num-envs 1024 \
      --out "$dir/metrics.json" > "$dir/metrics.log" 2>&1 || echo "[zero-shot] $motion: mjlab eval failed ($dir/metrics.log)" >&2
  fi
  if [ ! -f "$dir/export.json" ]; then
    cp "$src/policy.onnx" "$dir/policy.onnx"
    rm -rf "$dir/scene" && cp -r "$SABER_SCENE" "$dir/scene"
    python3 - "$src" "$dir" "$SABER_TASK" <<'EOF' || { echo "[zero-shot] $motion: scene check failed" >&2; rm -f "$dir/export.json"; continue; }
import json, re, sys
from pathlib import Path
src, out, task = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
saber_body = re.compile(r'<body name="robot/saber".*?</body>', re.DOTALL)
plain = (src / "scene" / "scene.xml").read_text()
saber, removed = saber_body.subn("", (out / "scene" / "scene.xml").read_text())
# The saber scene must be the policy's own scene plus the saber body and nothing else.
if removed != 1 or "".join(saber.split()) != "".join(plain.split()):
    sys.exit(f"{out / 'scene'} is not {src / 'scene'} plus one saber body")
info = json.loads((src / "export.json").read_text())
info.update(zero_shot_of=str(src), zero_shot_trained_task=info["task"], task=task,
            onnx=str(out / "policy.onnx"), scene_xml=str(out / "scene" / "scene.xml"))
(out / "export.json").write_text(json.dumps(info, indent=2) + "\n")
EOF
  fi
  [ -n "$(verdict "$dir/sim2sim.json")" ] || "$REPO/scripts/hcf" sim2sim "$dir" --video > "$dir/sim2sim.log" 2>&1
  [ -n "$(verdict "$dir/sim2sim_physx.json")" ] || (cd "$REPO" && OVPHYSX_DISABLE_GPU=1 PYTHONPATH=src \
      "$HCF_DATA/venvs/physx/bin/python" -m fencing.cli sim2sim "$dir" --engine physx > "$dir/sim2sim_physx.log" 2>&1)
  if [ "$MTC" = 1 ] && { [ -z "$(verdict "$dir/mtc.json")" ] || [ "$(verdict "$dir/mtc.json")" = INVALID ]; }; then
    bash "$REPO/scripts/mtc_sim2sim.sh" "$dir" > "$dir/mtc.log" 2>&1
  fi
  echo "[zero-shot] $motion: mjlab $(verdict "$dir/metrics.json") | mujoco $(verdict "$dir/sim2sim.json") |" \
       "physx $(verdict "$dir/sim2sim_physx.json") | mtc $(verdict "$dir/mtc.json")"
done

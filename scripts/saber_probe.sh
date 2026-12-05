#!/usr/bin/env bash
# Out-of-range probe: the saber policies under heavier sabers and harder pushes than they trained on.
#
#   scripts/saber_probe.sh [run dir name ...]     (default: the 17 final saber runs of 2026-12-02)
#
# Per policy, into $HCF_DATA/eval/saber_probe/<motion>/, one mjlab eval (512 envs) per condition:
#   mass_0.35kg.json  mass_0.50kg.json  mass_0.75kg.json  mass_1.00kg.json
#                     saber_mass pass, every env's saber fixed at that mass (`--saber-mass-kg`), mass and
#                     inertia scaled together like the training DR (0.12-0.35 kg, nominal 0.20); 0.35 is
#                     the edge of the trained range, as a reference. The eval reads the mass back from the
#                     sim and refuses to run if it is not the one asked for.
#   push_1.5x.json  push_2x.json
#                     push pass with every axis of the training push velocity range times 1.5 / 2
#                     (`--push-scale`; training: 0.5 m/s x/y, 0.2 m/s z, 0.52/0.52/0.78 rad/s, every 1-3 s)
# The policies' own metrics.json are not touched (--out). One eval at a time, niced, since training may be
# running on the same GPU. Finished files are kept, so the script resumes. Table: docs/saber.md,
# "Outside the trained range".
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HCF_DATA="${HCF_DATA:-$HOME/hcf-data}"
OUT="$HCF_DATA/eval/saber_probe"
CHECKPOINT=1499
NUM_ENVS=512
RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then
  # advance_lunge_cut: the _saberft2 rerun, not the first _saberft (docs/saber.md).
  RUNS=(2026-12-02_04-39-20_en_garde_v7_saberft 2026-12-02_04-39-20_advance_v5_saberft
        2026-12-02_05-35-53_retreat_v5_saberft 2026-12-02_05-35-55_extension_v8_saberft
        2026-12-02_06-33-26_lunge_v9_saberft 2026-12-02_06-33-43_parry_prime_v7_saberft
        2026-12-02_07-28-57_parry_seconde_v7_saberft 2026-12-02_07-29-06_parry_tierce_high_v8_saberft
        2026-12-02_08-25-09_parry_quinte_v7_saberft 2026-12-02_08-25-14_parry_sixte_v7_saberft
        2026-12-02_09-16-19_cut_head_v8_saberft 2026-12-02_09-16-32_cut_flank_v8_saberft
        2026-12-02_10-06-54_cut_chest_v7_saberft 2026-12-02_10-07-19_thrust_v8_saberft
        2026-12-02_10-59-54_advance_lunge_v8_saberft 2026-12-02_12-38-15_advance_lunge_cut_v9_saberft2
        2026-12-02_11-49-06_stand_to_en_garde_v5_saberft)
fi
# condition name -> eval options
CONDITIONS=(
  "mass_0.35kg|--passes saber_mass --saber-mass-kg 0.35"
  "mass_0.50kg|--passes saber_mass --saber-mass-kg 0.50"
  "mass_0.75kg|--passes saber_mass --saber-mass-kg 0.75"
  "mass_1.00kg|--passes saber_mass --saber-mass-kg 1.00"
  "push_1.5x|--passes push --push-scale 1.5"
  "push_2x|--passes push --push-scale 2"
)

# A finished probe has its pass scored (not skipped) and records the probe it was asked for.
finished() {
  python3 - "$1" <<'EOF' 2>/dev/null
import json, sys
report = json.load(open(sys.argv[1]))
passes = report.get("robustness") or {}
done = any(isinstance(r, dict) and "success_rate" in r for r in passes.values())
probed = "saber_mass_kg" in report or "push_scale" in report
sys.exit(0 if done and probed else 1)
EOF
}

failed=0
for run in "${RUNS[@]}"; do
  motion="$(echo "$run" | sed -E 's/^[0-9-]+_[0-9-]+_//; s/_saberft[0-9]*$//')"
  dir="$OUT/$motion"
  mkdir -p "$dir"
  for entry in "${CONDITIONS[@]}"; do
    condition="${entry%%|*}"
    read -r -a options <<< "${entry#*|}"
    out="$dir/$condition.json"
    if finished "$out"; then
      continue
    fi
    echo "[probe] $motion $condition" >&2
    if ! nice -n 10 "$REPO/scripts/hcf" train eval "$run" --checkpoint "$CHECKPOINT" --num-envs "$NUM_ENVS" \
        "${options[@]}" --out "$out" > "$dir/$condition.log" 2>&1 || ! finished "$out"; then
      echo "[probe] $motion $condition: eval failed ($dir/$condition.log)" >&2
      failed=$((failed + 1))
    fi
  done
done
echo "[probe] done, $failed failed evals -> $OUT" >&2
[ "$failed" -eq 0 ]

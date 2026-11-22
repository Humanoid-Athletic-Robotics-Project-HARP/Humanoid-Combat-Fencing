#!/usr/bin/env bash
# Standby -> stand_to_en_garde -> bladework chains for the no-saber policy set, in
# motion_tracking_controller's C++ controller (docs/mtc.md, "Entry from standby").
#
#   scripts/mtc/chain_nosaber.sh [entry motion] [motion ...]
#
# Runs one MTC job at a time (MTC results are invalid under CPU load: start this only when no
# training or other MTC run is going). The entry is the newest `<entry>_nosaber` eval; each target
# is the newest `<motion>_nosaber` eval. First the entry alone from standby (mtc_standby.json in the
# entry's eval dir), then every target chained through it; each chained report is also kept as
# mtc_entry_<entry>_nosaber.json next to the plain mtc_entry.json.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL="${HCF_DATA:-$HOME/hcf-data}/eval"
ENTRY_MOTION="${1:-stand_to_en_garde_v5}"
shift || true
if [ "$#" -gt 0 ]; then
  MOTIONS=("$@")
else
  MOTIONS=(extension_v8 parry_prime_v7 parry_seconde_v7 parry_tierce_high_v8 parry_quinte_v7 parry_sixte_v7
           cut_head_v8 cut_flank_v8 cut_chest_v7 thrust_v8)
fi

newest_eval() {  # newest evaluated checkpoint dir of <motion>_nosaber, or nothing
  local run
  run=$(ls -d "$EVAL"/*_"$1"_nosaber 2>/dev/null | sort | tail -n 1)
  [ -n "$run" ] || return 0
  ls -d "$run"/model_* 2>/dev/null | sort -V | tail -n 1
}

ENTRY_DIR=$(newest_eval "$ENTRY_MOTION")
if [ -z "$ENTRY_DIR" ] || [ ! -f "$ENTRY_DIR/policy.onnx" ]; then
  echo "[chain] no evaluated ${ENTRY_MOTION}_nosaber policy under $EVAL" >&2
  exit 1
fi
echo "[chain] entry: $ENTRY_DIR"

echo "[chain] standby -> ${ENTRY_MOTION}"
"$REPO/scripts/mtc_sim2sim.sh" "$ENTRY_DIR" --standby

TAG="${ENTRY_MOTION}_nosaber"
for motion in "${MOTIONS[@]}"; do
  target=$(newest_eval "$motion")
  if [ -z "$target" ]; then
    echo "[chain] skip $motion: no evaluated ${motion}_nosaber policy" >&2
    continue
  fi
  echo "[chain] standby -> ${ENTRY_MOTION} -> $motion ($target)"
  if "$REPO/scripts/mtc_sim2sim.sh" "$target" --standby --entry "$ENTRY_DIR"; then
    [ -f "$target/mtc_entry.json" ] && cp "$target/mtc_entry.json" "$target/mtc_entry_${TAG}.json"
  else
    echo "[chain] $motion: mtc_sim2sim.sh exited $?" >&2
  fi
done
echo "[chain] done"

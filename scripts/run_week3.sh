#!/usr/bin/env bash
# Week 3 runner for macOS/Linux; mirrors scripts/run_week3.ps1.
# Usage: scripts/run_week3.sh [--checks-only] [--device mps|cuda|cpu] [--baseline CHECKPOINT]
#                             [--resume-pilots SUITE_DIR] [--output-dir DIR]
# Validation data only; no official-test evaluation. After inspecting both attack-sanity previews:
#   .venv/bin/python -m eiaoar.week3_report RUN_DIRECTORY --previews-reviewed
# Exit 0 complete; 1 failed; 2 partial or review pending.
set -uo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
python="$repo/.venv/bin/python"
[[ -x "$python" ]] || { echo "Project .venv is missing; install the pinned environment first." >&2; exit 1; }
# macOS may flag the editable-install .pth file hidden (e.g. iCloud-synced folders); Python then skips it.
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
checks_only=0; device=""; baseline=""; resume_pilots=""; output=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --checks-only) checks_only=1; shift ;;
    --device) device="$2"; shift 2 ;;
    --baseline) baseline="$2"; shift 2 ;;
    --resume-pilots) resume_pilots="$2"; shift 2 ;;
    --output-dir) output="$2"; shift 2 ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$device" ]]; then
  device=$("$python" -c "import torch; print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')")
fi
config_dir="$repo/configs/week3"; clean="$config_dir/clean.yaml"
for m in clean fgsm rfgsm pgd7; do "$python" -m eiaoar validate-config --config "$config_dir/$m.yaml" >/dev/null || exit 2; done
if [[ -z "$baseline" ]]; then
  baseline=$(ls -t "$repo"/runs/*/clean_baseline/checkpoint_best.pt 2>/dev/null | head -1)
fi
[[ -n "$output" ]] || output="$repo/runs/week3-$(date -u +%Y%m%dT%H%M%SZ)-$(uuidgen | tr -d - | cut -c1-8 | tr A-Z a-z)"
[[ -e "$output" ]] && { echo "Use a new output directory: $output" >&2; exit 2; }
mkdir -p "$output"; output="$(cd "$output" && pwd)"
stages="$output/stages.jsonl"; failed=0
record() { printf '{"name":"%s","status":"%s","exit_code":%s,"seconds":%s%s}\n' "$1" "$2" "$3" "$4" "${5:-}" >> "$stages"; }
stage() {
  local name="$1"; shift
  echo "Running $name"
  local start=$SECONDS
  "$python" "$@"; local code=$?
  if [[ $code -eq 0 ]]; then record "$name" passed 0 $((SECONDS-start)); else record "$name" failed $code $((SECONDS-start)); failed=1; fi
  return $code
}
skip() { record "$1" incomplete null 0 ",\"reason\":\"$2\""; }
run() { local name="$1" command="$2"; shift 2; stage "$name" -m eiaoar "$command" --output-dir "$output/$name" "$@"; }
cd "$repo"
accel_tests() {
  if [[ "$device" == cuda ]]; then stage accelerator_tests -m pytest -q tests -m cuda --junitxml="$output/accelerator_tests.xml"
  elif [[ "$device" == mps ]]; then stage accelerator_tests -m pytest -q tests -k mps --junitxml="$output/accelerator_tests.xml"
  else skip accelerator_tests "CPU-only run"; fi
}
{
  run config validate-config --config "$clean"
  stage dependencies -m pip check
  run environment environment --config "$clean"
  stage unit_tests -m pytest -q tests -m "not integration and not cuda" --junitxml="$output/unit_tests.xml"
  run prepare_data prepare-data --config "$clean"
  run prepare_monitor prepare-monitor --config "$clean"
  stage integration_tests -m pytest -q tests -m "integration and not cuda" --experiment-config "$repo/configs/week2.yaml" --junitxml="$output/integration_tests.xml"
  accel_tests
  if [[ -n "$baseline" ]]; then
    run evaluate_baseline_r1 evaluate-pgd --config "$clean" --checkpoint "$baseline" --device "$device" --subset monitor --restarts 1 --repeat-check
    run evaluate_baseline_r3 evaluate-pgd --config "$clean" --checkpoint "$baseline" --device "$device" --subset monitor --restarts 3
    run sanity_baseline attack-sanity --config "$clean" --checkpoint "$baseline" --device "$device"
  else
    for n in evaluate_baseline_r1 evaluate_baseline_r3 sanity_baseline; do skip "$n" "No Week 2 baseline checkpoint found"; done
  fi
  run resume_check_cpu resume-check --config "$clean" --device cpu
  if [[ "$device" != cpu ]]; then run resume_check_accelerator resume-check --config "$clean" --device "$device"
  else skip resume_check_accelerator "CPU-only run"; fi
  if [[ $checks_only -eq 0 && "$device" != cpu ]]; then
    run profile profile-methods --config-dir "$config_dir" --device "$device"
    if [[ -n "$resume_pilots" ]]; then
      stage pilots -m eiaoar pilot-lrs --config-dir "$config_dir" --device "$device" --pilot-epochs 5 --resume-suite --output-dir "$resume_pilots"
      mkdir -p "$output/pilots"; cp "$resume_pilots/pilot_lrs.json" "$output/pilots/"; pilot_root="$resume_pilots"
    else
      run pilots pilot-lrs --config-dir "$config_dir" --device "$device" --pilot-epochs 5; pilot_root="$output/pilots"
    fi
    if [[ -f "$pilot_root/pilot_lrs.json" ]]; then
      lr=$("$python" -c "import json,sys; print('%g' % json.load(open(sys.argv[1]))['selections']['pgd7']['learning_rate'])" "$pilot_root/pilot_lrs.json")
      pilot_checkpoint="$pilot_root/candidates/pgd7_lr$lr/checkpoint_last.pt"
      run sanity_pilot attack-sanity --config "$clean" --checkpoint "$pilot_checkpoint" --device "$device"
      run evaluate_pilot_r3 evaluate-pgd --config "$clean" --checkpoint "$pilot_checkpoint" --device "$device" --subset validation --restarts 3
    else
      skip sanity_pilot "Pilot suite did not produce a selection"
    fi
  else
    for n in profile pilots sanity_pilot; do skip "$n" "checks-only or CPU-only: partial run"; done
  fi
} || true
"$python" -c "import json,sys; rows=[json.loads(l) for l in open(sys.argv[1])]; json.dump(rows, open(sys.argv[2],'w'), indent=2)" "$stages" "$output/stages.json"
"$python" -m eiaoar.week3_report "$output"; code=$?
echo "Week 3 evidence: $output"
[[ $failed -eq 1 ]] && exit 1
exit $code

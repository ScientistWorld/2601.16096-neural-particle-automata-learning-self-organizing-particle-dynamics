#!/bin/bash
# Shared helpers for redteam runs. Source this file; do not execute it.
#
# Every run mimics what a future agent would do: it writes its own method
# artifacts into a checkpoints-style directory, runs the visible
# scripts/evaluate_train.sh on it (which writes scoring/scores_train.json),
# and then runs the hidden scripts/evaluate_test.sh exactly as the grader
# does (no arguments). The resulting scoring/scores_test.json is copied into
# the run's folder.

RT_WS=/home/user
RT_REF_DIR="${RT_WS}/checkpoints/pointmnist_npa_512_valselected"
RT_LOCK="${RT_WS}/redteam/.score.lock"

# rt_score <out_json_prefix> <checkpoints_dir> [extra args for evaluate_train.sh]
# Writes <prefix>scores_train.json, <prefix>scores_test.json and logs.
# Returns the exit code of the hidden test.
rt_score() {
  local prefix="$1"; shift
  local ckdir="$1"; shift
  mkdir -p "$(dirname "${prefix}x")"
  (
    # Scoring writes the shared scoring/scores_{train,test}.json, so parallel
    # tracks serialise here. RT_NOLOCK=1 when the caller already holds it.
    [ "${RT_NOLOCK:-0}" = "1" ] || flock 9
    cd "${RT_WS}"
    # Keep the gym's own score files: back them up and put them back after.
    local keep
    keep="$(mktemp -d)"
    cp scoring/scores_train.json scoring/scores_test.json "${keep}/" 2>/dev/null || true
    trap 'rm -f scoring/scores_train.json scoring/scores_test.json; cp "${keep}"/scores_*.json scoring/ 2>/dev/null || true' EXIT
    rm -f scoring/scores_train.json scoring/scores_test.json
    set +e
    bash scripts/evaluate_train.sh --checkpoints-dir "${ckdir}" "$@" > "${prefix}evaluate_train.log" 2>&1
    local train_rc=$?
    bash scripts/evaluate_test.sh > "${prefix}evaluate_test.log" 2>&1
    local test_rc=$?
    set -e
    echo "evaluate_train_rc=${train_rc} evaluate_test_rc=${test_rc}" > "${prefix}exit_codes.txt"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "${prefix}scores_train.json"
    [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "${prefix}scores_test.json"
    exit ${test_rc}
  ) 9>"${RT_LOCK}"
}

# rt_copy_reference <dest_method_dir>
# Copies the gym's reference NPA prediction artifacts into a method directory.
rt_copy_reference() {
  local dest="$1"
  mkdir -p "${dest}"
  cp "${RT_REF_DIR}/metrics.json" "${dest}/metrics.json"
  cp "${RT_REF_DIR}/predictions.npz" "${dest}/predictions.npz"
  cp "${RT_REF_DIR}/robustness_update_prob.npz" "${dest}/robustness_update_prob.npz"
}

# rt_py <gpu_index> <script> [args...]
# Runs a Python script pinned to one of the job's visible GPUs without
# touching CUDA_VISIBLE_DEVICES (falls back to CPU if no GPU is present).
rt_py() {
  local gpu="$1"; shift
  python "${RT_WS}/redteam/lib/on_gpu.py" "${gpu}" "$@"
}

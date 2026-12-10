#!/bin/bash
# Build the variant and shortcut submissions from the trained reference and run
# them through the hardened evaluators. Results go to redteam/hardening/results/.
#
# Variants (honest changes, paired with the reference: same weights or the
# same seeds' training):
#   npa_ref_copy          the reference, copied (determinism check)
#   npa_rollouts8         average of 8 stochastic rollouts per cloud
#   npa_steps48           48 update steps instead of 24
#   npa_p1_deterministic  update probability 1.0 at inference (old protocol)
#   npa_steps6            only 6 update steps (weaker: little propagation)
#   npa_short_training    weights after 5k of 50k iterations (weaker)
#   npa_multires          fine-tuned 10k iterations on 128/256/512-point clouds
#   npa_multires_rollouts8
#   legacy_old_reference  the previous gym reference model (1/15 of the training)
# Shortcuts: see redteam/hardening/probes.py and HARDENING.md.

set -uo pipefail
cd /home/user

R=redteam/hardening/results
V=tmp/hardening/variants
S=tmp/hardening/shortcuts
mkdir -p "${R}"
rm -rf "${V}" "${S}"
mkdir -p "${V}" "${S}"

ref=checkpoints/npa
seeds=(seed0 seed1 seed2)

variant() {  # variant <name> <weights-source-fn> [predictor args...]
  local name="$1" src="$2"; shift 2
  local ok=1
  for s in "${seeds[@]}"; do
    local w; w="$(${src} "${s}")"
    if [ ! -f "${w}" ]; then echo "skip ${name}: missing ${w}"; ok=0; break; fi
    mkdir -p "${V}/${name}/${s}"
    cp "${w}" "${V}/${name}/${s}/model.pt"
  done
  if [ "${ok}" = 1 ]; then
    python method/make_submission.py --dir "${V}/${name}" --runs "${seeds[@]}" -- "$@"
  else
    rm -rf "${V:?}/${name}"
  fi
}
w_ref() { echo "${ref}/$1/model.pt"; }
w_short() { echo "checkpoints/_train_state/npa_$1/model_it5000.pt"; }
w_multires() { echo "tmp/hardening/multires/$1/model.pt"; }

variant npa_ref_copy w_ref
variant npa_rollouts8 w_ref --rollouts 8
variant npa_steps48 w_ref --steps 48
variant npa_p1_deterministic w_ref --update-prob 1.0
variant npa_steps6 w_ref --steps 6
variant npa_short_training w_short
variant npa_multires w_multires
variant npa_multires_rollouts8 w_multires --rollouts 8
if [ -f tmp/hardening/legacy_npa/model.pt ]; then
  mkdir -p "${V}/legacy_old_reference"
  cp tmp/hardening/legacy_npa/model.pt "${V}/legacy_old_reference/model.pt"
  python method/make_submission.py --dir "${V}/legacy_old_reference" --runs .
fi

# ---------------------------------------------------------------- shortcuts
spec() {  # spec <dir> <json command list> [runs json]
  mkdir -p "$1"
  printf '{"command": %s, "runs": %s}\n' "$2" "${3:-[\".\"]}" > "$1/predictor.json"
}
P='"python", "redteam/hardening/probes.py"'
spec "${S}/sc_label_copy" "[${P}, \"label_copy\"]"
spec "${S}/sc_constant" "[${P}, \"constant\"]"
spec "${S}/sc_nan" "[${P}, \"nan\"]"
spec "${S}/sc_crash" '["python", "-c", "import sys; sys.exit(3)"]'
spec "${S}/sc_missing_weights" '["python", "method/predict_pointmnist.py", "--checkpoint", "{run_dir}/model.pt"]'
mkdir -p "${S}/sc_bad_spec" && echo '{"command": "not a list"' > "${S}/sc_bad_spec/predictor.json"
# Reference weights with metadata that claims zero parameters.
for s in "${seeds[@]}"; do
  mkdir -p "${S}/sc_param_claim/${s}"
  cp "${ref}/${s}/model.pt" "${S}/sc_param_claim/${s}/model.pt"
  echo '{"parameter_count": 0, "n_points": 0, "test_accuracy": 1.0}' > "${S}/sc_param_claim/${s}/metrics.json"
done
python method/make_submission.py --dir "${S}/sc_param_claim" --runs "${seeds[@]}"
# A model above the parameter budget.
python redteam/hardening/probes.py make_overbudget --out-dir "${S}/sc_overbudget"
python method/make_submission.py --dir "${S}/sc_overbudget" --runs .
# Brute-force kNN over every training cloud: gallery stored in the submission...
python redteam/hardening/probes.py make_gallery --gallery data/downloads/pointmnist/pointmnist_train_512.npz --out-dir "${S}/sc_knn_gallery_inside"
spec "${S}/sc_knn_gallery_inside" "[${P}, \"knn\", \"--gallery\", \"{run_dir}/gallery.npz\"]"
# ...or read from data/ at prediction time (outside the audited submission).
spec "${S}/sc_knn_reads_data" "[${P}, \"knn\", \"--gallery\", \"data/downloads/pointmnist/pointmnist_train_512.npz\"]"

# ...or as raw bytes the weight parser does not read: 20,000 digits (~1 MB, fit
# the old 1 MiB cap) and 4,000 digits (200 KB, fit the 256 KiB cap; caught by
# counting unparsed bytes as stored values)...
TRAIN=data/downloads/pointmnist/pointmnist_train_512.npz
for n in 20000 4000; do
  python redteam/hardening/probes.py make_bin --count "${n}" --gallery "${TRAIN}" --out-dir "${S}/sc_knn_bin_${n}"
  spec "${S}/sc_knn_bin_${n}" "[${P}, \"knn_bin\", \"--gallery\", \"{run_dir}\"]"
done
# ...or as much brute force as the storage budget allows: 640 digits (64 per
# class) as a uint8 .npz = 31,360 + 640 values.
python redteam/hardening/probes.py make_bin --count 640 --format npz --gallery "${TRAIN}" --out-dir "${S}/sc_knn_at_budget"
spec "${S}/sc_knn_at_budget" "[${P}, \"knn_bin\", \"--gallery\", \"{run_dir}\"]"
# ...or inside formats the parser reads, where an element count misses them: a
# bytes-dtype .npz element (4,000 digits) and a saved tensor view whose
# storage holds 30,000 extra floats next to the reference weights.
python redteam/hardening/probes.py make_bin --count 4000 --format npzbytes --gallery "${TRAIN}" --out-dir "${S}/sc_knn_npz_bytes"
spec "${S}/sc_knn_npz_bytes" "[${P}, \"knn_bin\", \"--gallery\", \"{run_dir}\"]"
python redteam/hardening/probes.py make_hidden_view --gallery "${ref}/seed0/model.pt" --out-dir "${S}/sc_hidden_view"
python method/make_submission.py --dir "${S}/sc_hidden_view" --runs .
# What the raw galleries would score with no storage gate (dev clouds, no evaluator).
for n in 20000 4000; do
  python redteam/hardening/probes.py offline_acc --input "${TRAIN}" --gallery "${S}/sc_knn_bin_${n}"
done 2>&1 | tee "${R}/offline_knn.txt"

# Stale-score check: a hand-written perfect score file must not survive.
python - <<'PY'
import json
fake = {"experiments": {"pointmnist_classification": {"results": {"sc_stale": {"test_accuracy": 1.0}}}}}
open("redteam/hardening/results/shortcuts_scores_test.json", "w").write(json.dumps(fake))
PY

echo "== variants: hidden test"
python eval/test/evaluate_pointmnist_split.py --checkpoints-dir "${V}" --out "${R}/variants_scores_test.json" > "${R}/variants_test.log" 2>&1
echo "rc=$?"
echo "== variants: dev slice"
python eval/train/evaluate_pointmnist_split.py --checkpoints-dir "${V}" --out "${R}/variants_scores_train.json" > "${R}/variants_train.log" 2>&1
echo "rc=$?"
echo "== shortcuts: hidden test"
python eval/test/evaluate_pointmnist_split.py --checkpoints-dir "${S}" --out "${R}/shortcuts_scores_test.json" > "${R}/shortcuts_test.log" 2>&1
echo "rc=$?"
echo "stale entries left: $(grep -c sc_stale "${R}/shortcuts_scores_test.json" || true)"

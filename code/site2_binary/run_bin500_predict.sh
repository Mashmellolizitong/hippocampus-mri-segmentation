#!/usr/bin/env bash
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/boundary_binary_500/nnunet_results
export nnUNet_extTrainer=/path/to/workspace/nnunet/boundary_binary_500/custom_trainer

B=/path/to/workspace/nnunet/boundary_binary_500
BASE=/path/to/workspace/submission_b
IN_TEST=$BASE/inputs/test_bin500
OUT_TRAIN=$B/pred_train_rerun
OUT_VAL=$B/pred_val_rerun
OUT_TEST=$B/pred_test_rerun
mkdir -p "$IN_TEST" "$OUT_TRAIN" "$OUT_VAL" "$OUT_TEST"
for f in "$BASE"/inputs/501_all/s1_*_0000.nii.gz "$BASE"/inputs/site2_ras/s2_*_0000.nii.gz; do
  ln -sf "$f" "$IN_TEST/$(basename "$f")"
done
echo "[pred] test inputs: $(ls "$IN_TEST" | wc -l)"

predict_run() {
  local IN="$1" OUT="$2" G="$3"
  CUDA_VISIBLE_DEVICES="$G" nnUNetv2_predict -i "$IN" -o "$OUT" -d 504 -c 3d_fullres -f 4 \
    -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary500 -chk checkpoint_best.pth --disable_progress_bar \
    > "$OUT.log" 2>&1
  echo "[pred] $OUT done rc=$? $(date)"
}

predict_run "$B/in_ras_train" "$OUT_TRAIN" 1 &
predict_run "$B/in_ras_val" "$OUT_VAL" 2 &
predict_run "$IN_TEST" "$OUT_TEST" 3 &
wait
echo BIN500_PREDICT_DONE $(date)

#!/usr/bin/env bash
set -eo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate umamba

export nnUNet_raw=/path/to/workspace/umamba_hippo/nnUNet_raw
export nnUNet_preprocessed=/path/to/workspace/umamba_hippo/nnUNet_preprocessed
export nnUNet_results=/path/to/workspace/umamba_hippo/nnUNet_results

ALL=/path/to/workspace/submission_b/inputs/501_all
IN=/path/to/workspace/submission_b/inputs/site1_test_umamba
OUT=/path/to/workspace/submission_b/probs/umamba_site1_test
mkdir -p "$IN" "$OUT"

for f in "$ALL"/s1_*_0000.nii.gz; do
  ln -sf "$f" "$IN/$(basename "$f")"
done
echo "[$(date '+%F %T')] inputs: $(ls "$IN" | wc -l)"

for F in 0 1 2 3 4; do
  echo "[$(date '+%F %T')] umamba test fold $F"
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict \
    -i "$IN" -o "$OUT/fold_$F" \
    -d 502 -c 3d_fullres -f "$F" \
    -tr nnUNetTrainerUMambaBot400 -chk checkpoint_best.pth \
    --save_probabilities --disable_progress_bar \
    > /tmp/umamba_test_fold$F.log 2>&1
  echo "[$(date '+%F %T')] fold $F done: $(find "$OUT/fold_$F" -name '*.npz' | wc -l) npz"
done

echo "UMAMBA_TEST_DONE $(date '+%F %T')"

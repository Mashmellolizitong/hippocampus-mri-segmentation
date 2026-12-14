#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/results

BASE=/path/to/workspace/submission_b
INRAS="$BASE/inputs/site2_ras"
PROBS503="$BASE/probs/503_ras_site2"
OUT="$BASE/out/v3"
LOGS="$BASE/logs"
ZIPS="$BASE/zips"
mkdir -p "$PROBS503" "$OUT" "$LOGS"

printf 'predicting_503_ras_site2\n' > "$BASE/status_v3.txt"
for F in 0 1 2 3 4; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d '[:space:]')
    if [ "$free" -ge 6000 ]; then break; fi
    echo "Waiting for GPU0 memory: free=${free}MiB"
    sleep 30
  done
  echo "[$(date '+%F %T')] 503-ras fold $F start"
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict \
    -i "$INRAS" -o "$PROBS503/fold_$F" -d 503 -c 3d_fullres -f "$F" \
    -tr nnUNetTrainer_500epochs -chk checkpoint_best.pth --save_probabilities --disable_progress_bar \
    > "$LOGS/predict_503_ras_fold$F.log" 2>&1
  echo "[$(date '+%F %T')] 503-ras fold $F done: $(find "$PROBS503/fold_$F" -name '*.npz' | wc -l) npz"
done

printf 'ensembling_v3\n' > "$BASE/status_v3.txt"
python /path/to/workspace/hippo_nnunet/ensemble_site2_v3.py \
  --probs-a "$BASE/probs/501_ras_site2" --probs-b "$PROBS503" --weight-b 0.5 \
  --inputs "$BASE/inputs/501_all" --output "$OUT" \
  --site1-from "$BASE/out/v2/site1/label" --zip "$ZIPS/16-1201_v3.zip" \
  > "$LOGS/ensemble_v3.log" 2>&1

printf 'done\n' > "$BASE/status_v3.txt"
echo "V3 DONE $(date '+%F %T')" > "$BASE/V3_DONE"

#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/results

BASE=/path/to/workspace/submission_b
IN501="$BASE/inputs/501_all"
IN502="$BASE/inputs/502_site1"
INSRC="$BASE/inputs/src_site1"
PROBS501="$BASE/probs/501"
PROBS502="$BASE/probs/502"
PROBSSRC="$BASE/probs/src"
OUT="$BASE/out/v2"
LOGS="$BASE/logs"
ZIPS="$BASE/zips"
mkdir -p "$IN502" "$INSRC" "$PROBS502" "$PROBSSRC" "$OUT" "$LOGS" "$ZIPS"

for f in "$IN501"/s1_*_0000.nii.gz; do
  ln -sf "$f" "$IN502/$(basename "$f")"
  ln -sf "$f" "$INSRC/$(basename "$f")"
done

wait_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d '[:space:]')
    if [ "$free" -ge 6000 ]; then break; fi
    echo "Waiting for GPU0 memory: free=${free}MiB"
    sleep 30
  done
}

printf 'predicting_502\n' > "$BASE/status.txt"
for F in 0 1 2 3 4; do
  wait_gpu
  echo "[$(date '+%F %T')] 502 fold $F start"
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict \
    -i "$IN502" -o "$PROBS502/fold_$F" -d 502 -c 3d_fullres -f "$F" \
    -chk checkpoint_best.pth --save_probabilities --disable_progress_bar \
    > "$LOGS/predict_502_fold$F.log" 2>&1
  echo "[$(date '+%F %T')] 502 fold $F done: $(find "$PROBS502/fold_$F" -name '*.npz' | wc -l) npz"
done

printf 'predicting_src\n' > "$BASE/status.txt"
for F in 0 1 2 3 4; do
  wait_gpu
  echo "[$(date '+%F %T')] src fold $F start"
  CUDA_VISIBLE_DEVICES=0 python /path/to/workspace/hippo_nnunet/predict_segresnetds_site1.py \
    --fold "$F" --folds-root /path/to/workspace/segresnetds_site1 \
    --inputs "$INSRC" --output "$PROBSSRC" \
    > "$LOGS/predict_src_fold$F.log" 2>&1
  echo "[$(date '+%F %T')] src fold $F done: $(find "$PROBSSRC/fold_$F" -name '*.npz' | wc -l) npz"
done

printf 'ensembling\n' > "$BASE/status.txt"
python /path/to/workspace/hippo_nnunet/ensemble_v2_submission.py \
  --probs-501 "$PROBS501" --probs-502 "$PROBS502" --probs-src "$PROBSSRC" \
  --images "$IN501" --output "$OUT" --zip "$ZIPS/TBD-1201.zip" \
  > "$LOGS/ensemble_v2.log" 2>&1

printf 'done\n' > "$BASE/status.txt"
echo "V2 DONE $(date '+%F %T')" > "$BASE/V2_DONE"

#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/results

BASE=/path/to/workspace/submission_b
IN501="$BASE/inputs/501_all"
INRAS="$BASE/inputs/site2_ras"
PROBSRAS="$BASE/probs/501_ras_site2"
OUT="$BASE/out/v2"
LOGS="$BASE/logs"
ZIPS="$BASE/zips"
mkdir -p "$INRAS" "$PROBSRAS" "$LOGS"

python /path/to/workspace/hippo_nnunet/make_ras_site2_inputs.py > "$LOGS/make_ras_inputs.log" 2>&1
echo "[$(date '+%F %T')] RAS inputs: $(ls "$INRAS" | wc -l)"

printf 'predicting_501_ras_site2\n' > "$BASE/status.txt"
for F in 0 1 2 3 4; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d '[:space:]')
    if [ "$free" -ge 6000 ]; then break; fi
    echo "Waiting for GPU0 memory: free=${free}MiB"
    sleep 30
  done
  echo "[$(date '+%F %T')] 501-ras fold $F start"
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict \
    -i "$INRAS" -o "$PROBSRAS/fold_$F" -d 501 -c 3d_fullres -f "$F" \
    -chk checkpoint_best.pth --save_probabilities --disable_progress_bar \
    > "$LOGS/predict_501_ras_fold$F.log" 2>&1
  echo "[$(date '+%F %T')] 501-ras fold $F done: $(find "$PROBSRAS/fold_$F" -name '*.npz' | wc -l) npz"
done

printf 'ensembling_site2_ras\n' > "$BASE/status.txt"
python /path/to/workspace/hippo_nnunet/ensemble_site2_ras.py \
  --probs "$PROBSRAS" --inputs "$IN501" --output "$OUT" \
  --site1-from "$OUT/site1/label" --zip "$ZIPS/16-1201.zip" \
  > "$LOGS/ensemble_site2_ras.log" 2>&1

printf 'done\n' > "$BASE/status.txt"
echo "V2R DONE $(date '+%F %T')" > "$BASE/V2R_DONE"

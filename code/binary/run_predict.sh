#!/usr/bin/env bash
# Binary reconstruction inference with the shipped 5-fold weights.
# Usage: ./run_predict.sh {500|1000} INPUT_DIR OUTPUT_DIR [GPU_ID]
# Requires nnUNet_raw / nnUNet_preprocessed / nnUNet_results (see README),
# and a workspace prepared by setup_nnunet.sh.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 {500|1000} INPUT_DIR OUTPUT_DIR [GPU_ID]" >&2
  exit 2
fi
EPOCHS="$1"; IN="$2"; OUT="$3"; GPU="${4:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(cd "$HERE/../.." && pwd)"

case "$EPOCHS" in
  500)
    TRAINER="nnUNetTrainerBoundaryWeightedBinary500"
    CHK="checkpoint_best.pth"
    ;;
  1000)
    TRAINER="nnUNetTrainerBoundaryWeightedBinary1000"
    CHK="checkpoint_final.pth"
    ;;
  *)
    echo "EPOCHS must be 500 or 1000" >&2
    exit 2
    ;;
esac

export nnUNet_extTrainer="${nnUNet_extTrainer:-$PKG/code/trainers}"
: "${nnUNet_raw:?set nnUNet_raw (see code/binary/setup_nnunet.sh)}"
: "${nnUNet_preprocessed:?set nnUNet_preprocessed (see code/binary/setup_nnunet.sh)}"
: "${nnUNet_results:?set nnUNet_results (see code/binary/setup_nnunet.sh)}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-4}"

mkdir -p "$OUT"
echo "[predict] epochs=$EPOCHS trainer=$TRAINER checkpoint=$CHK gpu=$GPU"
CUDA_VISIBLE_DEVICES="$GPU" nnUNetv2_predict \
  -i "$IN" -o "$OUT" -d 504 -c 3d_fullres -f 0 1 2 3 4 \
  -p nnUNetPlans_from501 -tr "$TRAINER" -chk "$CHK" \
  --save_probabilities --disable_progress_bar
echo "[predict] done -> $OUT"

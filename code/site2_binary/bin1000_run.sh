#!/bin/bash
# Waits for pulled 1000ep checkpoints, then 5-fold test inference + packaging (16-1209).
# Launch guarded by flock to avoid duplicate runs.
set -o pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/boundary_binary_500/nnunet_results
export nnUNet_extTrainer=/path/to/workspace/nnunet/boundary_binary_500/custom_trainer
export nnUNet_n_proc_DA=6
export OMP_NUM_THREADS=4

STATUS=$HOME/bin500_1000/status.log
MARK=$HOME/bin500_1000/ckpts_ready
R=$nnUNet_results/Dataset504_HippocampusBinary/nnUNetTrainerBoundaryWeightedBinary1000__nnUNetPlans_from501__3d_fullres
IN=/path/to/workspace/submission_b/inputs/test_bin500
OUT=/path/to/workspace/nnunet/boundary_binary_500/pred_test_bin1000_5fold
PY=$HOME/miniconda3/envs/isicdm-hippo/bin/python

mkdir -p $HOME/bin500_1000 "$OUT"
echo "bin1000_run start $(date)" >> "$STATUS"

WAITED=0
while [ ! -f "$MARK" ]; do
  sleep 30
  WAITED=$((WAITED + 30))
  if [ $WAITED -ge 48600 ]; then   # 13.5 h guard
    echo "BIN1000_ABORT ckpts_ready not found after ${WAITED}s $(date)" >> "$STATUS"
    exit 2
  fi
done

for f in 0 1 2 3 4; do
  if [ ! -f "$R/fold_$f/checkpoint_final.pth" ]; then
    echo "BIN1000_ABORT missing checkpoint fold_$f $(date)" >> "$STATUS"
    exit 1
  fi
done

GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=20000{print $1; exit}')
if [ -z "$GPU" ]; then
  echo "BIN1000_ABORT no GPU with 20G free $(date)" >> "$STATUS"
  exit 1
fi
echo "BIN1000_TEST_START gpu=$GPU $(date)" >> "$STATUS"

CUDA_VISIBLE_DEVICES=$GPU nnUNetv2_predict \
  -i "$IN" -o "$OUT" -d 504 -c 3d_fullres -f 0 1 2 3 4 \
  -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary1000 \
  -chk checkpoint_final.pth --save_probabilities --disable_progress_bar \
  > $HOME/bin500_1000/test1000.log 2>&1
rc=$?
echo "BIN1000_TEST_DONE rc=$rc $(date)" >> "$STATUS"
if [ $rc -ne 0 ]; then exit $rc; fi

$PY $HOME/make_bin1000_submission.py >> $HOME/bin500_1000/test1000.log 2>&1
rc=$?
echo "BIN1000_PACKAGED rc=$rc $(date)" >> "$STATUS"
exit $rc

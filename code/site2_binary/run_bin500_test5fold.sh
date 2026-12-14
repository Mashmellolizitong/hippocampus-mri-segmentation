#!/usr/bin/env bash
set -o pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo

export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/boundary_binary_500/nnunet_results
export nnUNet_extTrainer=/path/to/workspace/nnunet/boundary_binary_500/custom_trainer
export nnUNet_n_proc_DA=6
export OMP_NUM_THREADS=4

IN=/path/to/workspace/submission_b/inputs/test_bin500
OUT=/path/to/workspace/nnunet/boundary_binary_500/pred_test_bin500_5fold
mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES=2 nnUNetv2_predict \
  -i "$IN" -o "$OUT" -d 504 -c 3d_fullres -f 0 1 2 3 4 \
  -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary500 \
  -chk checkpoint_best.pth --save_probabilities --disable_progress_bar \
  > $HOME/bin500_test5fold.log 2>&1
echo "BIN500_TEST5FOLD_DONE rc=$? $(date)" >> $HOME/bin500_test5fold.log

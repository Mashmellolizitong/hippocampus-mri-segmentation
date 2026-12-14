#!/bin/bash
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate isicdm-hippo
export nnUNet_raw=/path/to/workspace/nnunet/raw
export nnUNet_preprocessed=/path/to/workspace/nnunet/preprocessed
export nnUNet_results=/path/to/workspace/nnunet/boundary_binary_500/nnunet_results
export nnUNet_extTrainer=/path/to/workspace/nnunet/boundary_binary_500/custom_trainer
export nnUNet_n_proc_DA=4
export OMP_NUM_THREADS=4

IN=$HOME/bin500_1000/site1_test_in
B=$HOME/bin500_1000
mkdir -p "$IN"
for f in /path/to/workspace/submission_b/inputs/501_all/s1_*; do
  ln -sf "$f" "$IN/$(basename "$f")"
done
echo "inputs: $(ls $IN | wc -l)"

CUDA_VISIBLE_DEVICES=2 nohup nnUNetv2_predict -i "$IN" -o $B/pred_site1_bin1000 \
  -d 504 -c 3d_fullres -f 0 1 2 3 4 -p nnUNetPlans_from501 \
  -tr nnUNetTrainerBoundaryWeightedBinary1000 -chk checkpoint_final.pth \
  --save_probabilities --disable_progress_bar > $B/pred_site1_bin1000.log 2>&1 &
echo "b1000 pid $!"

CUDA_VISIBLE_DEVICES=3 nohup nnUNetv2_predict -i "$IN" -o $B/pred_site1_bin500 \
  -d 504 -c 3d_fullres -f 0 1 2 3 4 -p nnUNetPlans_from501 \
  -tr nnUNetTrainerBoundaryWeightedBinary500 -chk checkpoint_best.pth \
  --save_probabilities --disable_progress_bar > $B/pred_site1_bin500.log 2>&1 &
echo "b500 pid $!"

sleep 2
echo LAUNCHED

#!/usr/bin/env bash
# Build a minimal nnU-Net workspace for the two shipped binary models.
# Usage: ./setup_nnunet.sh /path/to/nnunet_workspace
# Then export the three nnUNet_* variables printed at the end.
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 /path/to/nnunet_workspace" >&2
  exit 2
fi
WS="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(cd "$HERE/../.." && pwd)"
DS="Dataset504_HippocampusBinary"
RAW="$WS/raw/$DS"
PRE="$WS/preprocessed/$DS"
RES="$WS/results/$DS"

mkdir -p "$RAW" "$PRE" "$RES"
cp "$PKG/training/dataset_json/Dataset504.json" "$RAW/dataset.json"
cp "$PKG/training/dataset_json/Dataset504.json" "$PRE/dataset.json"
cp "$PKG/training/plans/Dataset504_nnUNetPlans_from501.json" "$PRE/nnUNetPlans_from501.json"
cp "$PKG/training/splits/Dataset504_splits_final.json" "$PRE/splits_final.json"

install_weight() {
  local src="$1" dst="$2"
  if [ ! -e "$dst" ]; then
    ln "$src" "$dst" 2>/dev/null || ln -s "$src" "$dst" 2>/dev/null || cp "$src" "$dst"
  fi
}

for spec in \
  "binary500 nnUNetTrainerBoundaryWeightedBinary500 checkpoint_best.pth" \
  "binary1000 nnUNetTrainerBoundaryWeightedBinary1000 checkpoint_final.pth"; do
  set -- $spec
  WDIR="$1"; TR="$2"; CHK="$3"
  R="$RES/${TR}__nnUNetPlans_from501__3d_fullres"
  mkdir -p "$R"
  cp "$PKG/training/dataset_json/Dataset504.json" "$R/dataset.json"
  cp "$PKG/training/plans/Dataset504_nnUNetPlans_from501.json" "$R/plans.json"
  for f in 0 1 2 3 4; do
    SRC="$PKG/weights/$WDIR/fold_$f/$CHK"
    DST="$R/fold_$f/$CHK"
    mkdir -p "$R/fold_$f"
    [ -f "$SRC" ] || { echo "missing weight: $SRC" >&2; exit 1; }
    install_weight "$SRC" "$DST"
  done
done

cat <<EOF
workspace ready: $WS
export nnUNet_raw=$WS/raw
export nnUNet_preprocessed=$WS/preprocessed
export nnUNet_results=$WS/results
export nnUNet_extTrainer=$PKG/code/trainers
EOF

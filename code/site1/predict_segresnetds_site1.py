#!/usr/bin/env python3
"""Sliding-window inference of one SegResNetDS site1 fold on datasetB site1 images.

Writes float16 class probabilities in CXYZ order to <output>/fold_<F>/<case>.npz,
matching the convention of the training-time validation exports.
"""

import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNetDS


def normalized_image(path):
    image = np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    nonzero = image[np.isfinite(image) & (image != 0)]
    if nonzero.size == 0:
        raise ValueError(f"No finite nonzero voxels in {path}")
    image = (image - float(nonzero.mean())) / max(float(nonzero.std()), 1e-6)
    return np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-root", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    fold_dir = os.path.join(args.folds_root, f"fold_{args.fold}")
    with open(os.path.join(fold_dir, "run_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    roi_size = tuple(int(v) for v in cfg.get("roi_size", [128, 128, 96]))
    init_filters = int(cfg.get("init_filters", 32))

    device = torch.device(args.device)
    model = SegResNetDS(
        spatial_dims=3,
        init_filters=init_filters,
        in_channels=1,
        out_channels=3,
        blocks_down=(1, 2, 2, 4),
        dsdepth=2,
    ).to(device)
    checkpoint = torch.load(os.path.join(fold_dir, "best_model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    out_dir = os.path.join(args.output, f"fold_{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    cases = sorted(
        os.path.basename(path)[: -len("_0000.nii.gz")]
        for path in glob.glob(os.path.join(args.inputs, "*_0000.nii.gz"))
    )
    if not cases:
        raise SystemExit(f"No inputs found in {args.inputs}")
    print(f"fold {args.fold}: {len(cases)} cases, roi={roi_size}, device={device}", flush=True)
    for index, case in enumerate(cases, start=1):
        image = normalized_image(os.path.join(args.inputs, case + "_0000.nii.gz"))
        tensor = torch.from_numpy(image[None, None]).to(device)
        with torch.no_grad():
            logits = sliding_window_inference(
                tensor, roi_size, sw_batch_size=2, predictor=model, overlap=0.5, mode="gaussian"
            )
            probabilities = torch.softmax(logits, dim=1)[0].float().cpu().numpy()  # CXYZ
        np.savez_compressed(
            os.path.join(out_dir, f"{case}.npz"),
            probabilities=probabilities.astype(np.float16),
        )
        if index % 5 == 0 or index == len(cases):
            print(f"fold {args.fold}: {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()

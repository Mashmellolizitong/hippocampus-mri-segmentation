#!/usr/bin/env python3
"""V3 submission: site2 = 50/50 mix of Dataset501 and Dataset503 five-fold
probabilities, fused in RAS space, sidefix per fold, then masks resampled back
to the original LIA geometry. site1 reuses the validated V2 labels.
"""

import argparse
import glob
import json
import os
import zipfile

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def oriented(probabilities, ref_shape):
    if probabilities.shape[1:] == ref_shape:
        return probabilities
    if probabilities.shape[1:] == ref_shape[::-1]:
        return probabilities.transpose(0, 3, 2, 1)
    raise SystemExit(f"Probability shape {probabilities.shape} matches neither {ref_shape} nor its reverse")


def fix_side(probabilities, affine):
    xs = affine[0, 0] * np.arange(probabilities.shape[1], dtype=np.float64) + affine[0, 3]
    mass1 = float(probabilities[1].sum())
    mass2 = float(probabilities[2].sum())
    if mass1 <= 0 or mass2 <= 0:
        return False
    c1 = float((probabilities[1].sum(axis=(1, 2), dtype=np.float64) * xs).sum()) / mass1
    c2 = float((probabilities[2].sum(axis=(1, 2), dtype=np.float64) * xs).sum()) / mass2
    if c1 > c2:
        tmp = probabilities[1].copy()
        probabilities[1] = probabilities[2]
        probabilities[2] = tmp
        return True
    return False


def fold_mean(probs_root, folds, case, ref_shape, affine, flip_stats):
    total = None
    for fold in folds:
        npz_path = os.path.join(probs_root, fold, case + ".npz")
        if not os.path.isfile(npz_path):
            raise SystemExit(f"Missing probabilities: {npz_path}")
        tensor = oriented(np.load(npz_path)["probabilities"].astype(np.float32), ref_shape).copy()
        if fix_side(tensor, affine):
            flip_stats[fold] += 1
        total = tensor if total is None else total + tensor
    return total / float(len(folds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-a", required=True, help="Dataset501 RAS-space five folds")
    ap.add_argument("--probs-b", required=True, help="Dataset503 RAS-space five folds")
    ap.add_argument("--weight-b", type=float, default=0.5)
    ap.add_argument("--inputs", required=True, help="Original <case>_0000.nii.gz dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--site1-from", required=True)
    ap.add_argument("--zip", required=True)
    args = ap.parse_args()
    w_a = 1.0 - args.weight_b

    folds = ["fold_0", "fold_1", "fold_2", "fold_3", "fold_4"]
    cases = sorted(
        os.path.basename(p)[: -len("_0000.nii.gz")]
        for p in glob.glob(os.path.join(args.inputs, "s2_*_0000.nii.gz"))
    )
    label_dir = os.path.join(args.output, "site2", "label")
    os.makedirs(label_dir, exist_ok=True)

    flips = {"a": {f: 0 for f in folds}, "b": {f: 0 for f in folds}}
    manifest = {"cases": len(cases), "weight_a": w_a, "weight_b": args.weight_b,
                "flips": flips, "empty": [], "single_sided": [], "mass_ratio_min": 1.0}
    for index, case in enumerate(cases, start=1):
        original = nib.load(os.path.join(args.inputs, case + "_0000.nii.gz"))
        ras_image = nib.as_closest_canonical(original)
        mean_a = fold_mean(args.probs_a, folds, case, ras_image.shape, ras_image.affine, flips["a"])
        mean_b = fold_mean(args.probs_b, folds, case, ras_image.shape, ras_image.affine, flips["b"])
        mean_prob = w_a * mean_a + args.weight_b * mean_b
        m1 = float(mean_prob[1].sum())
        m2 = float(mean_prob[2].sum())
        if m1 > 0 and m2 > 0:
            manifest["mass_ratio_min"] = min(manifest["mass_ratio_min"], min(m1, m2) / max(m1, m2))
        seg_ras = np.argmax(mean_prob, axis=0).astype(np.uint8)
        back = resample_from_to(
            nib.Nifti1Image(seg_ras, ras_image.affine),
            (original.shape, original.affine),
            order=0,
        )
        seg = np.asanyarray(back.dataobj).astype(np.uint8)
        header = original.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(seg, original.affine, header), os.path.join(label_dir, case + ".nii.gz"))
        if not seg.any():
            manifest["empty"].append(case)
        if not ((seg == 1).any() and (seg == 2).any()):
            manifest["single_sided"].append(case)
        if index % 20 == 0 or index == len(cases):
            print(f"site2-V3 ensembled {index}/{len(cases)}", flush=True)

    os.makedirs(os.path.dirname(args.zip), exist_ok=True)
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(glob.glob(os.path.join(args.site1_from, "*.nii.gz"))):
            zf.write(path, os.path.join("site1", "label", os.path.basename(path)))
        for path in sorted(glob.glob(os.path.join(label_dir, "*.nii.gz"))):
            zf.write(path, os.path.join("site2", "label", os.path.basename(path)))
    manifest["zip"] = args.zip
    with open(os.path.join(args.output, "v3_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

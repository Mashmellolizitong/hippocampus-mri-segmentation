"""Compare original / side-fix-only / side-fix+LCC on site2 with official metrics."""

import glob
import json
import math
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, "/path/to/workspace/hippo_nnunet")
from evaluate_oof_by_site import dice, hd95, summary  # noqa: E402

R = "/path/to/workspace/nnunet/results/Dataset501_HippocampusMultiCenter/nnUNetTrainer__nnUNetPlans__3d_fullres"
LABELS = "/path/to/workspace/nnunet/raw/Dataset501_HippocampusMultiCenter/labelsTr"
LCC_ROOT = "/path/to/workspace/nnunet/site2_sidefix_lcc"
OUT = "/path/to/workspace/nnunet/site2_eval_variants"
os.makedirs(OUT, exist_ok=True)


def apply_sidefix(seg, affine):
    xs = affine[0, 0] * np.arange(seg.shape[0], dtype=np.float64) + affine[0, 3]
    masses, cents = {}, {}
    for cls in (1, 2):
        mask = seg == cls
        masses[cls] = int(mask.sum())
        cents[cls] = float((mask.sum(axis=(1, 2), dtype=np.float64) * xs).sum()) / masses[cls] if masses[cls] else None
    out = seg.copy()
    if masses[1] and masses[2] and cents[1] > cents[2]:
        out[seg == 1] = 2
        out[seg == 2] = 1
    return out, bool(masses[1] and masses[2] and cents[1] > cents[2])


def row_for(case, seg, ref, spacing):
    return {
        "case": case,
        "site": "site2",
        "dice_left": dice(seg == 1, ref == 1),
        "hd95_left": hd95(seg == 1, ref == 1, spacing),
        "dice_right": dice(seg == 2, ref == 2),
        "hd95_right": hd95(seg == 2, ref == 2, spacing),
    }


def main():
    variants = {"orig": [], "sidefix": [], "sidefix_lcc": []}
    flips = []
    for fold in range(5):
        for path in sorted(glob.glob(os.path.join(R, f"fold_{fold}", "validation", "site2_*.nii.gz"))):
            case = os.path.basename(path)[:-7]
            img = nib.load(path)
            ref_img = nib.load(os.path.join(LABELS, case + ".nii.gz"))
            ref = np.asanyarray(ref_img.dataobj).astype(np.uint8)
            spacing = tuple(float(v) for v in ref_img.header.get_zooms()[:3])
            seg = np.asanyarray(img.dataobj).astype(np.uint8)
            variants["orig"].append(row_for(case, seg, ref, spacing))
            fixed, flipped = apply_sidefix(seg, img.affine)
            if flipped:
                flips.append(case)
            variants["sidefix"].append(row_for(case, fixed, ref, spacing))
            lcc_path = os.path.join(LCC_ROOT, f"fold_{fold}", case + ".nii.gz")
            seg_lcc = np.asanyarray(nib.load(lcc_path).dataobj).astype(np.uint8)
            variants["sidefix_lcc"].append(row_for(case, seg_lcc, ref, spacing))

    out = {"flips": flips}
    for name, rows in variants.items():
        out[name] = summary(rows, f"site2_{name}")
    (open(os.path.join(OUT, "site2_variants_summary.json"), "w")).write(json.dumps(out, indent=1))

    print("flips", len(flips), flips)
    for name in variants:
        m = out[name]["macro"]
        d = out[name]["classes"]
        bad = sum(
            1 for r in variants[name]
            if (r["dice_left"] + r["dice_right"]) / 2 < 0.5
        )
        print(name, "dice %.4f" % m["dice_mean"], "hd95 %.4f" % m["hd95_mean_mm"], "bad", bad)
    print("DONE")


if __name__ == "__main__":
    main()

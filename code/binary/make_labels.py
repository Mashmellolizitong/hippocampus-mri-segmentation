#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Turn 5-fold binary probabilities into left/right labels.

- foreground = argmax(probabilities) > 0
- ccLR: 26-connected components; midline = mean world-x of the two largest
  component centroids; centroid x < midline -> class 1 (left), else class 2.
- site1: keep RAS geometry.
- site2: nearest-neighbour back-map to the original LIA geometry (order=0).

Usage:
  python make_labels.py --pred PROB_DIR --case-map inputs/case_map.json --out LABEL_ROOT

Outputs LABEL_ROOT/site1/*.nii.gz and LABEL_ROOT/site2/*.nii.gz.
"""
import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

STRUCT = np.ones((3, 3, 3), bool)


def orient(probabilities, ref_shape):
    if probabilities.shape[1:] == ref_shape:
        return probabilities
    if probabilities.shape[1:] == ref_shape[::-1]:
        return probabilities.transpose(0, 3, 2, 1)
    raise SystemExit("probability shape %s does not match reference %s"
                     % (probabilities.shape, ref_shape))


def cclr(probabilities, affine):
    fg = np.argmax(probabilities, axis=0).astype(bool)
    seg = np.zeros(fg.shape, np.uint8)
    lab, n = ndimage.label(fg, structure=STRUCT)
    if n == 0:
        return seg, 0, 0.0
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(fg, lab, idx)
    cents = np.array(ndimage.center_of_mass(fg, lab, idx)).reshape(n, 3)
    wx = (affine[:3, :3] @ cents.T).T[:, 0] + affine[0, 3]
    order = np.argsort(-sizes)
    mid = 0.5 * (wx[order[0]] + wx[order[1]]) if n >= 2 else 0.0
    for k in range(n):
        seg[lab == k + 1] = 1 if wx[k] < mid else 2
    m1 = float((seg == 1).sum())
    m2 = float((seg == 2).sum())
    ratio = min(m1, m2) / max(m1, m2) if max(m1, m2) > 0 else 0.0
    return seg, n, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="directory with 5-fold averaged *.npz")
    ap.add_argument("--case-map", required=True, help="case_map.json from prepare_inputs.py")
    ap.add_argument("--out", required=True, help="output label root")
    ap.add_argument("--sites", default="site1,site2")
    args = ap.parse_args()

    with open(args.case_map, encoding="utf-8") as fh:
        case_map = json.load(fh)
    wanted_sites = {s.strip() for s in args.sites.split(",") if s.strip()}

    for site in ("site1", "site2"):
        os.makedirs(os.path.join(args.out, site), exist_ok=True)

    npzs = sorted(glob.glob(os.path.join(args.pred, "*.npz")))
    print("prediction files:", len(npzs), flush=True)
    report = {}
    empty, single = [], []

    for path in npzs:
        case = os.path.basename(path)[:-len(".npz")]
        info = case_map.get(case)
        if info is None:
            print("SKIP (not in case_map):", case)
            continue
        site = info["site"]
        if site not in wanted_sites:
            continue
        ref = nib.load(info["ras_input"])
        probs = np.load(path)["probabilities"].astype(np.float32)
        probs = orient(probs, ref.shape)
        seg, ncc, ratio = cclr(probs, ref.affine)
        if ncc == 0:
            empty.append(case)
        if not ((seg == 1).any() and (seg == 2).any()):
            single.append(case)

        if site == "site2":
            orig = nib.load(info["original_image"])
            back = resample_from_to(
                nib.Nifti1Image(seg, ref.affine),
                (orig.shape, orig.affine),
                order=0,
            )
            out = np.asanyarray(back.dataobj).astype(np.uint8)
            aff = orig.affine
        else:
            out = seg
            aff = ref.affine

        nib.save(nib.Nifti1Image(out, aff), os.path.join(args.out, site, case + ".nii.gz"))
        report[case] = {"site": site, "n_cc": ncc, "mass_ratio": round(ratio, 3)}

    summary = {
        "cases": len(report),
        "site1": sum(1 for v in report.values() if v["site"] == "site1"),
        "site2": sum(1 for v in report.values() if v["site"] == "site2"),
        "empty": empty,
        "single_sided": single,
        "min_mass_ratio": min((v["mass_ratio"] for v in report.values()), default=None),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "cases": report}, fh, indent=1, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False))
    print("LABELS_DONE")


if __name__ == "__main__":
    main()

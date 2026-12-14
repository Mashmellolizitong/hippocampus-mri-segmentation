# -*- coding: utf-8 -*-
import os, json, glob
import numpy as np, nibabel as nib
from scipy import ndimage

V = os.path.expanduser("/path/to/workspace/nnunet/boundary_binary_500/nnunet_results/Dataset504_HippocampusBinary/nnUNetTrainerBoundaryWeightedBinary1000__nnUNetPlans_from501__3d_fullres/fold_4/validation")
GT = os.path.expanduser("/path/to/workspace/nnunet/raw/Dataset501_HippocampusMultiCenter/labelsTr")
OUT = os.path.expanduser("~/bin500_1000/fold4_1000_oof.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
st = np.ones((3, 3, 3), int)

def dice(a, b):
    a = a > 0; b = b > 0
    return 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)

res = {}
for p in sorted(glob.glob(os.path.join(V, "*.nii.gz"))):
    case = os.path.basename(p)[:-7]
    pred_img = nib.load(p)
    prob = (np.asarray(pred_img.dataobj) > 0).astype(np.uint8)
    aff = pred_img.affine
    gt = np.asarray(nib.load(os.path.join(GT, case + ".nii.gz")).dataobj).astype(np.int16)
    lab, n = ndimage.label(prob, structure=st)
    out = np.zeros(prob.shape, np.int16)
    if n:
        sizes = ndimage.sum(prob, lab, range(1, n + 1))
        cents = ndimage.center_of_mass(prob, lab, range(1, n + 1))
        xs = [float((aff @ np.array([c[0], c[1], c[2], 1.0]))[0]) for c in cents]
        order = np.argsort(sizes)[::-1]
        big = order[:2]
        mid = 0.5 * (xs[big[0]] + xs[big[1]]) if len(big) >= 2 else float(np.median(xs))
        for i in range(n):
            out[lab == i + 1] = 1 if xs[i] < mid else 2
    d1 = dice(out == 1, gt == 1)
    d2 = dice(out == 2, gt == 2)
    res[case] = {"d1": round(d1, 4), "d2": round(d2, 4), "dm": round(0.5 * (d1 + d2), 4), "ncc": int(n)}

def mean(vals):
    return round(float(np.mean(vals)), 4) if vals else None

per = list(res.values())
s1 = [v for k, v in res.items() if k.startswith("site1")]
s2 = [v for k, v in res.items() if k.startswith("site2")]
summary = {
    "n": len(per),
    "dm": mean([v["dm"] for v in per]),
    "d1": mean([v["d1"] for v in per]),
    "d2": mean([v["d2"] for v in per]),
    "site1": {"n": len(s1), "dm": mean([v["dm"] for v in s1])},
    "site2": {"n": len(s2), "dm": mean([v["dm"] for v in s2])},
    "bad_lt_0.8": sum(1 for v in per if v["dm"] < 0.8),
}
json.dump({"summary": summary, "cases": res}, open(OUT, "w"), indent=1)
print(json.dumps(summary))

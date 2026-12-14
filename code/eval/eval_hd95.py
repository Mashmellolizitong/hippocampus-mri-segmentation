# -*- coding: utf-8 -*-
"""Per-case macro Dice + HD95 for OOF validation predictions (binary500 or any nii preds).

Usage: python eval_hd95.py <val_dirs_comma_sep> <gt_dir> <out_json> [nproc]

Predictions with labels >1 are used as-is (1/2). Binary 0/1 predictions are split by ccLR.
"""
import os
import sys
import glob
import json
import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.ndimage import binary_erosion, distance_transform_edt
from multiprocessing import Pool

ST = np.ones((3, 3, 3), int)


def cclr_split(binary, affine):
    lab, n = ndimage.label(binary, structure=ST)
    out = np.zeros(binary.shape, np.int16)
    if n == 0:
        return out
    sizes = ndimage.sum(binary, lab, range(1, n + 1))
    cents = ndimage.center_of_mass(binary, lab, range(1, n + 1))
    xs = [float((affine @ np.array([c[0], c[1], c[2], 1.0]))[0]) for c in cents]
    order = np.argsort(sizes)[::-1]
    big = order[:2]
    mid = 0.5 * (xs[big[0]] + xs[big[1]]) if len(big) >= 2 else float(np.median(xs))
    for i in range(n):
        out[lab == i + 1] = 1 if xs[i] < mid else 2
    return out


def dice(a, b):
    a = a > 0
    b = b > 0
    return 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def hd95(pred_c, gt_c, spacing):
    if pred_c.sum() == 0 or gt_c.sum() == 0:
        return 95.0
    idx = np.where(pred_c | gt_c)
    pad = 6
    sl = tuple(slice(max(0, int(a.min()) - pad), int(a.max()) + 1 + pad) for a in idx)
    p = pred_c[sl]
    g = gt_c[sl]
    sp = p & ~binary_erosion(p, structure=ST)
    sg = g & ~binary_erosion(g, structure=ST)
    dt_p = distance_transform_edt(~sp, sampling=spacing)
    dt_g = distance_transform_edt(~sg, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def work(args):
    case, pred_path, gt_path = args
    try:
        pimg = nib.load(pred_path)
        arr = np.asarray(pimg.dataobj)
        if arr.max() > 1:
            pred = arr.astype(np.int16)
        else:
            pred = cclr_split(arr > 0, pimg.affine)
        gimg = nib.load(gt_path)
        gt = np.asarray(gimg.dataobj).astype(np.int16)
        if pred.shape != gt.shape:
            return case, {"error": "shape %s vs %s" % (pred.shape, gt.shape)}
        spacing = tuple(abs(float(x)) for x in nib.affines.voxel_sizes(pimg.affine))
        res = {}
        for c in (1, 2):
            res["d%d" % c] = round(float(dice(pred == c, gt == c)), 4)
            res["h%d" % c] = round(hd95(pred == c, gt == c, spacing), 3)
        return case, res
    except Exception as e:
        return case, {"error": "%s: %s" % (type(e).__name__, str(e)[:80])}


def main():
    val_dirs = sys.argv[1].split(",")
    gt_dir = sys.argv[2]
    out_json = sys.argv[3]
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    tasks = []
    seen = set()
    for vd in val_dirs:
        for p in sorted(glob.glob(os.path.join(vd, "*.nii.gz"))):
            case = os.path.basename(p)[:-7]
            if case in seen:
                continue
            seen.add(case)
            gp = os.path.join(gt_dir, case + ".nii.gz")
            if os.path.exists(gp):
                tasks.append((case, p, gp))
    print("tasks:", len(tasks), flush=True)
    out = {}
    with Pool(nproc) as pool:
        for i, (case, res) in enumerate(pool.imap_unordered(work, tasks, chunksize=2)):
            out[case] = res
            if (i + 1) % 40 == 0:
                print("done", i + 1, "/", len(tasks), flush=True)
    bad = [k for k, v in out.items() if "error" in v]
    print("finished; cases:", len(out), "errors:", len(bad), flush=True)
    for k in bad[:10]:
        print("ERR", k, out[k]["error"], flush=True)
    json.dump(out, open(out_json, "w"), indent=1)
    print("saved", out_json, flush=True)


if __name__ == "__main__":
    main()

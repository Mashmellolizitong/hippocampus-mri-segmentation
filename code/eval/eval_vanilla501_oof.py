# -*- coding: utf-8 -*-
import glob, json, os
from multiprocessing import Pool
import numpy as np, nibabel as nib

R = os.path.expanduser("/path/to/workspace/nnunet/results/Dataset501_HippocampusMultiCenter/nnUNetTrainer__nnUNetPlans__3d_fullres")
GT = os.path.expanduser("/path/to/workspace/nnunet/raw/Dataset501_HippocampusMultiCenter/labelsTr")
OUT = os.path.expanduser("~/bin500_1000/vanilla501_oof.json")

def dice(a, b):
    a = a > 0; b = b > 0
    return 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)

def one(case):
    p = None
    for f in range(5):
        q = os.path.join(R, "fold_%d" % f, "validation", case + ".nii.gz")
        if os.path.isfile(q):
            p = q; break
    if p is None:
        return case, None
    pred = np.asarray(nib.load(p).dataobj).astype(np.int16)
    gt = np.asarray(nib.load(os.path.join(GT, case + ".nii.gz")).dataobj).astype(np.int16)
    dm = 0.5 * (dice(pred == 1, gt == 1) + dice(pred == 2, gt == 2))
    sw = pred.copy(); sw[pred == 1] = 2; sw[pred == 2] = 1
    dm_sw = 0.5 * (dice(sw == 1, gt == 1) + dice(sw == 2, gt == 2))
    return case, {"dm": round(float(dm), 4), "dm_sw": round(float(dm_sw), 4),
                  "flip": bool(dm_sw > dm + 1e-9)}

def main():
    cases = sorted(os.path.basename(p)[:-7] for p in glob.glob(os.path.join(R, "fold_*", "validation", "*.nii.gz")))
    out = {}
    with Pool(12) as pool:
        for i, (c, r) in enumerate(pool.imap_unordered(one, cases, chunksize=2), 1):
            if r is not None:
                out[c] = r
    json.dump(out, open(OUT, "w"), indent=1)
    for site in ("site1", "site2"):
        d = {k: v for k, v in out.items() if k.startswith(site)}
        dm = np.array([v["dm"] for v in d.values()])
        dm_sw = np.array([v["dm_sw"] for v in d.values()])
        flips = [k for k, v in d.items() if v["flip"]]
        after = np.array([max(v["dm"], v["dm_sw"]) for v in d.values()])
        bad = sorted([(k, v["dm"]) for k, v in d.items() if v["dm"] < 0.5])
        print(site, "n", len(d), "mean", round(float(dm.mean()), 4),
              "| sidefixed-mean", round(float(after.mean()), 4),
              "| flips", len(flips), flips,
              "| bad<0.5", len(bad), [(k, v) for k, v in bad])
    print("saved", OUT)

if __name__ == "__main__":
    main()

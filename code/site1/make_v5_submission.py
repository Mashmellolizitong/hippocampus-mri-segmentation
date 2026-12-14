import glob
import json
import os
import zipfile

import nibabel as nib
import numpy as np
from skimage.measure import label as sklabel

BASE = "/path/to/workspace/submission_b"
IN = os.path.join(BASE, "inputs", "501_all")
P501 = os.path.join(BASE, "probs", "501")
P502 = os.path.join(BASE, "probs", "502")
PSRC = os.path.join(BASE, "probs", "src")
PUM = os.path.join(BASE, "probs", "umamba_site1_test")
SITE2_LABELS = os.path.join(BASE, "out", "v3", "site2", "label")
OUT = os.path.join(BASE, "out", "v5")
ZIP = os.path.join(BASE, "zips", "16-1204.zip")
W = (0.15, 0.15, 0.10, 0.60)  # 501, 502, src, umamba


def oriented(probabilities, ref_shape):
    if probabilities.shape[1:] == ref_shape:
        return probabilities
    if probabilities.shape[1:] == ref_shape[::-1]:
        return probabilities.transpose(0, 3, 2, 1)
    raise SystemExit(f"shape {probabilities.shape} vs {ref_shape}")


def fix_side(probabilities, affine):
    xs = affine[0, 0] * np.arange(probabilities.shape[1], dtype=np.float64) + affine[0, 3]
    m1 = float(probabilities[1].sum())
    m2 = float(probabilities[2].sum())
    if m1 <= 0 or m2 <= 0:
        return False
    c1 = float((probabilities[1].sum(axis=(1, 2), dtype=np.float64) * xs).sum()) / m1
    c2 = float((probabilities[2].sum(axis=(1, 2), dtype=np.float64) * xs).sum()) / m2
    if c1 > c2:
        tmp = probabilities[1].copy()
        probabilities[1] = probabilities[2]
        probabilities[2] = tmp
        return True
    return False


def largest_component_per_class(seg):
    out = np.zeros_like(seg)
    for cls in np.unique(seg):
        if cls == 0:
            continue
        labeled = sklabel(seg == cls, connectivity=None)
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        keep = int(np.argmax(sizes))
        out[labeled == keep] = cls
    return out


def fold_mean(root, case, ref_shape, affine):
    total = None
    flips = 0
    for fold in range(5):
        path = os.path.join(root, f"fold_{fold}", case + ".npz")
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}")
        tensor = oriented(np.load(path)["probabilities"].astype(np.float32), ref_shape).copy()
        if fix_side(tensor, affine):
            flips += 1
        total = tensor if total is None else total + tensor
    return total / 5.0, flips


def main():
    label_dir = os.path.join(OUT, "site1", "label")
    os.makedirs(label_dir, exist_ok=True)
    cases = sorted(
        os.path.basename(p)[: -len("_0000.nii.gz")]
        for p in glob.glob(os.path.join(IN, "s1_*_0000.nii.gz"))
    )
    print("site1 cases:", len(cases), flush=True)
    flips = {"501": 0, "502": 0, "src": 0, "umamba": 0}
    single = []
    for i, case in enumerate(cases, start=1):
        image = nib.load(os.path.join(IN, case + "_0000.nii.gz"))
        shape = image.shape
        affine = image.affine
        p501, f1 = fold_mean(P501, case, shape, affine)
        p502, f2 = fold_mean(P502, case, shape, affine)
        psrc, f3 = fold_mean(PSRC, case, shape, affine)
        punm, f4 = fold_mean(PUM, case, shape, affine)
        flips["501"] += f1; flips["502"] += f2; flips["src"] += f3; flips["umamba"] += f4
        prob = W[0] * p501 + W[1] * p502 + W[2] * psrc + W[3] * punm
        seg = np.argmax(prob, axis=0).astype(np.uint8)
        seg = largest_component_per_class(seg)
        if not ((seg == 1).any() and (seg == 2).any()):
            single.append(case)
        out_name = case.replace("_image", "_label")
        header = image.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(seg, affine, header), os.path.join(label_dir, out_name + ".nii.gz"))
        if i % 10 == 0 or i == len(cases):
            print(f"fused {i}/{len(cases)}", flush=True)

    site2_files = sorted(glob.glob(os.path.join(SITE2_LABELS, "*.nii.gz")))
    print("site2 reused:", len(site2_files), flush=True)

    os.makedirs(os.path.dirname(ZIP), exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(glob.glob(os.path.join(label_dir, "*.nii.gz"))):
            zf.write(path, os.path.join("site1", "label", os.path.basename(path)))
        for path in site2_files:
            name = os.path.basename(path).replace("_image", "_label")
            zf.write(path, os.path.join("site2", "label", name))

    manifest = {"weights": W, "site1_cases": len(cases), "site2_cases": len(site2_files),
                "flips": flips, "single_sided": single, "zip": ZIP}
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2), flush=True)
    print("V5_DONE", flush=True)


if __name__ == "__main__":
    main()

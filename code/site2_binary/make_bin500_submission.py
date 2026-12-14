import glob
import json
import os
import zipfile

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

BASE = "/path/to/workspace/submission_b"
PRED = "/path/to/workspace/nnunet/boundary_binary_500/pred_test_bin500_5fold"
SITE2_RAS = os.path.join(BASE, "inputs", "site2_ras")
SITE1_ORIG = os.path.join(BASE, "inputs", "501_all")
SRC_ZIP = os.path.join(BASE, "zips", "16-1204.zip")
OUT_LABELS = "/path/to/workspace/nnunet/boundary_binary_500/pred_test_5fold_labels"
OUT_ZIP = os.path.join(BASE, "zips", "16-1208.zip")
STRUCT = np.ones((3, 3, 3), bool)


def oriented(probabilities, ref_shape):
    if probabilities.shape[1:] == ref_shape:
        return probabilities
    if probabilities.shape[1:] == ref_shape[::-1]:
        return probabilities.transpose(0, 3, 2, 1)
    raise SystemExit(f"shape {probabilities.shape} vs {ref_shape}")


def cclr(p2, affine):
    fg = np.argmax(p2, axis=0).astype(bool)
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
    os.makedirs(OUT_LABELS, exist_ok=True)
    cases = sorted(os.path.basename(p)[: -len(".npz")] for p in glob.glob(os.path.join(PRED, "*.npz")))
    print("cases:", len(cases), flush=True)
    manifest = {}
    empty, single, problems = [], [], []
    label_dirs = {"site1": os.path.join(OUT_LABELS, "site1", "label"),
                  "site2": os.path.join(OUT_LABELS, "site2", "label")}
    for d in label_dirs.values():
        os.makedirs(d, exist_ok=True)

    for c in cases:
        site = "site1" if c.startswith("s1_") else "site2"
        if site == "site1":
            ras_path = os.path.join(SITE1_ORIG, c + "_0000.nii.gz")
        else:
            ras_path = os.path.join(SITE2_RAS, c + "_0000.nii.gz")
        ras_img = nib.load(ras_path)
        p2 = np.load(os.path.join(PRED, c + ".npz"))["probabilities"].astype(np.float32)
        p2 = oriented(p2, ras_img.shape)
        seg, ncc, ratio = cclr(p2, ras_img.affine)
        if ncc == 0:
            empty.append(c)
        if not ((seg == 1).any() and (seg == 2).any()):
            single.append(c)
        if site == "site2":
            orig = nib.load(os.path.join(SITE1_ORIG, c + "_0000.nii.gz"))
            back = resample_from_to(nib.Nifti1Image(seg, ras_img.affine), (orig.shape, orig.affine), order=0)
            seg_out = np.asanyarray(back.dataobj).astype(np.uint8)
            aff_out = orig.affine
        else:
            seg_out = seg
            aff_out = ras_img.affine
        out_name = c.replace("_image", "_label") + ".nii.gz"
        nib.save(nib.Nifti1Image(seg_out, aff_out), os.path.join(label_dirs[site], out_name))
        manifest[c] = {"site": site, "n_cc": ncc, "mass_ratio": round(ratio, 3)}

    # zip: site1 from V5 (16-1204), site2 from binary500
    site1_count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        with zipfile.ZipFile(SRC_ZIP) as src:
            for name in sorted(src.namelist()):
                if name.startswith("site1/label/") and name.endswith(".nii.gz"):
                    zf.writestr(name, src.read(name))
                    site1_count += 1
        for path in sorted(glob.glob(os.path.join(label_dirs["site2"], "*.nii.gz"))):
            zf.write(path, os.path.join("site2", "label", os.path.basename(path)))

    report = {"cases": len(cases), "site1_from_v5": site1_count,
              "site2_generated": len(glob.glob(os.path.join(label_dirs["site2"], "*.nii.gz"))),
              "empty": empty, "single_sided": single, "problems": problems,
              "min_mass_ratio": min(v["mass_ratio"] for v in manifest.values()),
              "zip": OUT_ZIP}
    with open(os.path.join(OUT_LABELS, "manifest_16-1208.json"), "w") as fh:
        json.dump({"report": report, "cases": manifest}, fh, indent=1)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("PACK_DONE", flush=True)


if __name__ == "__main__":
    main()

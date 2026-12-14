import glob
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage

RAW = "/path/to/workspace/nnunet/raw/Dataset502_HippocampusSite1"
P501 = "/path/to/workspace/hippo_nnunet/site1_probabilities/dataset501"
P502 = "/path/to/workspace/hippo_nnunet/site1_probabilities/dataset502"
PSRC = "/path/to/workspace/segresnetds_site1"
PUM = "/path/to/workspace/hippo_nnunet/umamba_probs"
PFT = "/path/to/workspace/ft502_probs"
OUT = "/path/to/workspace/site1_ft502_grid"

BASE = {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60}
CONFIGS = [
    ("v5_base", dict(BASE)),
    ("ft_replace502", {"501": 0.15, "SRC": 0.10, "UM": 0.60, "FT": 0.15}),
    ("ft_add_010", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "FT": 0.10}),
    ("ft_add_015", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "FT": 0.15}),
    ("ft_add_020", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "FT": 0.20}),
    ("ft_add_030", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "FT": 0.30}),
    ("ft015_um050", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.50, "FT": 0.15}),
]
STRUCT = np.ones((3, 3, 3), bool)


def oriented(probabilities, ref_shape):
    if probabilities.shape[1:] == ref_shape:
        return probabilities
    if probabilities.shape[1:] == ref_shape[::-1]:
        return probabilities.transpose(0, 3, 2, 1)
    raise RuntimeError(f"shape {probabilities.shape} vs {ref_shape}")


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


def find_npz(root, case):
    for fold in range(5):
        for sub in ("", "validation"):
            path = os.path.join(root, f"fold_{fold}", sub, case + ".npz")
            if os.path.isfile(path):
                return path
    return None


def dice_bin(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def lcc(mask):
    lab, n = ndimage.label(mask, structure=STRUCT)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (np.argmax(sizes) + 1)


def macro(seg, gt):
    return float(np.mean([dice_bin(seg == c, gt == c) for c in (1, 2)]))


def eval_case(case):
    gt_img = nib.load(os.path.join(RAW, "labelsTr", case + ".nii.gz"))
    gt = np.asanyarray(gt_img.dataobj).astype(np.int16)
    probs = {}
    flips = {}
    for name, root in (("501", P501), ("502", P502), ("SRC", PSRC), ("UM", PUM), ("FT", PFT)):
        pth = find_npz(root, case)
        if pth is None:
            probs[name] = None
            continue
        p = oriented(np.load(pth)["probabilities"].astype(np.float32), gt.shape).copy()
        flips[name] = fix_side(p, gt_img.affine)
        probs[name] = p
    out = {"case": case, "has_ft": probs["FT"] is not None, "flips": flips}
    for tag, w in CONFIGS:
        if any(probs.get(name) is None for name in w):
            continue
        prob = sum(w[name] * probs[name] for name in w)
        base = np.argmax(prob, axis=0)
        fused = np.zeros_like(base, dtype=np.uint8)
        for cls in (1, 2):
            fused[lcc(base == cls)] = cls
        out[tag] = macro(fused, gt)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = sorted(
        os.path.basename(p)[: -len(".nii.gz")]
        for p in glob.glob(os.path.join(RAW, "labelsTr", "site1_*.nii.gz"))
    )
    print("cases:", len(cases), flush=True)
    results = []
    with Pool(12) as pool:
        for i, res in enumerate(pool.imap(eval_case, cases, chunksize=2), start=1):
            results.append(res)
            if i % 20 == 0 or i == len(cases):
                print(f"evaluated {i}/{len(cases)}", flush=True)

    summary = {}
    print("\nconfig              n    meanDice   bad<0.5")
    for tag, _ in CONFIGS:
        d = np.array([r[tag] for r in results if tag in r])
        summary[tag] = {"n": int(d.size), "mean": round(float(d.mean()), 4),
                        "bad": int((d < 0.5).sum())}
        print(f"{tag:18s} {d.size:4d}  {d.mean():9.4f}  {int((d < 0.5).sum()):4d}")

    ft_cases = {r["case"] for r in results if r["has_ft"]}
    print("\ncomparable 106-case subset (has FT):")
    for tag, _ in CONFIGS:
        d = np.array([r[tag] for r in results if tag in r and r["case"] in ft_cases])
        print(f"{tag:18s} {d.size:4d}  {d.mean():9.4f}  {int((d < 0.5).sum()):4d}")
        summary[tag]["n_106"] = int(d.size)
        summary[tag]["mean_106"] = round(float(d.mean()), 4)
    summary["flips"] = {
        name: sum(1 for r in results if r["flips"].get(name))
        for name in ("501", "502", "SRC", "UM", "FT")
    }
    with open(os.path.join(OUT, "summary_ft502_grid.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()

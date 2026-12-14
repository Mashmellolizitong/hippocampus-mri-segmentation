import glob
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage

RAW501 = "/path/to/workspace/nnunet/raw/Dataset501_HippocampusMultiCenter"
RAW502 = "/path/to/workspace/nnunet/raw/Dataset502_HippocampusSite1"
P501 = "/path/to/workspace/segresnetds_aug_v1/site2_fusion/probs/501"
P503 = "/path/to/workspace/nnunet/results/Dataset503_HippocampusSite2/nnUNetTrainer_500epochs__nnUNetPlans__3d_fullres"
PSRC = "/path/to/workspace/segresnetds_503/probs"
PUM = "/path/to/workspace/umamba_503_probs"
PB500 = "/path/to/workspace/nnunet/boundary_binary_500/nnunet_results/Dataset504_HippocampusBinary/nnUNetTrainerBoundaryWeightedBinary500__nnUNetPlans_from501__3d_fullres"
S501 = "/path/to/workspace/hippo_nnunet/site1_probabilities/dataset501"
S502 = "/path/to/workspace/hippo_nnunet/site1_probabilities/dataset502"
SSRC = "/path/to/workspace/segresnetds_site1"
SUM = "/path/to/workspace/hippo_nnunet/umamba_probs"
OUT = "/path/to/workspace/bin500_fusion_grid"
EXCLUDE = {"site1_034", "site1_084"}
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


def ccLR_3class(p2, affine):
    """binary 2-class probs -> 3-class probs using ccLR side assignment"""
    fg = np.argmax(p2, axis=0).astype(bool)
    lab, n = ndimage.label(fg, structure=STRUCT)
    p3 = np.zeros((3,) + p2.shape[1:], np.float32)
    p3[0] = p2[0]
    if n == 0:
        return p3, 0
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(fg, lab, idx)
    cents = np.array(ndimage.center_of_mass(fg, lab, idx)).reshape(n, 3)
    wx = (affine[:3, :3] @ cents.T).T[:, 0] + affine[0, 3]
    order = np.argsort(-sizes)
    mid = 0.5 * (wx[order[0]] + wx[order[1]]) if n >= 2 else 0.0
    side = np.zeros(p2.shape[1:], np.uint8)
    for k in range(n):
        side[lab == k + 1] = 1 if wx[k] < mid else 2
    p3[1] = np.where(side == 1, p2[1], 0.0)
    p3[2] = np.where(side == 2, p2[1], 0.0)
    return p3, n


def find(root, case, sub=""):
    for f in range(5):
        for s in (sub, "validation"):
            p = os.path.join(root, f"fold_{f}", s, case + ".npz")
            if os.path.isfile(p):
                return p
    return None


def dice_bin(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def macro(seg, gt):
    return float(np.mean([dice_bin(seg == c, gt == c) for c in (1, 2)]))


# ---------------- site2 ----------------
S2_CONFIGS = [
    ("base", None),
    ("b20", 0.2), ("b30", 0.3), ("b40", 0.4), ("b50", 0.5), ("b60", 0.6),
]
V6W = {"501": 0.25, "503": 0.25, "SRC": 0.30, "UM": 0.20}
S2_V6_CONFIGS = [("v6", None), ("v6_b30", 0.3), ("v6_b40", 0.4), ("v6_b50", 0.5)]


def eval_case_s2(case):
    gt_img = nib.load(os.path.join(RAW501, "labelsTr", case + ".nii.gz"))
    gt = np.asanyarray(gt_img.dataobj).astype(np.int16)
    A = gt_img.affine
    p501 = oriented(np.load(find(P501, case))["probabilities"].astype(np.float32), gt.shape).copy()
    fix_side(p501, A)
    p503 = oriented(np.load(find(P503, case))["probabilities"].astype(np.float32), gt.shape).copy()
    fix_side(p503, A)
    bnp = find(PB500, case)
    if bnp is None:
        return None
    p2 = oriented(np.load(bnp)["probabilities"].astype(np.float32), gt.shape)
    p3, ncc = ccLR_3class(p2, A)
    base = 0.5 * p501 + 0.5 * p503
    out = {"case": case, "n_cc": ncc}
    for tag, wb in S2_CONFIGS:
        prob = base if wb is None else wb * p3 + (1 - wb) * base
        out[tag] = macro(np.argmax(prob, axis=0).astype(np.uint8), gt)
    psrc = oriented(np.load(find(PSRC, case))["probabilities"].astype(np.float32), gt.shape).copy()
    fix_side(psrc, A)
    pum = oriented(np.load(find(PUM, case, "validation"))["probabilities"].astype(np.float32), gt.shape).copy()
    fix_side(pum, A)
    v6 = V6W["501"] * p501 + V6W["503"] * p503 + V6W["SRC"] * psrc + V6W["UM"] * pum
    for tag, wb in S2_V6_CONFIGS:
        prob = v6 if wb is None else wb * p3 + (1 - wb) * v6
        out[tag] = macro(np.argmax(prob, axis=0).astype(np.uint8), gt)
    return out


# ---------------- site1 ----------------
S1_CONFIGS = [
    ("v5_base", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60}),
    ("v5_b15", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "B": 0.15}),
    ("v5_b30", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.60, "B": 0.30}),
    ("b_um30", {"501": 0.15, "502": 0.15, "SRC": 0.10, "UM": 0.30, "B": 0.30}),
]


def eval_case_s1(case):
    gt_img = nib.load(os.path.join(RAW502, "labelsTr", case + ".nii.gz"))
    gt = np.asanyarray(gt_img.dataobj).astype(np.int16)
    A = gt_img.affine
    probs = {}
    for name, root, sub in (("501", S501, ""), ("502", S502, ""), ("SRC", SSRC, ""), ("UM", SUM, "")):
        p = oriented(np.load(find(root, case, sub))["probabilities"].astype(np.float32), gt.shape).copy()
        fix_side(p, A)
        probs[name] = p
    bnp = find(PB500, case)
    if bnp is None:
        return None
    p2 = oriented(np.load(bnp)["probabilities"].astype(np.float32), gt.shape)
    p3, ncc = ccLR_3class(p2, A)
    probs["B"] = p3
    out = {"case": case, "n_cc": ncc}
    for tag, w in S1_CONFIGS:
        prob = sum(w[n] * probs[n] for n in w)
        out[tag] = macro(np.argmax(prob, axis=0).astype(np.uint8), gt)
    return out


def summarize(rows, tags, label, exclude=None):
    print(f"\n[{label}]")
    summ = {}
    for tag in tags:
        vals = [(r["case"], r[tag]) for r in rows if tag in r and (exclude is None or r["case"] not in exclude)]
        d = np.array([v for _, v in vals])
        if d.size == 0:
            continue
        summ[tag] = {"n": int(d.size), "mean": round(float(d.mean()), 4), "bad": int((d < 0.5).sum())}
        print(f"{tag:10s} {d.size:4d}  {d.mean():9.4f}  {int((d<0.5).sum()):3d}")
    return summ


def main():
    os.makedirs(OUT, exist_ok=True)
    cases2 = sorted(os.path.basename(p)[: -len(".nii.gz")] for p in glob.glob(os.path.join(RAW501, "labelsTr", "site2_*.nii.gz")))
    print(f"site2 cases: {len(cases2)}", flush=True)
    rows2 = []
    with Pool(12) as pool:
        for i, res in enumerate(pool.imap(eval_case_s2, cases2, chunksize=2), start=1):
            if res is not None:
                rows2.append(res)
            if i % 50 == 0 or i == len(cases2):
                print(f"s2 evaluated {i}/{len(cases2)} kept {len(rows2)}", flush=True)
    s2a = summarize(rows2, [t for t, _ in S2_CONFIGS], "site2 base-family (330)")
    s2b = summarize(rows2, [t for t, _ in S2_V6_CONFIGS], "site2 v6-family (330)")

    cases1 = sorted(os.path.basename(p)[: -len(".nii.gz")] for p in glob.glob(os.path.join(RAW502, "labelsTr", "site1_*.nii.gz")))
    print(f"\nsite1 cases: {len(cases1)}", flush=True)
    rows1 = []
    with Pool(12) as pool:
        for i, res in enumerate(pool.imap(eval_case_s1, cases1, chunksize=2), start=1):
            if res is not None:
                rows1.append(res)
            if i % 20 == 0 or i == len(cases1):
                print(f"s1 evaluated {i}/{len(cases1)} kept {len(rows1)}", flush=True)
    s1a = summarize(rows1, [t for t, _ in S1_CONFIGS], "site1 all", exclude=None)
    s1b = summarize(rows1, [t for t, _ in S1_CONFIGS], "site1 excl 034/084", exclude=EXCLUDE)

    json.dump({"site2_base": s2a, "site2_v6": s2b, "site1_all": s1a, "site1_106": s1b,
               "rows_s2": rows2, "rows_s1": rows1},
              open(os.path.join(OUT, "bin500_fusion_grid.json"), "w"), indent=1)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()

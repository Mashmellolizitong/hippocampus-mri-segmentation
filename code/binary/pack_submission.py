#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pack site1/site2 label directories into a submission zip.

Usage:
  python pack_submission.py --site1 SITE1_LABELS --site2 SITE2_LABELS --out submission.zip

The zip layout is site1/label/<case>.nii.gz and site2/label/<case>.nii.gz.
Site1 labels may come from either the binary500 pipeline or the four-model
fusion pipeline; both use the same s1_labelNNN.nii.gz naming.
"""
import argparse
import glob
import os
import zipfile

import nibabel as nib
import numpy as np


def collect(directory, prefix):
    files = sorted(glob.glob(os.path.join(directory, "*.nii.gz")))
    names = [os.path.basename(f) for f in files]
    for f, n in zip(files, names):
        if not n.startswith(prefix):
            print("WARN: unexpected filename", n)
    return files, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site1", required=True)
    ap.add_argument("--site2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-site1", type=int, default=27)
    ap.add_argument("--expect-site2", type=int, default=84)
    ap.add_argument("--check-masks", action="store_true")
    args = ap.parse_args()

    s1, n1 = collect(args.site1, "s1_label")
    s2, n2 = collect(args.site2, "s2_label")
    print("site1:", len(s1), "site2:", len(s2))
    if len(s1) != args.expect_site1 or len(s2) != args.expect_site2:
        raise SystemExit("expected %d/%d labels, got %d/%d"
                         % (args.expect_site1, args.expect_site2, len(s1), len(s2)))
    if len(set(n1)) != len(n1) or len(set(n2)) != len(n2):
        raise SystemExit("duplicate case names")

    if args.check_masks:
        for f in s1 + s2:
            arr = np.asanyarray(nib.load(f).dataobj)
            if not np.any(arr):
                raise SystemExit("empty mask: " + f)
            if not set(np.unique(arr)).issubset({0, 1, 2}):
                raise SystemExit("unexpected labels in " + f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in s1:
            zf.write(f, os.path.join("site1", "label", os.path.basename(f)))
        for f in s2:
            zf.write(f, os.path.join("site2", "label", os.path.basename(f)))
    print("wrote", args.out, "%.2f MB" % (os.path.getsize(args.out) / 1048576))


if __name__ == "__main__":
    main()

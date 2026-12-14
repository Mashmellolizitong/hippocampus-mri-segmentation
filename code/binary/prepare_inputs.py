#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare nnU-Net inputs for the binary reconstruction pipeline.

datasetB layout expected:
  <data-root>/site1/image/s1_imageNNN.nii.gz  (+ site1/label)
  <data-root>/site2/image/s2_imageNNN.nii.gz  (+ site2/label)

Output:
  <out>/site1/<s1_labelNNN>_0000.nii.gz        (RAS)
  <out>/site2_ras/<s2_labelNNN>_0000.nii.gz    (RAS, for inference)
  <out>/case_map.json                          (case -> original image / site)

site2 raw images are LIA. We store the RAS copy for inference and keep the
original image path in case_map.json so labels can be mapped back to LIA.
"""
import argparse
import glob
import json
import os
import shutil

import nibabel as nib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="datasetB root containing site1/ and site2/")
    ap.add_argument("--out", required=True, help="output input directory")
    ap.add_argument("--link", action="store_true", help="use symlinks for site1 where possible")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "site1"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "site2_ras"), exist_ok=True)
    case_map = {}

    for site, prefix, out_sub in (
        ("site1", "s1", "site1"),
        ("site2", "s2", "site2_ras"),
    ):
        src_dir = os.path.join(args.data_root, site, "image")
        files = sorted(glob.glob(os.path.join(src_dir, "%s_image*.nii.gz" % prefix)))
        print("%s: %d images" % (site, len(files)), flush=True)
        for path in files:
            name = os.path.basename(path)
            case = name.replace("_image", "_label")
            case = case[:-len(".nii.gz")] if case.endswith(".nii.gz") else case
            case = case.replace("_image", "_label")
            dst_name = case + "_0000.nii.gz"
            dst = os.path.join(args.out, out_sub, dst_name)
            if site == "site1" and args.link:
                if os.path.exists(dst):
                    os.remove(dst)
                os.symlink(os.path.abspath(path), dst)
            else:
                img = nib.load(path)
                ras = nib.as_closest_canonical(img)
                nib.save(ras, dst)
            case_map[case] = {
                "site": site,
                "original_image": os.path.abspath(path),
                "ras_input": os.path.abspath(dst),
            }

    with open(os.path.join(args.out, "case_map.json"), "w", encoding="utf-8") as fh:
        json.dump(case_map, fh, indent=1, ensure_ascii=False)
    print("cases:", len(case_map), "case_map:", os.path.join(args.out, "case_map.json"))
    print("PREPARE_OK")


if __name__ == "__main__":
    main()
